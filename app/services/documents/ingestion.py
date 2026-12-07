"""
ingestion.py: turning a file into LlamaIndex Documents, then chunk -> embed -> store.

RECEIVES
  load_file(name, data)       file bytes: .pdf (one Document per page, page_number metadata),
                              .docx (one Document, tables as "cell | cell" lines), .txt / .md
  ingest(documents, document_id, title, extra_metadata=None)
                              document_id: the backend's documents.id the chunks belong to
RETURNS
  load_file                   [Document, ...]
  ingest                      {"document_id", "organization_id", "title", "chunks"}
RAISES ServiceError  404 the document row is gone, 413 too large, 415 file type,
                     422 unreadable / no text, 503 Voyage or Postgres failed while indexing
"""

import asyncio
import io
from pathlib import Path

import pymupdf
from docx import Document as DocxDocument
from docx.text.paragraph import Paragraph
from langchain_text_splitters import RecursiveCharacterTextSplitter
from llama_index.core import Document
from llama_index.core.node_parser import LangchainNodeParser
from llama_index.core.schema import MetadataMode

from app.core.clients import embed_model
from app.core.config import CHUNK_OVERLAP, CHUNK_SIZE, MAX_UPLOAD_BYTES, TEXT_FILE_TYPES
from app.core.errors import ServiceError
from app.repositories import chunks

SUPPORTED_SUFFIXES = {".pdf", ".docx", *TEXT_FILE_TYPES}

# Recursive chunking (same as RAG.ipynb): split on paragraphs first, then
# lines, sentences, words, and only go finer while a piece is still longer than chunk_size.
# Wrapped in LangchainNodeParser so every chunk keeps its document's metadata (page, title).
splitter = LangchainNodeParser(RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", " ", ""],
))


# --------------------------------------------------------------------------
# Loaders: input -> Documents
# --------------------------------------------------------------------------

def load_file(name: str, data: bytes) -> list[Document]:
    if len(data) > MAX_UPLOAD_BYTES:
        raise ServiceError(413, f"That file is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
    suffix = Path(name).suffix.lower()
    if suffix == ".pdf":
        try:
            pdf = pymupdf.open(stream=data, filetype="pdf")
        except Exception:
            raise ServiceError(422, "That PDF couldn't be opened.")
        with pdf:
            return [Document(text=page.get_text("text"),
                             metadata={"file_name": name, "file_type": "pdf", "page_number": i + 1})
                    for i, page in enumerate(pdf)]
    if suffix == ".docx":
        try:
            text = _docx_text(data)
        except Exception:
            raise ServiceError(422, "That Word document couldn't be opened.")
        return [Document(text=text, metadata={"file_name": name, "file_type": "docx"})]
    if suffix in TEXT_FILE_TYPES:
        return [Document(text=data.decode("utf-8", errors="replace"),
                         metadata={"file_name": name, "file_type": TEXT_FILE_TYPES[suffix]})]
    raise ServiceError(415, "Only PDF, DOCX, TXT and MD files are supported.")


def _docx_text(data: bytes) -> str:
    """Paragraphs and tables in document order; a table row becomes one "cell | cell" line."""
    lines = []
    for block in DocxDocument(io.BytesIO(data)).iter_inner_content():
        if isinstance(block, Paragraph):
            lines.append(block.text)
            continue
        lines.append("")
        for row in block.rows:
            cells = []
            for cell in row.cells:   # a merged cell is repeated once per column it spans
                text = cell.text.strip()
                if text and (not cells or cells[-1] != text):
                    cells.append(text)
            lines.append(" | ".join(cells))
        lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Pipeline: Documents -> chunks -> embeddings -> Postgres
# --------------------------------------------------------------------------

async def ingest(documents: list[Document], document_id: str, title: str,
                 extra_metadata: dict | None = None) -> dict:
    """Chunks, embeds and stores documents as the chunks of one backend document. Chunks stored
    earlier for that document are replaced, so a job delivered twice is not indexed twice."""
    documents = [d for d in documents if d.text.strip()]
    if not documents:
        raise ServiceError(422, "No text could be read from this document.")

    # extra metadata (s3 key, content type, ...) is stored but kept out of the embedded and prompted text
    hidden = list(extra_metadata or {})
    for d in documents:
        d.metadata.update(title=title, **(extra_metadata or {}))
        d.excluded_embed_metadata_keys = hidden
        d.excluded_llm_metadata_keys = hidden

    # splitting is plain CPU work (no model calls); a thread keeps big files off the event loop
    nodes = await asyncio.to_thread(splitter.get_nodes_from_documents, documents)
    if not nodes:
        raise ServiceError(422, "No text could be read from this document.")
    try:
        embeddings = await embed_model.aget_text_embedding_batch(
            [n.get_content(metadata_mode=MetadataMode.EMBED) for n in nodes])
        for node, embedding in zip(nodes, embeddings):
            node.embedding = embedding
        organization_id, count = await chunks.replace_document(document_id, nodes)
    except chunks.DocumentNotFound:
        raise ServiceError(404, "The document no longer exists.")
    except Exception as e:
        raise ServiceError(503, f"Indexing failed: {type(e).__name__}: {e}")
    return {"document_id": document_id, "organization_id": organization_id, "title": title,
            "chunks": count}
