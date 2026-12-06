"""
chunks.py: every read and write of the backend's chunk table, public.document_chunks. No business
rules here. Every read is limited to one organization.

Table (owned by the backend's EF Core migrations; FKs cascade when a document or organization is deleted):
  id uuid, document_id uuid -> documents, organization_id uuid -> organizations, chunk_index int,
  content text, context text NULL, embedding vector NULL, token_count int NULL, metadata jsonb,
  created_at timestamptz;  UNIQUE (document_id, chunk_index)

RECEIVES / RETURNS
  replace_document(document_id, nodes)   TextNodes with .embedding set -> (organization_id, count)
                                         the document's old chunks are replaced in one transaction
  dense_search(org, embedding, k)        [(TextNode, cosine similarity), ...]  best first
  sparse_search(org, text, k)            [(TextNode, ts_rank), ...]            best first (full-text)
  list_documents(org)                    [{"document_id", "title", "file_name", "content_type",
                                           "status", "chunks", "ingested_at"}, ...]  newest first
  delete_document(document_id)           True if chunks were deleted, False if none existed
  first_chunks(org, max_sources)         [{"title", "text"}, ...]  each document's first chunk
  TextNode.id_ is the chunk id; its metadata has document_id, title, file_name, page_number, ...
RAISES DocumentNotFound   replace_document: no documents row has that id (deleted while queued)
"""

import json
import re
import uuid

from llama_index.core.schema import TextNode

from app.core.config import CHUNKS_TABLE, DOCUMENTS_TABLE, TEXT_SEARCH_CONFIG
from app.repositories.database import pool


class DocumentNotFound(Exception):
    pass


def _node(row) -> TextNode:
    metadata = row["metadata"]
    metadata = json.loads(metadata) if isinstance(metadata, str) else dict(metadata or {})
    return TextNode(id_=str(row["id"]), text=row["content"],
                    metadata={**metadata, "document_id": str(row["document_id"])})


async def replace_document(document_id: str, nodes: list) -> tuple[str, int]:
    async with (await pool()).acquire() as conn, conn.transaction():
        # the documents row is the authority on which organization the chunks belong to;
        # FOR SHARE keeps it from being deleted until the chunks are written
        organization_id = await conn.fetchval(
            f"SELECT organization_id FROM {DOCUMENTS_TABLE} WHERE id = $1 FOR SHARE", uuid.UUID(document_id))
        if organization_id is None:
            raise DocumentNotFound(document_id)
        await conn.execute(f"DELETE FROM {CHUNKS_TABLE} WHERE document_id = $1", uuid.UUID(document_id))
        await conn.copy_records_to_table(
            CHUNKS_TABLE.split(".")[-1], schema_name=CHUNKS_TABLE.split(".")[0],
            columns=["id", "document_id", "organization_id", "chunk_index", "content", "embedding",
                     "token_count", "metadata"],
            records=[(uuid.uuid4(), uuid.UUID(document_id), organization_id, i, text,
                      node.embedding, max(1, (len(text) + 3) // 4),
                      json.dumps(node.metadata, ensure_ascii=False, default=str))
                     for i, node in enumerate(nodes) for text in (node.get_content(),)],
        )
    return str(organization_id), len(nodes)


async def dense_search(organization_id: str, embedding: list, k: int) -> list:
    rows = await (await pool()).fetch(f"""
        SELECT id, document_id, content, metadata, 1 - (embedding <=> $2) AS score
        FROM {CHUNKS_TABLE}
        WHERE organization_id = $1 AND embedding IS NOT NULL
        ORDER BY embedding <=> $2
        LIMIT $3""", uuid.UUID(organization_id), embedding, k)
    return [(_node(r), float(r["score"])) for r in rows]


def _or_query(text: str) -> str:
    """Words joined with | (OR) for to_tsquery; punctuation is stripped so to_tsquery never errors."""
    return "|".join(re.findall(r"\w+", text))


async def sparse_search(organization_id: str, text: str, k: int) -> list:
    query = _or_query(text)
    if not query:
        return []
    rows = await (await pool()).fetch(f"""
        SELECT id, document_id, content, metadata,
               ts_rank(to_tsvector('{TEXT_SEARCH_CONFIG}', content), q) AS score
        FROM {CHUNKS_TABLE}, to_tsquery('{TEXT_SEARCH_CONFIG}', $2) AS q
        WHERE organization_id = $1 AND to_tsvector('{TEXT_SEARCH_CONFIG}', content) @@ q
        ORDER BY score DESC
        LIMIT $3""", uuid.UUID(organization_id), query, k)
    return [(_node(r), float(r["score"])) for r in rows]


async def list_documents(organization_id: str) -> list[dict]:
    rows = await (await pool()).fetch(f"""
        SELECT c.document_id, d.file_name, d.content_type, d.status,
               max(coalesce(c.metadata->>'title', d.file_name)) AS title,
               count(*) AS chunks, max(c.created_at) AS ingested_at
        FROM {CHUNKS_TABLE} c JOIN {DOCUMENTS_TABLE} d ON d.id = c.document_id
        WHERE c.organization_id = $1
        GROUP BY c.document_id, d.file_name, d.content_type, d.status
        ORDER BY ingested_at DESC""", uuid.UUID(organization_id))
    return [{**dict(r), "document_id": str(r["document_id"]), "ingested_at": r["ingested_at"].isoformat()}
            for r in rows]


async def delete_document(document_id: str) -> bool:
    result = await (await pool()).execute(
        f"DELETE FROM {CHUNKS_TABLE} WHERE document_id = $1", uuid.UUID(document_id))
    return result != "DELETE 0"


async def first_chunks(organization_id: str, max_sources: int) -> list[dict]:
    rows = await (await pool()).fetch(f"""
        SELECT title, text FROM (
            SELECT DISTINCT ON (document_id)
                   coalesce(metadata->>'title', metadata->>'file_name') AS title, content AS text, created_at
            FROM {CHUNKS_TABLE}
            WHERE organization_id = $1
            ORDER BY document_id, chunk_index) first
        ORDER BY created_at DESC
        LIMIT $2""", uuid.UUID(organization_id), max_sources)
    return [dict(r) for r in rows]
