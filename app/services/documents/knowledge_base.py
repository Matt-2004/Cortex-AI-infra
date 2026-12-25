"""
knowledge_base.py: what an organization's knowledge base holds, for the routes and the answer
pipeline. Storage is in repositories/chunks.py; this adds the rules on top.

RECEIVES  organization_id (list, overview) or document_id (delete)
RETURNS
  list_sources(organization_id)      [{"document_id", "title", "file_name", "content_type",
                                       "status", "chunks", "ingested_at"}, ...]
  delete_source(document_id)         True if chunks were deleted, False if none existed
  overview(organization_id)          [{"title", "text"}, ...]: each document's title + opening text
                                     with code removed (max 350 chars), used for "who are you?"
"""

from app.core import config
from app.repositories import chunks
from app.services.retrieval.code_filter import strip_code


async def list_sources(organization_id: str) -> list[dict]:
    return await chunks.list_documents(organization_id) if config.PG_DSN else []


async def delete_source(document_id: str) -> bool:
    return await chunks.delete_document(document_id)


async def overview(organization_id: str, max_sources: int = 8) -> list[dict]:
    return [{"title": r["title"], "text": strip_code(r["text"])[:350]}
            for r in await chunks.first_chunks(organization_id, max_sources)]
