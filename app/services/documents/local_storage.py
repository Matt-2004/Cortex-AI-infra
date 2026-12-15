"""
local_storage.py: local-development file storage + chunk indexing backed by local pgvector.

Strictly separated from production:
  - Only active when `config.LOCAL_STORAGE_ENABLED` is True (`APP_ENV=local`).
  - Saves raw uploaded file bytes into `public.local_files` in local Postgres/pgvector and indexes
    their chunks into `public.document_chunks` without AWS S3, SQS, or the .NET backend.
"""

from pathlib import Path
import uuid

from app.core.config import DOCX_CONTENT_TYPE, MAX_UPLOAD_BYTES
from app.core.errors import ServiceError
from app.repositories import local_files
from app.services.documents import ingestion

EXTENSION_CONTENT_TYPES = {
    ".pdf": "application/pdf",
    ".docx": DOCX_CONTENT_TYPE,
    ".txt": "text/plain; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
}


def _resolve_content_type(file_name: str, uploaded_content_type: str | None) -> str:
    suffix = Path(file_name).suffix.lower()
    if suffix in EXTENSION_CONTENT_TYPES:
        return EXTENSION_CONTENT_TYPES[suffix]
    cleaned = (uploaded_content_type or "").strip()
    if cleaned and cleaned != "application/octet-stream":
        return cleaned
    return "application/octet-stream"


async def upload_and_index(
    file_name: str,
    data: bytes,
    uploaded_content_type: str | None = None,
    organization_id: str | None = None,
    document_id: str | None = None,
) -> dict:
    if len(data) > MAX_UPLOAD_BYTES:
        raise ServiceError(413, f"That file is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")

    # Parse and validate file format/text in memory before writing rows to local Postgres.
    documents = ingestion.load_file(file_name, data)
    if not any(d.text.strip() for d in documents):
        raise ServiceError(422, "No text could be read from this document.")

    doc_id = document_id or str(uuid.uuid4())
    content_type = _resolve_content_type(file_name, uploaded_content_type)

    try:
        resolved_org_id = await local_files.save_file(
            document_id=doc_id,
            organization_id=organization_id,
            file_name=file_name,
            content_type=content_type,
            data=data,
        )
    except local_files.LocalStorageDisabled as exc:
        raise ServiceError(403, str(exc))
    except local_files.MissingOrganizationError:
        raise ServiceError(
            422,
            "organization_id (or organizationId) is required when uploading a new local document.",
        )
    except local_files.OrganizationMismatchError as exc:
        raise ServiceError(403, str(exc))

    try:
        indexed = await ingestion.ingest(
            documents,
            doc_id,
            title=file_name,
            extra_metadata={"content_type": content_type, "storage": "local_pgvector"},
        )
        await local_files.mark_status(doc_id, status="Ready", chunk_count=indexed["chunks"], error=None)
    except ServiceError as exc:
        await local_files.mark_status(doc_id, status="Failed", error=exc.message)
        raise
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        await local_files.mark_status(doc_id, status="Failed", error=msg)
        raise ServiceError(503, f"Indexing failed: {msg}")

    return {
        "document_id": doc_id,
        "organization_id": resolved_org_id,
        "title": indexed["title"],
        "file_name": file_name,
        "content_type": content_type,
        "size_bytes": len(data),
        "chunks": indexed["chunks"],
        "storage": "local_pgvector",
    }


async def get_stored_file(document_id: str, organization_id: str | None = None) -> dict:
    try:
        stored = await local_files.get_file(document_id, organization_id=organization_id)
    except local_files.LocalStorageDisabled as exc:
        raise ServiceError(403, str(exc))
    if stored is None:
        raise ServiceError(404, "No stored file exists in local pgvector for that document_id.")
    return stored


async def list_stored_files(organization_id: str) -> list[dict]:
    try:
        return await local_files.list_files(organization_id)
    except local_files.LocalStorageDisabled as exc:
        raise ServiceError(403, str(exc))


async def delete_stored_file(document_id: str, organization_id: str | None = None) -> bool:
    try:
        return await local_files.delete_file(document_id, organization_id=organization_id)
    except local_files.LocalStorageDisabled as exc:
        raise ServiceError(403, str(exc))
    except local_files.OrganizationMismatchError as exc:
        raise ServiceError(403, str(exc))
