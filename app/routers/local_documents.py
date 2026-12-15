"""
local_documents.py: local-development HTTP routes for saving, listing, downloading, and deleting
raw files directly inside local pgvector (registered in main.py ONLY when LOCAL_STORAGE_ENABLED=True).

Routes (local development only):
  POST   /documents                       multipart "file" + "organizationId" (form or query), optional "documentId"
  POST   /documents/upload                alias for POST /documents
  GET    /documents/files?organizationId= lists raw files saved in local pgvector
  POST   /documents/{document_id}         uploads/replaces file bytes in local pgvector + indexes chunks
  GET    /documents/{document_id}/file    downloads the raw file stored in local pgvector
  DELETE /documents/{document_id}         deletes the stored file, document row, and chunks in local pgvector
"""

from pathlib import Path
from urllib.parse import quote
from uuid import UUID

from fastapi import APIRouter, File, Form, HTTPException, Query, Response, UploadFile

from app.core.config import MAX_UPLOAD_BYTES
from app.services.documents import local_storage

router = APIRouter(prefix="/documents", tags=["local file storage (dev only)"])


def _pick_uuid(*candidates: UUID | None) -> str | None:
    for c in candidates:
        if c is not None:
            return str(c)
    return None


@router.post("")
@router.post("/upload")
async def upload_local_document(
    file: UploadFile = File(...),
    organization_id_form: UUID | None = Form(default=None, alias="organization_id"),
    organization_id_camel_form: UUID | None = Form(default=None, alias="organizationId"),
    document_id_form: UUID | None = Form(default=None, alias="document_id"),
    document_id_camel_form: UUID | None = Form(default=None, alias="documentId"),
    organization_id_query: UUID | None = Query(default=None, alias="organization_id"),
    organization_id_camel_query: UUID | None = Query(default=None, alias="organizationId"),
    document_id_query: UUID | None = Query(default=None, alias="document_id"),
    document_id_camel_query: UUID | None = Query(default=None, alias="documentId"),
):
    org_id = _pick_uuid(
        organization_id_form,
        organization_id_camel_form,
        organization_id_query,
        organization_id_camel_query,
    )
    doc_id = _pick_uuid(
        document_id_form,
        document_id_camel_form,
        document_id_query,
        document_id_camel_query,
    )
    if org_id is None and doc_id is None:
        raise HTTPException(
            422, "organizationId (or organization_id) is required as a form field or query parameter."
        )
    name = Path(file.filename or "").name or "document"
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    return await local_storage.upload_and_index(
        file_name=name,
        data=data,
        uploaded_content_type=file.content_type,
        organization_id=org_id,
        document_id=doc_id,
    )


@router.get("/files")
async def list_local_files(
    organization_id: UUID | None = Query(default=None),
    organization_id_camel: UUID | None = Query(default=None, alias="organizationId"),
):
    org_id = _pick_uuid(organization_id, organization_id_camel)
    if org_id is None:
        raise HTTPException(422, "organization_id (or organizationId) query parameter is required.")
    return {"files": await local_storage.list_stored_files(org_id)}


@router.post("/{document_id}")
async def upload_local_document_by_id(
    document_id: UUID,
    file: UploadFile = File(...),
    organization_id_form: UUID | None = Form(default=None, alias="organization_id"),
    organization_id_camel_form: UUID | None = Form(default=None, alias="organizationId"),
    organization_id_query: UUID | None = Query(default=None, alias="organization_id"),
    organization_id_camel_query: UUID | None = Query(default=None, alias="organizationId"),
):
    org_id = _pick_uuid(
        organization_id_form,
        organization_id_camel_form,
        organization_id_query,
        organization_id_camel_query,
    )
    name = Path(file.filename or "").name or "document"
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    return await local_storage.upload_and_index(
        file_name=name,
        data=data,
        uploaded_content_type=file.content_type,
        organization_id=org_id,
        document_id=str(document_id),
    )


@router.get("/{document_id}/file")
async def download_local_file(
    document_id: UUID,
    organization_id: UUID | None = Query(default=None),
    organization_id_camel: UUID | None = Query(default=None, alias="organizationId"),
):
    org_id = _pick_uuid(organization_id, organization_id_camel)
    stored = await local_storage.get_stored_file(str(document_id), organization_id=org_id)
    ascii_fallback = stored["file_name"].encode("ascii", "ignore").decode("ascii") or "document"
    encoded_name = quote(stored["file_name"])
    headers = {
        "Content-Disposition": f"inline; filename=\"{ascii_fallback}\"; filename*=UTF-8''{encoded_name}"
    }
    return Response(content=stored["data"], media_type=stored["content_type"], headers=headers)


@router.delete("/{document_id}", status_code=204)
async def delete_local_document(
    document_id: UUID,
    organization_id: UUID | None = Query(default=None),
    organization_id_camel: UUID | None = Query(default=None, alias="organizationId"),
):
    org_id = _pick_uuid(organization_id, organization_id_camel)
    if not await local_storage.delete_stored_file(str(document_id), organization_id=org_id):
        raise HTTPException(404, "No stored file or chunks exist for that document.")
    return Response(status_code=204)
