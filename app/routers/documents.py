"""
documents.py: HTTP routes for the knowledge base. Only HTTP here; the work is in
services/documents/ (ingestion.py, knowledge_base.py).

Normal uploads come from the backend over SQS + S3 (workers/ingestion.py), because the backend owns
the public.documents table. These routes inspect or directly re-index chunks for existing documents:

  GET    /documents?organization_id=<uuid>   -> {"sources": [{"document_id", "title", "file_name",
                                                "content_type", "status", "chunks", "ingested_at"}]}
  POST   /documents/{document_id}            multipart "file" (.pdf, .docx, .txt, .md, max 50 MB)
                                             -> {"document_id", "organization_id", "title", "chunks"}
  DELETE /documents/{document_id}            deletes the document's chunks; 204, or 404 if none
"""

from pathlib import Path
from uuid import UUID

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, Response, UploadFile

from app.core.config import MAX_UPLOAD_BYTES
from app.dependencies import get_website_ingestion_service, resolve_organization
from app.services.website_ingestion_service import WebsiteIngestionService
from app.services.documents import ingestion, knowledge_base

router = APIRouter(prefix="/documents", tags=["knowledge base"])


@router.get("")
async def list_documents(
    request: Request,
    websites: WebsiteIngestionService = Depends(get_website_ingestion_service),
    organization_id: UUID | None = Query(default=None),
    organization_id_camel: UUID | None = Query(default=None, alias="organizationId"),
):
    org_id = organization_id or organization_id_camel
    if org_id is None:
        raise HTTPException(422, "organization_id (or organizationId) query parameter is required.")
    organization = resolve_organization(request, str(org_id))
    return {
        "organization_id": organization,
        "sources": await knowledge_base.list_sources(organization),
        "websites": await websites.list_organization_websites(organization),
    }


@router.post("/{document_id}")
async def ingest_document(document_id: UUID, file: UploadFile = File(...)):
    name = Path(file.filename or "").name or "document"
    data = await file.read(MAX_UPLOAD_BYTES + 1)   # one byte over the limit is enough to reject it
    return await ingestion.ingest(ingestion.load_file(name, data), str(document_id), name)


@router.delete("/{document_id}", status_code=204)
async def delete_document(document_id: UUID):
    if not await knowledge_base.delete_source(str(document_id)):
        raise HTTPException(404, "No chunks exist for that document.")
    return Response(status_code=204)
