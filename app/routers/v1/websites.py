"""HTTP routes for universal website ingestion, status, entities, documents, and refresh (/api/v1/websites)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query, Request

from app.dependencies import get_tenant_id, get_website_ingestion_service, resolve_organization
from app.schemas.websites import (
    WebsiteIngestAcceptedResponse,
    WebsiteIngestRequest,
    WebsiteRefreshRequest,
    WebsiteStatusResponse,
)
from app.services.website_ingestion_service import WebsiteIngestionService

router = APIRouter(prefix="/websites", tags=["websites"])


@router.post("/ingest", status_code=202, response_model=WebsiteIngestAcceptedResponse)
async def ingest_website(
    body: WebsiteIngestRequest,
    request: Request,
    service: WebsiteIngestionService = Depends(get_website_ingestion_service),
) -> WebsiteIngestAcceptedResponse:
    res = await service.submit_ingest(
        body.url,
        tenant_id=resolve_organization(request, str(body.organization_id) if body.organization_id else None),
        explicit_website_id=body.website_id,
        options=body.options,
    )
    return WebsiteIngestAcceptedResponse(**res)


@router.get("/{website_id}")
async def get_website(
    website_id: str,
    tenant_id: str = Depends(get_tenant_id),
    service: WebsiteIngestionService = Depends(get_website_ingestion_service),
) -> dict[str, Any]:
    return service.get_website(website_id, tenant_id=tenant_id)


@router.get("/{website_id}/status", response_model=WebsiteStatusResponse)
async def get_website_status(
    website_id: str,
    tenant_id: str = Depends(get_tenant_id),
    service: WebsiteIngestionService = Depends(get_website_ingestion_service),
) -> WebsiteStatusResponse:
    return WebsiteStatusResponse(**service.get_website_status(website_id, tenant_id=tenant_id))


@router.get("/{website_id}/entities")
async def list_website_entities(
    website_id: str,
    entity_type: str | None = Query(default=None),
    tenant_id: str = Depends(get_tenant_id),
    service: WebsiteIngestionService = Depends(get_website_ingestion_service),
) -> dict[str, Any]:
    return service.list_website_entities(
        website_id,
        tenant_id=tenant_id,
        entity_type=entity_type,
    )


@router.get("/{website_id}/documents")
async def list_website_documents(
    website_id: str,
    include_chunks: bool = Query(default=False),
    tenant_id: str = Depends(get_tenant_id),
    service: WebsiteIngestionService = Depends(get_website_ingestion_service),
) -> dict[str, Any]:
    return service.list_website_documents(
        website_id,
        tenant_id=tenant_id,
        include_chunks=include_chunks,
    )


@router.post("/{website_id}/refresh", status_code=202, response_model=WebsiteIngestAcceptedResponse)
async def refresh_website(
    website_id: str,
    body: WebsiteRefreshRequest | None = None,
    tenant_id: str = Depends(get_tenant_id),
    service: WebsiteIngestionService = Depends(get_website_ingestion_service),
) -> WebsiteIngestAcceptedResponse:
    req = body or WebsiteRefreshRequest()
    res = await service.submit_refresh(
        website_id,
        tenant_id=tenant_id,
        force_refresh=req.force_refresh,
        options=req.options,
    )
    return WebsiteIngestAcceptedResponse(**res)
