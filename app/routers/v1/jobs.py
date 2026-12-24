"""HTTP routes for ingestion job status and cancellation (/api/v1/jobs)."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.dependencies import get_tenant_id, get_website_ingestion_service
from app.schemas.websites import JobStatusResponse
from app.services.website_ingestion_service import WebsiteIngestionService

router = APIRouter(prefix="/jobs", tags=["jobs"])


@router.get("/{job_id}", response_model=JobStatusResponse)
async def get_job(
    job_id: str,
    tenant_id: str = Depends(get_tenant_id),
    service: WebsiteIngestionService = Depends(get_website_ingestion_service),
) -> JobStatusResponse:
    return JobStatusResponse(**service.get_job(job_id, tenant_id=tenant_id))


@router.post("/{job_id}/cancel", response_model=JobStatusResponse)
async def cancel_job(
    job_id: str,
    tenant_id: str = Depends(get_tenant_id),
    service: WebsiteIngestionService = Depends(get_website_ingestion_service),
) -> JobStatusResponse:
    return JobStatusResponse(**await service.cancel_job(job_id, tenant_id=tenant_id))
