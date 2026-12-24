"""HTTP routes for web crawling and URL-to-vector ingestion (/api/v1/crawl)."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.dependencies import get_ai_service, get_crawl_service
from app.schemas.crawl import (
    CrawlIngestRequest,
    CrawlIngestResponse,
    CrawlRequest,
    CrawlResponse,
)
from app.services.ai_service import AIService
from app.services.crawl_service import CrawlService

router = APIRouter(prefix="/crawl", tags=["crawl"])


@router.post("", response_model=CrawlResponse)
async def crawl_url(
    body: CrawlRequest,
    crawl_service: CrawlService = Depends(get_crawl_service),
) -> CrawlResponse:
    result = await crawl_service.crawl(
        url=body.url,
        options=body.options.model_dump(exclude_none=True),
        force_refresh=body.force_refresh,
        tenant_scope=body.website_id,
    )
    return CrawlResponse(**result)


@router.post("/ingest", response_model=CrawlIngestResponse)
async def crawl_and_ingest_url(
    body: CrawlIngestRequest,
    ai_service: AIService = Depends(get_ai_service),
) -> CrawlIngestResponse:
    """Crawl a URL, embed extracted products/policy prose, and store in the vector database."""
    result = await ai_service.crawl_and_ingest(body)
    return CrawlIngestResponse(**result)
