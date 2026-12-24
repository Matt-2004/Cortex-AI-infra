"""Pydantic request and response schemas for web crawling."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator


class CrawlOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    capture_network_requests: bool = True
    scan_full_page: bool = True
    force_refresh: bool = False
    max_depth: int = Field(default=0, ge=0, le=5)
    max_pages: int = Field(default=1, ge=1, le=25)
    discover_sitemap: bool = False
    respect_robots_txt: bool = True
    timeout_seconds: float | None = Field(default=None, ge=5.0, le=180.0)
    max_retries: int = Field(default=1, ge=0, le=3)


class CrawlRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str = Field(..., min_length=1, max_length=2048)
    force_refresh: bool = Field(
        default=False,
        description="Bypass cache read and refresh cached crawl output.",
    )
    options: CrawlOptions = Field(default_factory=CrawlOptions)
    website_id: str | None = Field(default=None, max_length=128)

    @field_validator("url")
    @classmethod
    def _strip_url(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("url cannot be empty.")
        return cleaned


class CrawlMetadata(BaseModel):
    cached: bool = False
    cached_at: str | None = None
    cache_ttl_remaining: int | None = None
    content_hash: str | None = None
    extraction_version: str | None = None
    extraction_method: str | None = None
    entity_count: int = 0
    api_response_count: int = 0
    pages_crawled: int = 1
    duration_ms: float | None = None
    warnings: list[str] = Field(default_factory=list)


class CrawlResponse(BaseModel):
    success: bool
    url: str
    final_url: str | None = None
    status_code: int | None = None
    crawl_status: str
    data: dict[str, Any] = Field(
        default_factory=dict,
        description="Heterogeneous structured website extraction output.",
    )
    metadata: CrawlMetadata


class CrawlIngestRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    url: str = Field(..., min_length=1, max_length=2048)
    website_id: str | None = Field(default=None, max_length=128)
    organization_id: UUID | None = Field(
        default=None,
        validation_alias=AliasChoices("organization_id", "organizationId"),
    )
    force_refresh: bool = False
    index_products: bool = Field(
        default=True,
        description="Embed and store extracted products/courses/entities into the recommendation vector store.",
    )
    index_policy: bool = Field(
        default=True,
        description="In local dev mode with organization_id, chunk and embed page text into local document_chunks.",
    )
    prune_missing: bool = False
    options: CrawlOptions = Field(default_factory=CrawlOptions)

    @field_validator("url")
    @classmethod
    def _strip_ingest_url(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("url cannot be empty.")
        return cleaned


class CrawlIngestResponse(BaseModel):
    success: bool
    url: str
    website_id: str | None = None
    crawl: CrawlResponse
    products_indexed: dict[str, Any] | None = None
    policy_indexed: dict[str, Any] | None = None
