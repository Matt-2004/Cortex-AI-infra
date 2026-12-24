"""Universal Intermediate Representation (UIR) and ingestion domain schemas."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class JobStatus(StrEnum):
    PENDING = "pending"
    DISCOVERING = "discovering"
    CRAWLING = "crawling"
    CLASSIFYING = "classifying"
    EXTRACTING = "extracting"
    PROCESSING = "processing"
    EMBEDDING = "embedding"
    INDEXING = "indexing"
    READY = "ready"
    PARTIALLY_READY = "partially_ready"
    FAILED = "failed"
    CANCELLED = "cancelled"


class PageType(StrEnum):
    ENTITY_LISTING = "entity_listing"
    ENTITY_DETAIL = "entity_detail"
    POLICY = "policy"
    FAQ = "faq"
    PRICING = "pricing"
    GENERAL_INFORMATION = "general_information"
    CONTACT = "contact"
    NAVIGATION = "navigation"
    IRRELEVANT = "irrelevant"
    UNKNOWN = "unknown"


class ProcessingTarget(StrEnum):
    RECOMMENDATION = "recommendation"
    RAG = "rag"


class IngestionOptions(BaseModel):
    """Optional advanced crawl & ingestion controls — never required from end users."""

    model_config = ConfigDict(extra="forbid")

    max_depth: int = Field(default=3, ge=0, le=6)
    max_pages: int = Field(default=50, ge=1, le=500)
    max_execution_time_s: float = Field(default=300.0, ge=10.0, le=1800.0)
    max_response_bytes: int = Field(default=5_000_000, ge=50_000, le=20_000_000)
    max_concurrency: int = Field(default=4, ge=1, le=16)
    rate_limit_delay_s: float = Field(default=0.25, ge=0.0, le=10.0)
    same_domain_only: bool = True
    respect_robots_txt: bool = True
    discover_sitemap: bool = True
    follow_pagination: bool = True
    max_pagination_pages: int = Field(default=5, ge=1, le=25)
    chunk_size_tokens: int = Field(default=400, ge=80, le=2000)
    chunk_overlap_tokens: int = Field(default=75, ge=0, le=500)
    enable_llm_classifier_fallback: bool = False
    force_refresh: bool = False


class PageContentIR(BaseModel):
    """Standardized extracted content payload inside CrawlPageIR."""

    markdown: str = ""
    cleaned_text: str = ""
    structured_data: list[dict[str, Any]] = Field(default_factory=list)
    api_data: list[dict[str, Any]] = Field(default_factory=list)
    headings: list[dict[str, str]] = Field(default_factory=list)
    tables: list[dict[str, Any]] = Field(default_factory=list)
    internal_links: list[dict[str, str]] = Field(default_factory=list)
    images: list[str] = Field(default_factory=list)


class PageMetadataIR(BaseModel):
    """Provenance, caching, and incremental refresh metadata for a crawled page."""

    language: str = "en"
    status_code: int | None = None
    crawl_status: str = "success"
    content_hash: str = ""
    crawl_timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    )
    extraction_version: str = "v1"
    extraction_method: str = "deterministic"
    etag: str | None = None
    last_modified: str | None = None
    not_modified: bool = False
    page_metadata: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class CrawlPageIR(BaseModel):
    """Universal Intermediate Representation (UIR) connecting crawling and downstream pipelines."""

    website_id: str
    tenant_id: str = "default"
    page_id: str
    url: str
    canonical_url: str
    title: str | None = None
    anchor_text: str | None = None
    depth: int = 0
    page_types: list[str] = Field(default_factory=list)
    processing_targets: list[str] = Field(default_factory=list)
    classification_confidence: float = 0.0
    classification_evidence: list[str] = Field(default_factory=list)
    content: PageContentIR = Field(default_factory=PageContentIR)
    metadata: PageMetadataIR = Field(default_factory=PageMetadataIR)


class DocumentSection(BaseModel):
    heading: str
    level: int = 2
    heading_path: list[str] = Field(default_factory=list)
    content: str
    tables: list[dict[str, Any]] = Field(default_factory=list)


class ExtractedDocument(BaseModel):
    """Source-grounded policy or informational document extracted from a website page."""

    document_id: str
    website_id: str
    tenant_id: str = "default"
    document_type: str
    title: str
    source_url: str
    canonical_url: str
    language: str = "en"
    effective_date: str | None = None
    content_hash: str
    raw_text: str
    sections: list[DocumentSection] = Field(default_factory=list)
    chunk_count: int = 0
    last_updated: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    )


class DocumentChunkRecord(BaseModel):
    """Heading-aware semantic chunk stored in the Document Vector Index."""

    chunk_id: str
    document_id: str
    website_id: str
    tenant_id: str = "default"
    document_type: str
    title: str
    section: str = ""
    heading_path: list[str] = Field(default_factory=list)
    chunk_index: int = 0
    content: str
    token_count: int = 0
    source_url: str
    content_hash: str
    embedding_model_version: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class WebsiteStatistics(BaseModel):
    pages_discovered: int = 0
    pages_crawled: int = 0
    pages_failed: int = 0
    pages_unchanged: int = 0
    crawl_coverage: float = 0.0
    page_classification_distribution: dict[str, int] = Field(default_factory=dict)
    entities_discovered: int = 0
    entities_indexed: int = 0
    duplicate_entities_removed: int = 0
    documents_indexed: int = 0
    chunks_indexed: int = 0
    embeddings_generated: int = 0
    embeddings_cached: int = 0
    duration_ms: float = 0.0


class WebsiteCapabilities(BaseModel):
    recommendation: dict[str, Any] = Field(default_factory=lambda: {"ready": False, "entities": 0})
    policy_question: dict[str, Any] = Field(default_factory=lambda: {"ready": False, "documents": 0, "chunks": 0})
    agentic: dict[str, Any] = Field(default_factory=lambda: {"ready": False, "reason": "not_implemented"})


class WebsiteRecord(BaseModel):
    website_id: str
    tenant_id: str = "default"
    root_url: str
    canonical_root_url: str
    domain: str
    language: str = "en"
    status: JobStatus = JobStatus.PENDING
    index_version: int = 0
    entity_index_version: int = 0
    document_index_version: int = 0
    latest_job_id: str | None = None
    statistics: WebsiteStatistics = Field(default_factory=WebsiteStatistics)
    capabilities: WebsiteCapabilities = Field(default_factory=WebsiteCapabilities)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    )
    updated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    )


class IngestionJobRecord(BaseModel):
    job_id: str
    website_id: str
    tenant_id: str = "default"
    url: str
    status: JobStatus = JobStatus.PENDING
    is_refresh: bool = False
    options: IngestionOptions = Field(default_factory=IngestionOptions)
    statistics: WebsiteStatistics = Field(default_factory=WebsiteStatistics)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    )
    started_at: str | None = None
    completed_at: str | None = None
    updated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    )
