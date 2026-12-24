"""Universal Website Ingestion package for Cortex AI."""

from .discovery import WebsiteIdentity, derive_website_identity, extract_categorized_links_from_html
from .document_pipeline import (
    DocumentBatchResult,
    chunk_document_sections,
    classify_document_type,
    extract_and_chunk_documents,
)
from .embeddings import EmbeddingBatchOutput, SharedEmbeddingService
from .entity_pipeline import EntityBatchResult, discover_and_normalize_entities
from .frontier import CrawlFrontier, FrontierItem
from .page_classifier import PageClassificationResult, WebsitePageClassifier
from .pipeline import UniversalWebsiteIngestionPipeline
from .preprocessor import build_page_ir, compute_page_content_hash, make_page_id
from .schemas import (
    CrawlPageIR,
    DocumentChunkRecord,
    DocumentSection,
    ExtractedDocument,
    IngestionJobRecord,
    IngestionOptions,
    JobStatus,
    PageContentIR,
    PageMetadataIR,
    PageType,
    ProcessingTarget,
    WebsiteCapabilities,
    WebsiteRecord,
    WebsiteStatistics,
)
from .storage import BaseIngestionStore, InMemoryIngestionStore, PostgresIngestionStore

__all__ = [
    "BaseIngestionStore",
    "CrawlFrontier",
    "CrawlPageIR",
    "DocumentBatchResult",
    "DocumentChunkRecord",
    "DocumentSection",
    "EmbeddingBatchOutput",
    "EntityBatchResult",
    "ExtractedDocument",
    "FrontierItem",
    "InMemoryIngestionStore",
    "IngestionJobRecord",
    "IngestionOptions",
    "JobStatus",
    "PageClassificationResult",
    "PageContentIR",
    "PageMetadataIR",
    "PageType",
    "PostgresIngestionStore",
    "ProcessingTarget",
    "SharedEmbeddingService",
    "UniversalWebsiteIngestionPipeline",
    "WebsiteCapabilities",
    "WebsiteIdentity",
    "WebsitePageClassifier",
    "WebsiteRecord",
    "WebsiteStatistics",
    "build_page_ir",
    "chunk_document_sections",
    "classify_document_type",
    "compute_page_content_hash",
    "derive_website_identity",
    "discover_and_normalize_entities",
    "extract_and_chunk_documents",
    "extract_categorized_links_from_html",
    "make_page_id",
]
