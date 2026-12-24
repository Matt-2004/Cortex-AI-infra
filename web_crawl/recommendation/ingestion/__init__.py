"""Universal multi-domain ingestion, normalization, validation, deduplication, and semantic text building."""

from web_crawl.recommendation.ingestion.deduplicator import deduplicate_entities
from web_crawl.recommendation.ingestion.normalizer import normalize_payload_to_entities
from web_crawl.recommendation.ingestion.semantic_builder import build_semantic_text, compute_content_hash
from web_crawl.recommendation.ingestion.validator import validate_raw_entities

__all__ = [
    "build_semantic_text",
    "compute_content_hash",
    "deduplicate_entities",
    "normalize_payload_to_entities",
    "validate_raw_entities",
]
