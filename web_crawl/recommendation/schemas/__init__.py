"""Pydantic schemas and dynamic schema registry for the recommendation system."""

from web_crawl.recommendation.schemas.entity import EntityRelationship, ExtractionProvenance, UniversalEntity
from web_crawl.recommendation.schemas.query import (
    FilterOperator,
    IntentType,
    MetadataFilter,
    SortPreference,
    StructuredQuery,
)
from web_crawl.recommendation.schemas.registry import EntitySchemaDefinition, SchemaRegistry
from web_crawl.recommendation.schemas.response import (
    FeedbackEvent,
    FeedbackType,
    IngestionResult,
    RecommendationItem,
    RecommendationResponse,
)

__all__ = [
    "EntityRelationship",
    "EntitySchemaDefinition",
    "ExtractionProvenance",
    "FeedbackEvent",
    "FeedbackType",
    "FilterOperator",
    "IngestionResult",
    "IntentType",
    "MetadataFilter",
    "RecommendationItem",
    "RecommendationResponse",
    "SchemaRegistry",
    "SortPreference",
    "StructuredQuery",
    "UniversalEntity",
]
