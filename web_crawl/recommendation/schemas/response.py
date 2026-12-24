"""Structured output and feedback schemas for the recommendation system."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class RecommendationItem(BaseModel):
    """A single grounded recommendation returned to the caller."""

    entity_id: str
    website_id: str
    entity_type: str
    name: str
    description: str | None = None
    category: str | None = None
    relevant_attributes: dict[str, Any] = Field(default_factory=dict)
    price: dict[str, Any] | None = None
    source_url: str | None = None
    image_url: str | None = None
    ranking_score: float
    signal_scores: dict[str, float] = Field(default_factory=dict)
    explanation: str


class RecommendationResponse(BaseModel):
    """Complete explainable, source-grounded recommendation response."""

    query: str
    website_id: str | None = None
    parsed_query: dict[str, Any] = Field(default_factory=dict)
    recommendations: list[RecommendationItem] = Field(default_factory=list)
    total_candidates_considered: int = 0
    total_after_hard_filters: int = 0
    constraints_relaxed: bool = False
    suggested_relaxations: list[str] = Field(default_factory=list)
    message: str | None = None
    retrieval_method: str = "hybrid_rrf+cross_encoder"
    embedding_model_version: str = ""
    reranker_model: str | None = None
    latency_ms: float = 0.0
    warnings: list[str] = Field(default_factory=list)


class IngestionResult(BaseModel):
    """Summary returned after ingesting and indexing a website's extracted data."""

    website_id: str
    entities_received: int = 0
    entities_ingested: int = 0
    entities_updated: int = 0
    entities_unchanged: int = 0
    entities_removed: int = 0
    duplicates_removed: int = 0
    invalid_skipped: int = 0
    detected_entity_types: list[str] = Field(default_factory=list)
    registered_schemas: list[str] = Field(default_factory=list)
    embeddings_generated: int = 0
    embeddings_cached: int = 0
    warnings: list[str] = Field(default_factory=list)


class FeedbackType(StrEnum):
    IMPRESSION = "impression"
    CLICK = "click"
    RATING = "rating"
    BOOKING = "booking"
    PURCHASE = "purchase"
    THUMBS_UP = "thumbs_up"
    THUMBS_DOWN = "thumbs_down"
    DISMISS = "dismiss"


class FeedbackEvent(BaseModel):
    """User interaction or explicit feedback event for future evaluation and fine-tuning."""

    event_id: str | None = None
    website_id: str
    session_id: str | None = None
    query: str
    entity_id: str
    feedback_type: FeedbackType
    rating_value: float | None = Field(default=None, ge=0.0, le=5.0)
    rank_position: int | None = Field(default=None, ge=1)
    dwell_time_s: float | None = Field(default=None, ge=0.0)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
