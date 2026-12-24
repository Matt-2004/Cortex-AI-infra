"""Pydantic request and response schemas for product/entity recommendation routes."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class RecommendationIngestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    website_id: str | None = Field(default=None, max_length=128)
    source_url: str | None = Field(default=None, max_length=2048)
    prune_missing: bool = False
    data: Any = Field(..., description="Product catalog JSON, list of entities, or Crawl4AI processed output.")


class RecommendationQueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=1, max_length=1000)
    website_id: str | None = Field(default=None, max_length=128)
    top_k: int | None = Field(default=None, ge=1, le=25)
    retrieval_mode: str = Field(
        default="hybrid_rerank",
        pattern="^(sparse_only|dense_only|hybrid_rrf|hybrid_rerank)$",
    )
    bypass_cache: bool = False

    @field_validator("query")
    @classmethod
    def _validate_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query cannot be empty or whitespace only.")
        return cleaned


class RecommendationQueryResponse(BaseModel):
    query: str
    website_id: str | None = None
    parsed_query: dict[str, Any] = Field(default_factory=dict)
    recommendations: list[dict[str, Any]] = Field(default_factory=list)
    total_candidates_considered: int = 0
    total_after_hard_filters: int = 0
    constraints_relaxed: bool = False
    suggested_relaxations: list[str] = Field(default_factory=list)
    message: str | None = None
    retrieval_method: str = "hybrid_rerank"
    embedding_model_version: str = ""
    reranker_model: str | None = None
    latency_ms: float = 0.0
    warnings: list[str] = Field(default_factory=list)
    cached: bool = False
    cached_at: str | None = None
    cache_ttl_remaining: int | None = None
