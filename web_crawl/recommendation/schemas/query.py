"""Structured query, filter, and intent models for recommendation requests."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, field_validator


class IntentType(StrEnum):
    POLICY = "policy"
    RECOMMENDATION = "recommendation"
    AGENTIC = "agentic"


class FilterOperator(StrEnum):
    EQ = "eq"
    NEQ = "neq"
    LT = "lt"
    LTE = "lte"
    GT = "gt"
    GTE = "gte"
    IN = "in"
    CONTAINS = "contains"
    EXISTS = "exists"


class MetadataFilter(BaseModel):
    """A single strict constraint that candidates MUST satisfy."""

    field: str = Field(..., min_length=1, max_length=64)
    operator: FilterOperator
    value: Any = None
    currency: str | None = None
    unit: str | None = None

    @field_validator("field", mode="before")
    @classmethod
    def _norm_field(cls, v: Any) -> str:
        return str(v or "").strip().lower()

    @field_validator("currency", mode="before")
    @classmethod
    def _norm_currency(cls, v: Any) -> str | None:
        if v is None:
            return None
        s = str(v).strip().upper()
        return s or None


class SortPreference(BaseModel):
    """Optional ordering hint requested by the user."""

    field: str = Field(..., min_length=1, max_length=64)
    direction: str = Field(default="desc", pattern="^(asc|desc)$")


class StructuredQuery(BaseModel):
    """Parsed natural-language recommendation request separating strict vs soft constraints."""

    raw_query: str = Field(..., min_length=1)
    intent: IntentType = IntentType.RECOMMENDATION
    language: str = "en"
    website_id: str | None = None
    entity_type: str | None = None
    semantic_query: str = ""
    hard_filters: list[MetadataFilter] = Field(default_factory=list)
    soft_preferences: dict[str, Any] = Field(default_factory=dict)
    sort_by: SortPreference | None = None
    top_k: int = Field(default=5, ge=1, le=50)
    warnings: list[str] = Field(default_factory=list)
