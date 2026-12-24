"""Pydantic request and response schemas for intent classification."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.core.config import INTENT_MAX_TEXT_LENGTH


class IntentClassifyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=1, max_length=INTENT_MAX_TEXT_LENGTH)
    context: dict[str, Any] | None = Field(default=None)
    tenant_id: str | None = Field(default=None, max_length=128)
    bypass_cache: bool = Field(default=False)

    @field_validator("text")
    @classmethod
    def _validate_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("text cannot be empty or whitespace only.")
        return cleaned

    @field_validator("context")
    @classmethod
    def _validate_context(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is None:
            return None
        if len(value) > 50:
            raise ValueError("context contains too many keys (maximum 50).")
        turns = value.get("turns") or value.get("history")
        if turns is not None and not isinstance(turns, list):
            raise ValueError("context.turns / context.history must be a list.")
        if isinstance(turns, list) and len(turns) > 20:
            raise ValueError("context conversation history exceeds maximum 20 turns.")
        return value


class IntentClassifyResponse(BaseModel):
    intent: str | None = Field(
        default=None,
        description='Exact trained model label ("policy questions", "recommendation system", "agent") or null if unclear.',
    )
    canonical_intent: str | None = Field(
        default=None,
        description='Canonical routing key ("policy", "recommendation", "agentic") or null.',
    )
    confidence: float = Field(..., ge=0.0, le=1.0)
    model_version: str
    fallback_used: bool
    stage: str
    language: str = "en"
    message: str = ""
    scores: dict[str, float] | None = None
    cached: bool = False
    cached_at: str | None = None
    cache_ttl_remaining: int | None = None
