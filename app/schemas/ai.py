"""Pydantic request and response schemas for unified AI orchestration."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

from app.core.config import INTENT_MAX_TEXT_LENGTH
from app.schemas.crawl import CrawlOptions, CrawlResponse
from app.schemas.intent import IntentClassifyResponse


class AIProcessRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    message: str = Field(..., min_length=1, max_length=INTENT_MAX_TEXT_LENGTH)
    website_id: str | None = Field(default=None, max_length=128)
    website_url: str | None = Field(default=None, max_length=2048)
    organization_id: UUID | None = Field(
        default=None,
        validation_alias=AliasChoices("organization_id", "organizationId"),
    )
    session_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices("session_id", "sessionId", "conversation_id", "conversationId"),
        max_length=128,
    )
    context: dict[str, Any] | None = None
    crawl: bool = Field(
        default=False,
        description="Explicit opt-in flag to crawl website_url (disabled by default).",
    )
    crawl_options: CrawlOptions | None = None

    @field_validator("message")
    @classmethod
    def _validate_message(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("message cannot be empty or whitespace only.")
        return cleaned


class PipelineExecutionResult(BaseModel):
    pipeline: str
    status: str
    implemented: bool
    message: str | None = None
    data: dict[str, Any] | None = None


class AIProcessResponse(BaseModel):
    status: str
    intent: IntentClassifyResponse
    pipeline: PipelineExecutionResult
    crawl: CrawlResponse | None = None
    website_id: str | None = None
