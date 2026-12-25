"""Pydantic request and response schemas for Universal Website Ingestion & Job endpoints."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

from website_ingestion.schemas import IngestionOptions


class WebsiteIngestRequest(BaseModel):
    """Minimal onboarding request — requires ONLY `url`; advanced `options` are optional."""

    model_config = ConfigDict(extra="forbid")

    organization_id: UUID | None = Field(default=None, validation_alias=AliasChoices("organization_id", "organizationId"))
    url: str = Field(..., min_length=1, max_length=2048)
    website_id: str | None = Field(default=None, max_length=128)
    options: IngestionOptions | None = None

    @field_validator("url")
    @classmethod
    def _clean_url(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("url cannot be empty.")
        return cleaned


class WebsiteRefreshRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    force_refresh: bool = False
    options: IngestionOptions | None = None


class WebsiteIngestAcceptedResponse(BaseModel):
    website_id: str
    job_id: str
    status: str = "pending"


class WebsiteStatusResponse(BaseModel):
    website_id: str
    tenant_id: str
    domain: str
    root_url: str
    language: str
    status: str
    index_version: int
    entity_index_version: int
    document_index_version: int
    latest_job_id: str | None = None
    statistics: dict[str, Any]
    capabilities: dict[str, Any]
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    updated_at: str


class JobStatusResponse(BaseModel):
    job_id: str
    website_id: str
    tenant_id: str
    url: str
    status: str
    is_refresh: bool
    statistics: dict[str, Any]
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    created_at: str
    started_at: str | None = None
    completed_at: str | None = None
    updated_at: str
