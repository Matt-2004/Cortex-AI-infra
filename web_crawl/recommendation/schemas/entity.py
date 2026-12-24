"""Universal hybrid entity schema supporting arbitrary website domains."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class EntityRelationship(BaseModel):
    """Typed link from an entity to a related entity (e.g., course -> instructor, hotel -> brand)."""

    relation: str = Field(..., min_length=1, max_length=64)
    target_id: str | None = None
    target_name: str | None = None
    target_type: str | None = None


class ExtractionProvenance(BaseModel):
    """Tracks where and how an entity record was extracted."""

    extraction_source: str = "unknown"
    extraction_sources: list[str] = Field(default_factory=list)
    source_record_id: str | None = None
    crawl_timestamp: datetime | None = None
    schema_version: str = "1.0"


class UniversalEntity(BaseModel):
    """Hybrid standardized + dynamic-attributes representation of any recommendable item.

    Never fabricates missing fields: absent values remain `None` or omitted from `attributes`.
    """

    model_config = ConfigDict(extra="ignore")

    id: str = Field(..., min_length=1, max_length=160)
    website_id: str = Field(..., min_length=1, max_length=128)
    entity_type: str = Field(..., min_length=1, max_length=64)
    name: str = Field(..., min_length=1, max_length=300)
    description: str | None = Field(default=None, max_length=3000)
    category: str | None = Field(default=None, max_length=128)
    tags: list[str] = Field(default_factory=list)
    attributes: dict[str, Any] = Field(default_factory=dict)
    relationships: list[EntityRelationship] = Field(default_factory=list)
    semantic_text: str = Field(default="", max_length=4000)
    source_url: str | None = Field(default=None, max_length=2048)
    image_urls: list[str] = Field(default_factory=list)
    provenance: ExtractionProvenance = Field(default_factory=ExtractionProvenance)
    content_hash: str | None = None
    schema_version: str = "1.0"
    last_updated: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("entity_type", "website_id", mode="before")
    @classmethod
    def _normalize_identifier(cls, value: Any) -> str:
        text = str(value or "").strip().lower()
        return text or "item"

    @field_validator("name", mode="before")
    @classmethod
    def _clean_name(cls, value: Any) -> str:
        return " ".join(str(value or "").split()).strip()

    @field_validator("tags", "image_urls", mode="before")
    @classmethod
    def _dedup_str_list(cls, value: Any) -> list[str]:
        if not value:
            return []
        if isinstance(value, str):
            value = [value]
        seen: set[str] = set()
        out: list[str] = []
        for item in value:
            s = str(item).strip()
            if s and s.lower() not in seen:
                seen.add(s.lower())
                out.append(s)
        return out
