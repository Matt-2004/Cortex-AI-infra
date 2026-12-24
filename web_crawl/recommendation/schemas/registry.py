"""Dynamic entity schema registry seeded with Schema.org ontology."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

_VALID_TYPE_RE = re.compile(r"^[a-z][a-z0-9_]{1,48}$")
_VALID_ATTR_RE = re.compile(r"^[a-z][a-z0-9_]{0,62}$")


class AttributeSpec(BaseModel):
    """Metadata describing an attribute type and filterability."""

    name: str
    value_type: str = "string"  # string | number | boolean | list | object
    filterable: bool = True
    semantic: bool = True
    unit: str | None = None


class EntitySchemaDefinition(BaseModel):
    """Registered schema for a single entity type (Schema.org or dynamically discovered)."""

    entity_type: str
    schema_org_type: str | None = None
    version: str = "1.0"
    aliases: list[str] = Field(default_factory=list)
    attributes: dict[str, AttributeSpec] = Field(default_factory=dict)
    is_custom: bool = False


def _infer_value_type(value: Any) -> str:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, list):
        return "list"
    if isinstance(value, dict):
        return "object"
    return "string"


def _default_schema_org_definitions() -> dict[str, EntitySchemaDefinition]:
    """Seed registry with common Schema.org entity types and shared attributes."""
    common_attrs = {
        "price": AttributeSpec(name="price", value_type="number"),
        "currency": AttributeSpec(name="currency", value_type="string"),
        "is_free": AttributeSpec(name="is_free", value_type="boolean"),
        "rating": AttributeSpec(name="rating", value_type="number"),
        "review_count": AttributeSpec(name="review_count", value_type="number"),
        "availability": AttributeSpec(name="availability", value_type="boolean"),
        "location": AttributeSpec(name="location", value_type="string"),
        "provider": AttributeSpec(name="provider", value_type="string"),
        "language": AttributeSpec(name="language", value_type="string"),
    }

    def _make(
        etype: str,
        sorg: str,
        aliases: list[str],
        extra: dict[str, str],
    ) -> EntitySchemaDefinition:
        attrs = {k: v.model_copy() for k, v in common_attrs.items()}
        for k, vt in extra.items():
            attrs[k] = AttributeSpec(name=k, value_type=vt)
        return EntitySchemaDefinition(
            entity_type=etype,
            schema_org_type=sorg,
            aliases=aliases,
            attributes=attrs,
            is_custom=False,
        )

    defs = [
        _make(
            "course",
            "https://schema.org/Course",
            ["class", "workshop", "bootcamp", "training", "program", "lesson"],
            {
                "difficulty": "string",
                "duration_minutes": "number",
                "duration_weeks": "number",
                "total_lessons": "number",
                "total_sections": "number",
                "total_enrollments": "number",
                "instructor": "string",
                "format": "string",
            },
        ),
        _make(
            "product",
            "https://schema.org/Product",
            ["item", "merchandise", "goods", "equipment", "device", "sku"],
            {
                "brand": "string",
                "sku": "string",
                "in_stock": "boolean",
                "stock_quantity": "number",
                "color": "string",
                "size": "string",
                "weight_kg": "number",
                "material": "string",
            },
        ),
        _make(
            "hotel",
            "https://schema.org/Hotel",
            ["lodging", "resort", "hostel", "accommodation", "room", "stay", "villa"],
            {
                "stars": "number",
                "city": "string",
                "country": "string",
                "amenities": "list",
                "guests": "number",
                "bedrooms": "number",
                "price_per_night": "number",
            },
        ),
        _make(
            "restaurant",
            "https://schema.org/Restaurant",
            ["cafe", "dining", "bistro", "eatery", "bar", "food"],
            {
                "cuisine": "string",
                "price_tier": "string",
                "city": "string",
                "neighborhood": "string",
                "dietary_options": "list",
                "delivery": "boolean",
            },
        ),
        _make(
            "service",
            "https://schema.org/Service",
            ["consulting", "audit", "plan", "package", "coaching", "treatment"],
            {
                "duration_minutes": "number",
                "delivery_mode": "string",
                "billing_period": "string",
            },
        ),
        _make(
            "membership",
            "https://schema.org/Offer",
            ["subscription", "tier", "pass", "club_plan"],
            {
                "billing_period": "string",
                "benefits": "list",
                "trial_days": "number",
            },
        ),
        _make(
            "article",
            "https://schema.org/Article",
            ["blog", "post", "guide", "tutorial", "news", "paper"],
            {
                "author": "string",
                "read_time_minutes": "number",
                "published_at": "string",
                "topic": "string",
            },
        ),
        _make(
            "event",
            "https://schema.org/Event",
            ["webinar", "conference", "meetup", "concert", "seminar"],
            {
                "start_date": "string",
                "end_date": "string",
                "venue": "string",
                "is_online": "boolean",
            },
        ),
        _make(
            "person",
            "https://schema.org/Person",
            ["coach", "trainer", "instructor", "expert", "author", "specialist"],
            {
                "specialty": "string",
                "experience_years": "number",
                "certifications": "list",
            },
        ),
    ]
    return {d.entity_type: d for d in defs}


class SchemaRegistry:
    """Manages known Schema.org schemas and safely registers newly discovered entity types."""

    def __init__(self) -> None:
        self._schemas: dict[str, EntitySchemaDefinition] = _default_schema_org_definitions()
        self._alias_index: dict[str, str] = {}
        self._rebuild_alias_index()

    def _rebuild_alias_index(self) -> None:
        self._alias_index.clear()
        for etype, schema in self._schemas.items():
            self._alias_index[etype] = etype
            for alias in schema.aliases:
                self._alias_index[alias.lower()] = etype

    def resolve_entity_type(self, raw_type: str | None) -> str:
        """Map an alias or pluralized type to a canonical registered entity type when possible."""
        if not raw_type:
            return "item"
        cleaned = re.sub(r"[^a-z0-9_]+", "_", str(raw_type).strip().lower()).strip("_")
        if not cleaned:
            return "item"
        if cleaned in self._alias_index:
            return self._alias_index[cleaned]
        # Simple singularization fallback (courses -> course, hotels -> hotel)
        if cleaned.endswith("ies") and len(cleaned) > 4:
            singular = cleaned[:-3] + "y"
            if singular in self._alias_index:
                return self._alias_index[singular]
        if cleaned.endswith("s") and len(cleaned) > 3 and not cleaned.endswith("ss"):
            singular = cleaned[:-1]
            if singular in self._alias_index:
                return self._alias_index[singular]
        return cleaned

    def get_schema(self, entity_type: str) -> EntitySchemaDefinition | None:
        resolved = self.resolve_entity_type(entity_type)
        return self._schemas.get(resolved)

    def list_entity_types(self) -> list[str]:
        return sorted(self._schemas.keys())

    def register_or_evolve(
        self,
        entity_type: str,
        observed_attributes: dict[str, Any],
    ) -> EntitySchemaDefinition:
        """Reuse an existing schema or register a validated custom schema for a new entity type.

        Avoids creating per-item schemas by coalescing attributes at the entity-type level.
        """
        canonical_type = self.resolve_entity_type(entity_type)
        if not _VALID_TYPE_RE.match(canonical_type):
            canonical_type = "item"

        existing = self._schemas.get(canonical_type)
        if existing is None:
            # Validate and create a new custom entity-type schema
            attrs: dict[str, AttributeSpec] = {}
            for key, val in observed_attributes.items():
                norm_k = str(key).strip().lower()
                if val is None or not _VALID_ATTR_RE.match(norm_k):
                    continue
                attrs[norm_k] = AttributeSpec(name=norm_k, value_type=_infer_value_type(val))
            created = EntitySchemaDefinition(
                entity_type=canonical_type,
                schema_org_type=None,
                version="1.0",
                attributes=attrs,
                is_custom=True,
            )
            self._schemas[canonical_type] = created
            self._alias_index[canonical_type] = canonical_type
            return created

        # Evolve existing schema cleanly by recording newly discovered valid attributes
        changed = False
        for key, val in observed_attributes.items():
            norm_k = str(key).strip().lower()
            if val is None or not _VALID_ATTR_RE.match(norm_k):
                continue
            if norm_k not in existing.attributes:
                existing.attributes[norm_k] = AttributeSpec(
                    name=norm_k,
                    value_type=_infer_value_type(val),
                )
                changed = True

        if changed:
            major, minor = existing.version.split(".")
            existing.version = f"{major}.{int(minor) + 1}"
        return existing

    def is_known_attribute(self, field_name: str, entity_type: str | None = None) -> bool:
        """Check whether a filter field exists in the target schema or across registered schemas."""
        f = field_name.strip().lower()
        if f in {"entity_type", "website_id", "category", "name", "tags"}:
            return True
        if entity_type:
            schema = self.get_schema(entity_type)
            if schema and f in schema.attributes:
                return True
            return False
        return any(f in schema.attributes for schema in self._schemas.values())

    def get_attribute_type(self, field_name: str, entity_type: str | None = None) -> str | None:
        f = field_name.strip().lower()
        if entity_type:
            schema = self.get_schema(entity_type)
            if schema and f in schema.attributes:
                return schema.attributes[f].value_type
        for schema in self._schemas.values():
            if f in schema.attributes:
                return schema.attributes[f].value_type
        return None
