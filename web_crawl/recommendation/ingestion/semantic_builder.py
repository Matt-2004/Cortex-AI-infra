"""Generic entity-to-text converter producing clean, consistent semantic representations."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from web_crawl.network_filter import redact_sensitive_text
from web_crawl.recommendation.schemas.entity import UniversalEntity

_EXCLUDED_SEMANTIC_KEYS = {
    "id",
    "_id",
    "uuid",
    "sku",
    "slug",
    "source_record_id",
    "created_at",
    "updated_at",
    "published_at",
    "thumbnail_public_id",
    "currency",
    "is_free",
    "review_count",
}

_JS_OR_URL_NOISE_RE = re.compile(
    r"(?:https?://\S+|/_next/\S+|javascript:\S+|\bwindow\.__\w+\b|\bfunction\s*\([^)]*\))",
    re.IGNORECASE,
)
_WS_RE = re.compile(r"\s+")


def _clean_segment(text: str) -> str:
    no_secret = redact_sensitive_text(text)
    no_noise = _JS_OR_URL_NOISE_RE.sub("", no_secret)
    return _WS_RE.sub(" ", no_noise).strip()


def _format_attribute_phrase(key: str, value: Any, attributes: dict[str, Any]) -> str | None:
    if value is None or value == "" or value == [] or key in _EXCLUDED_SEMANTIC_KEYS:
        return None

    if key == "price":
        if attributes.get("is_free") or value == 0 or value == 0.0:
            return "Price: free"
        currency = attributes.get("currency")
        price_str = f"{value:g}" if isinstance(value, (int, float)) else str(value)
        return f"Price: {price_str} {currency}" if currency else f"Price: {price_str}"

    if key == "rating":
        rev = attributes.get("review_count")
        if rev:
            return f"Rating: {value}/5 ({rev} reviews)"
        return f"Rating: {value}/5"

    if key == "availability":
        return "Availability: available" if value is True else "Availability: unavailable"

    if key == "duration_weeks":
        return f"Duration: {value:g} weeks" if isinstance(value, (int, float)) else f"Duration: {value} weeks"

    if key == "duration_days":
        return f"Duration: {value:g} days" if isinstance(value, (int, float)) else f"Duration: {value} days"

    if key == "duration_minutes":
        if isinstance(value, (int, float)):
            if value >= 60:
                hours = int(value // 60)
                mins = int(round(value % 60))
                return f"Duration: {hours}h {mins}m" if mins else f"Duration: {hours}h"
            return f"Duration: {value:g} minutes"
        return f"Duration: {value} minutes"

    if key == "weight_kg":
        return f"Weight: {value:g} kg" if isinstance(value, (int, float)) else f"Weight: {value} kg"

    label = key.replace("_", " ").capitalize()
    if isinstance(value, list):
        clean_items = [_clean_segment(str(x)) for x in value[:10] if str(x).strip()]
        if not clean_items:
            return None
        return f"{label}: {', '.join(clean_items)}"

    if isinstance(value, bool):
        return f"{label}: {'yes' if value else 'no'}"

    clean_val = _clean_segment(str(value))
    if not clean_val:
        return None
    return f"{label}: {clean_val}"


def build_semantic_text(entity: UniversalEntity) -> str:
    """Convert meaningful entity attributes into clean natural text for embeddings & reranking.

    Used identically across indexing, retrieval, reranking, and optional model fine-tuning.
    """
    parts: list[str] = []
    seen_lower: set[str] = set()

    def _append(segment: str | None) -> None:
        if not segment:
            return
        cleaned = _clean_segment(segment)
        if not cleaned:
            return
        low = cleaned.lower()
        if low in seen_lower:
            return
        seen_lower.add(low)
        parts.append(cleaned)

    type_label = entity.entity_type.replace("_", " ").capitalize()
    _append(f"{type_label}: {entity.name}")

    if entity.category:
        _append(f"Category: {entity.category}")

    if entity.tags:
        unique_tags = [
            t for t in entity.tags
            if t.lower() != (entity.category or "").lower()
            and t.lower() != entity.name.lower()
        ]
        if unique_tags:
            _append(f"Tags: {', '.join(unique_tags[:12])}")

    # Deterministic attribute ordering so content_hash stays stable across runs
    priority_keys = [
        "difficulty",
        "provider",
        "location",
        "cuisine",
        "price",
        "duration_weeks",
        "duration_days",
        "duration_minutes",
        "total_lessons",
        "stars",
        "rating",
        "availability",
    ]
    attrs = entity.attributes or {}
    ordered_keys = [k for k in priority_keys if k in attrs] + sorted(
        k for k in attrs if k not in priority_keys
    )
    for key in ordered_keys:
        phrase = _format_attribute_phrase(key, attrs[key], attrs)
        _append(phrase)

    if entity.description:
        _append(entity.description)

    return ". ".join(parts).strip()[:3500]


def compute_content_hash(entity: UniversalEntity) -> str:
    """Compute a stable SHA-256 hash over semantic text + attributes to detect changes."""
    payload = {
        "entity_type": entity.entity_type,
        "name": entity.name,
        "description": entity.description,
        "category": entity.category,
        "tags": sorted(entity.tags),
        "attributes": entity.attributes,
        "semantic_text": entity.semantic_text,
    }
    serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()
