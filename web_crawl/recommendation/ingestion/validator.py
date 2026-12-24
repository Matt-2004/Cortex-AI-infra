"""Pydantic entity validation and irrelevant/boilerplate record filtering."""

from __future__ import annotations

import re
from typing import Any

from pydantic import ValidationError

from web_crawl.recommendation.ingestion.semantic_builder import build_semantic_text, compute_content_hash
from web_crawl.recommendation.schemas.entity import UniversalEntity

_NOISE_NAMES = {
    "home",
    "login",
    "log in",
    "sign in",
    "sign up",
    "register",
    "logout",
    "menu",
    "search",
    "loading",
    "loading...",
    "404",
    "not found",
    "page not found",
    "privacy policy",
    "terms of service",
    "cookie policy",
    "contact us",
    "about us",
    "learn more",
    "view all",
}

_BOILERPLATE_NAME_RE = re.compile(
    r"^(?:404|500|error|untitled|n/a|null|undefined|none|\d+\s+items?\s+found)$",
    re.IGNORECASE,
)


def is_irrelevant_record(raw_dict: dict[str, Any]) -> bool:
    """Reject obvious navigation chrome, error placeholders, or empty records."""
    name = str(raw_dict.get("name") or "").strip()
    if len(name) < 2:
        return True
    low = name.lower()
    if low in _NOISE_NAMES or _BOILERPLATE_NAME_RE.match(low):
        return True
    # Require at least description, category, tags, or one dynamic attribute
    has_signal = bool(
        raw_dict.get("description")
        or raw_dict.get("category")
        or raw_dict.get("tags")
        or raw_dict.get("attributes")
    )
    return not has_signal


def validate_raw_entities(
    raw_entities: list[dict[str, Any]],
) -> tuple[list[UniversalEntity], int, list[str]]:
    """Validate normalized dicts into UniversalEntity models and build semantic_text + hashes."""
    valid: list[UniversalEntity] = []
    skipped = 0
    warnings: list[str] = []

    for raw in raw_entities:
        if is_irrelevant_record(raw):
            skipped += 1
            continue
        try:
            entity = UniversalEntity.model_validate(raw)
        except ValidationError as exc:
            skipped += 1
            warnings.append(f"Skipped invalid entity ({raw.get('name', 'unknown')}): {exc.errors()[0]['msg']}")
            continue

        entity.semantic_text = build_semantic_text(entity)
        if len(entity.semantic_text) < 10:
            skipped += 1
            continue
        entity.content_hash = compute_content_hash(entity)
        valid.append(entity)

    return valid, skipped, warnings
