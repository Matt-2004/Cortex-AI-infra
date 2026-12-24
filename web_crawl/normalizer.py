"""Data cleaning, price/URL/field normalization, deduplication, and provenance merging."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urljoin

from .url_validator import canonicalize_url

_WHITESPACE_RE = re.compile(r"\s+")
_CURRENCY_SYMBOLS = {
    "$": "USD",
    "€": "EUR",
    "£": "GBP",
    "¥": "JPY",
    "₹": "INR",
    "฿": "THB",
}
_CURRENCY_CODE_RE = re.compile(r"\b(USD|EUR|GBP|JPY|INR|THB|AUD|CAD|SGD|CHF|CNY)\b", re.IGNORECASE)
_NUMBER_RE = re.compile(r"(\d[\d,]*(?:\.\d{1,2})?)")

SOURCE_PRIORITY = {
    "json_ld": 6,
    "json_api": 5,
    "next_data": 4,
    "rsc_payload": 3,
    "microdata": 3,
    "xml_api": 3,
    "html_cards": 2,
    "llm_fallback": 1,
}


def normalize_whitespace(text: str | None) -> str | None:
    if text is None:
        return None
    cleaned = _WHITESPACE_RE.sub(" ", str(text)).strip()
    return cleaned or None


def normalize_price(
    raw_price: Any,
    currency_hint: str | None = None,
) -> dict[str, Any] | None:
    """Parse numeric or string price into a consistent structured object without guessing missing fields."""
    if raw_price is None:
        return None

    if isinstance(raw_price, dict):
        # Already normalized or structured price object
        amount = raw_price.get("amount") if "amount" in raw_price else raw_price.get("value")
        curr = raw_price.get("currency") or currency_hint
        if isinstance(amount, (int, float)):
            return {
                "amount": round(float(amount), 2),
                "currency": str(curr).upper() if curr else None,
                "is_free": float(amount) == 0.0,
                "raw": str(raw_price.get("raw") or amount),
            }
        return None

    if isinstance(raw_price, (int, float)) and not isinstance(raw_price, bool):
        amount_val = round(float(raw_price), 2)
        return {
            "amount": amount_val,
            "currency": currency_hint.upper() if currency_hint else None,
            "is_free": amount_val == 0.0,
            "raw": str(raw_price),
        }

    if isinstance(raw_price, str):
        raw_clean = normalize_whitespace(raw_price)
        if not raw_clean:
            return None
        if raw_clean.lower() == "free":
            return {
                "amount": 0.0,
                "currency": currency_hint.upper() if currency_hint else None,
                "is_free": True,
                "raw": raw_clean,
            }

        currency = currency_hint.upper() if currency_hint else None
        for sym, code in _CURRENCY_SYMBOLS.items():
            if sym in raw_clean:
                currency = code
                break
        if not currency:
            code_match = _CURRENCY_CODE_RE.search(raw_clean)
            if code_match:
                currency = code_match.group(1).upper()

        num_match = _NUMBER_RE.search(raw_clean)
        if not num_match:
            return None

        try:
            amount_val = round(float(num_match.group(1).replace(",", "")), 2)
        except ValueError:
            return None

        return {
            "amount": amount_val,
            "currency": currency,
            "is_free": amount_val == 0.0,
            "raw": raw_clean,
        }

    return None


def resolve_media_url(raw_url: str | None, base_url: str) -> str | None:
    if not raw_url or not isinstance(raw_url, str):
        return None
    cleaned = raw_url.strip()
    if not cleaned or cleaned.startswith(("data:", "javascript:", "#")):
        return None
    return urljoin(base_url, cleaned)


def normalize_entity(entity: dict[str, Any], *, base_url: str) -> dict[str, Any] | None:
    """Clean and normalize a single extracted business entity."""
    name = normalize_whitespace(entity.get("name"))
    if not name or len(name) < 2:
        return None

    source = str(entity.get("extraction_source") or "unknown")
    source_url = canonicalize_url(str(entity.get("source_url") or base_url), base_url=base_url) or base_url

    normalized: dict[str, Any] = {
        "entity_type": str(entity.get("entity_type") or "item").lower().strip(),
        "name": name,
        "source_url": source_url,
        "extraction_source": source,
    }

    if entity.get("id") not in (None, ""):
        normalized["id"] = str(entity["id"]).strip()

    description = normalize_whitespace(entity.get("description"))
    if description and description.lower() != name.lower():
        normalized["description"] = description[:1000]

    price_obj = normalize_price(entity.get("price"), currency_hint=entity.get("currency"))
    if price_obj is not None:
        normalized["price"] = price_obj

    category = normalize_whitespace(entity.get("category"))
    categories_raw = entity.get("categories")
    categories: list[str] = []
    if isinstance(categories_raw, list):
        for cat in categories_raw:
            c = normalize_whitespace(cat)
            if c and c not in categories:
                categories.append(c)
    if category and category not in categories:
        categories.insert(0, category)
    if categories:
        normalized["category"] = categories[0]
        if len(categories) > 1:
            normalized["categories"] = categories

    level = normalize_whitespace(entity.get("level"))
    if level:
        normalized["level"] = level

    provider = normalize_whitespace(entity.get("provider"))
    if provider:
        normalized["provider"] = provider

    if entity.get("rating") is not None:
        try:
            rating_val = round(float(entity["rating"]), 2)
            if 0.0 <= rating_val <= 5.0:
                normalized["rating"] = rating_val
        except (TypeError, ValueError):
            pass

    if entity.get("review_count") is not None:
        try:
            rev = int(entity["review_count"])
            if rev >= 0:
                normalized["review_count"] = rev
        except (TypeError, ValueError):
            pass

    url_val = entity.get("url")
    if isinstance(url_val, str) and url_val.strip():
        resolved_url = canonicalize_url(url_val, base_url=base_url)
        if resolved_url:
            normalized["url"] = resolved_url
    elif isinstance(entity.get("slug"), str) and entity["slug"].strip():
        normalized["slug"] = entity["slug"].strip()

    image_val = resolve_media_url(entity.get("image"), base_url=base_url)
    if image_val:
        normalized["image"] = image_val

    if isinstance(entity.get("relationships"), dict) and entity["relationships"]:
        normalized["relationships"] = entity["relationships"]

    if isinstance(entity.get("attributes"), dict) and entity["attributes"]:
        clean_attrs = {
            str(k): v
            for k, v in entity["attributes"].items()
            if v not in (None, "", [], {})
        }
        if clean_attrs:
            normalized["attributes"] = clean_attrs

    return normalized


def _entity_dedup_key(ent: dict[str, Any]) -> str:
    if ent.get("id"):
        return f"id:{ent['entity_type']}:{ent['id']}"
    if ent.get("url"):
        return f"url:{ent['url']}"
    norm_name = re.sub(r"[^a-z0-9]+", " ", ent["name"].lower()).strip()
    return f"name:{ent['entity_type']}:{norm_name}"


def _merge_two_entities(primary: dict[str, Any], secondary: dict[str, Any]) -> dict[str, Any]:
    """Merge complementary fields from secondary into primary while keeping higher-priority data."""
    p_rank = SOURCE_PRIORITY.get(primary.get("extraction_source", ""), 0)
    s_rank = SOURCE_PRIORITY.get(secondary.get("extraction_source", ""), 0)

    base, incoming = (dict(primary), secondary) if p_rank >= s_rank else (dict(secondary), primary)

    sources: list[str] = []
    for src_holder in (base, incoming):
        if isinstance(src_holder.get("extraction_sources"), list):
            for s in src_holder["extraction_sources"]:
                if s not in sources:
                    sources.append(s)
        elif src_holder.get("extraction_source") and src_holder["extraction_source"] not in sources:
            sources.append(src_holder["extraction_source"])

    for key, val in incoming.items():
        if key in ("extraction_source", "extraction_sources", "source_url"):
            continue
        if key not in base or base[key] in (None, "", [], {}):
            base[key] = val
        elif key == "price" and isinstance(val, dict) and isinstance(base[key], dict):
            # Fill missing currency from complementary source when amounts agree
            if not base[key].get("currency") and val.get("currency"):
                if base[key].get("amount") == val.get("amount"):
                    merged_price = dict(base[key])
                    merged_price["currency"] = val["currency"]
                    base[key] = merged_price
        elif key == "description" and isinstance(val, str) and isinstance(base[key], str):
            if len(val) > len(base[key]) + 20:
                base[key] = val
        elif key == "attributes" and isinstance(val, dict) and isinstance(base[key], dict):
            merged_attrs = dict(val)
            merged_attrs.update(base[key])
            base[key] = merged_attrs
        elif key == "relationships" and isinstance(val, dict) and isinstance(base[key], dict):
            merged_rels = dict(val)
            merged_rels.update(base[key])
            base[key] = merged_rels

    # Avoid duplicating provider/author name inside generic badge categories
    provider = base.get("provider")
    if isinstance(provider, str) and isinstance(base.get("categories"), list):
        filtered_cats = [c for c in base["categories"] if c.lower() != provider.lower()]
        if len(filtered_cats) <= 1:
            base.pop("categories", None)
            if filtered_cats and not base.get("category"):
                base["category"] = filtered_cats[0]
        else:
            base["categories"] = filtered_cats

    if len(sources) > 1:
        base["extraction_sources"] = sources
    return base


def deduplicate_and_merge_entities(
    raw_entities: list[dict[str, Any]],
    *,
    base_url: str,
) -> list[dict[str, Any]]:
    """Normalize, deduplicate, and merge extracted entities across all deterministic/LLM sources."""
    merged_by_key: dict[str, dict[str, Any]] = {}
    name_index: dict[str, str] = {}

    for raw in raw_entities:
        norm = normalize_entity(raw, base_url=base_url)
        if not norm:
            continue

        key = _entity_dedup_key(norm)
        norm_name_key = re.sub(r"[^a-z0-9]+", " ", norm["name"].lower()).strip()

        # Also match across sources where one has a URL/ID and another only has the exact same name
        existing_key = key if key in merged_by_key else name_index.get(norm_name_key)
        if existing_key and existing_key in merged_by_key:
            merged_by_key[existing_key] = _merge_two_entities(merged_by_key[existing_key], norm)
        else:
            merged_by_key[key] = norm
            if norm_name_key:
                name_index[norm_name_key] = key

    return list(merged_by_key.values())
