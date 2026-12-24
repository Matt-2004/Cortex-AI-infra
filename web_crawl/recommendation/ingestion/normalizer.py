"""Universal multi-domain JSON normalizer for Crawl4AI outputs and arbitrary nested JSON."""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse

from web_crawl.network_filter import scrub_sensitive_data
from web_crawl.normalizer import normalize_price, normalize_whitespace
from web_crawl.recommendation.schemas.entity import EntityRelationship, ExtractionProvenance
from web_crawl.recommendation.schemas.registry import SchemaRegistry
from web_crawl.url_validator import canonicalize_url

_SNAKE_1 = re.compile(r"(.)([A-Z][a-z]+)")
_SNAKE_2 = re.compile(r"([a-z0-9])([A-Z])")
_DURATION_WEEKS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:weeks?|wks?|สัปดาห์)\b", re.IGNORECASE)
_DURATION_DAYS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:days?|วัน)\b", re.IGNORECASE)
_DURATION_HOURS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:hours?|hrs?|h|ชั่วโมง)\b", re.IGNORECASE)
_DURATION_MINS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:minutes?|mins?|m|นาที)\b", re.IGNORECASE)
_WEIGHT_G_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:g|grams?)\b", re.IGNORECASE)
_WEIGHT_KG_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:kg|kilograms?)\b", re.IGNORECASE)
_THB_RE = re.compile(r"(?:฿|THB|baht|บาท)", re.IGNORECASE)

# Equivalent attribute names normalized into canonical attribute keys
ATTRIBUTE_SYNONYMS: dict[str, str] = {
    "level": "difficulty",
    "skill_level": "difficulty",
    "experience_level": "difficulty",
    "avg_rating": "rating",
    "average_rating": "rating",
    "star_rating": "rating",
    "score": "rating",
    "reviews_count": "review_count",
    "total_reviews": "review_count",
    "num_reviews": "review_count",
    "ratings_count": "review_count",
    "cost": "price",
    "fee": "price",
    "amount": "price",
    "price_per_night": "price",
    "nightly_rate": "price",
    "monthly_price": "price",
    "sale_price": "price",
    "currency_code": "currency",
    "price_currency": "currency",
    "in_stock": "availability",
    "available": "availability",
    "is_available": "availability",
    "total_duration": "duration_minutes",
    "duration_mins": "duration_minutes",
    "enrolled_count": "total_enrollments",
    "enrollment_count": "total_enrollments",
    "student_count": "total_enrollments",
    "total_students": "total_enrollments",
    "lessons_count": "total_lessons",
    "module_count": "total_sections",
    "trainer": "provider",
    "instructor": "provider",
    "coach": "provider",
    "author": "provider",
    "brand": "provider",
    "seller": "provider",
    "vendor": "provider",
    "creator": "provider",
    "city": "location",
    "address": "location",
    "region": "location",
    "neighborhood": "location",
}

TITLE_KEYS = ("name", "title", "headline", "product_name", "course_title", "hotel_name", "restaurant_name", "label")
DESC_KEYS = ("description", "summary", "subtitle", "excerpt", "short_description", "overview", "bio", "body")
CATEGORY_KEYS = ("category", "cuisine", "department", "topic", "specialty", "segment", "genre")
TAG_KEYS = ("tags", "categories", "keywords", "amenities", "features", "dietary_options", "highlights", "benefits")
IMAGE_KEYS = ("image", "image_url", "image_urls", "images", "thumbnail", "thumbnail_url", "cover", "cover_image", "photo", "photos", "poster", "avatar")
URL_KEYS = ("url", "source_url", "href", "link", "permalink")
ID_KEYS = ("id", "_id", "entity_id", "uuid", "sku", "slug")

# Technical / framework keys that should NEVER pollute dynamic attributes
IGNORED_RAW_KEYS = {
    "__v",
    "__typename",
    "thumbnail_public_id",
    "public_id",
    "is_published",
    "extraction_source",
    "extraction_sources",
    "source_url",
    "entity_type",
    "type",
    "html",
    "raw_html",
    "cleaned_html",
    "fit_html",
    "screenshot",
    "mhtml",
    "pdf",
    "network_requests",
    "console_messages",
    "head_fingerprint",
    "cache_status",
    "crawl_stats",
    "dispatch_result",
    "js_execution_result",
}

ENTITY_SIGNAL_KEYS = set(TITLE_KEYS) | set(DESC_KEYS) | set(CATEGORY_KEYS) | set(ATTRIBUTE_SYNONYMS.keys()) | {
    "price",
    "rating",
    "difficulty",
    "location",
    "cuisine",
    "amenities",
    "stars",
    "duration",
    "duration_weeks",
    "duration_minutes",
    "availability",
}


def to_snake_case(key: str) -> str:
    s1 = _SNAKE_1.sub(r"\1_\2", str(key))
    s2 = _SNAKE_2.sub(r"\1_\2", s1)
    return re.sub(r"[^a-z0-9]+", "_", s2.lower()).strip("_")


def derive_website_id(website_id: str | None = None, source_url: str | None = None) -> str:
    """Resolve a clean, stable website identifier."""
    if website_id and website_id.strip():
        return re.sub(r"[^a-z0-9_-]+", "_", website_id.strip().lower()).strip("_") or "default_site"
    if source_url:
        host = (urlparse(source_url).hostname or "").lower().removeprefix("www.")
        if host:
            return re.sub(r"[^a-z0-9_-]+", "_", host).strip("_")
    return "default_site"


def generate_stable_entity_id(
    *,
    website_id: str,
    entity_type: str,
    source_record_id: str | None,
    url: str | None,
    name: str,
) -> str:
    """Create a deterministic entity ID stable across repeated crawls."""
    if source_record_id:
        clean_src = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(source_record_id).strip())[:64]
        return f"{website_id}:{entity_type}:{clean_src}"
    key_material = (canonicalize_url(url) if url else None) or re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()
    digest = hashlib.sha256(f"{website_id}|{entity_type}|{key_material}".encode("utf-8")).hexdigest()[:16]
    return f"{website_id}:{entity_type}:{digest}"


def _parse_duration_fields(raw_val: Any) -> dict[str, float]:
    """Parse duration strings or numbers into normalized numeric attributes."""
    out: dict[str, float] = {}
    if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
        out["duration_minutes"] = float(raw_val)
        return out
    if not isinstance(raw_val, str):
        return out

    w = _DURATION_WEEKS_RE.search(raw_val)
    if w:
        out["duration_weeks"] = float(w.group(1))
    d = _DURATION_DAYS_RE.search(raw_val)
    if d:
        out["duration_days"] = float(d.group(1))
    h = _DURATION_HOURS_RE.search(raw_val)
    m = _DURATION_MINS_RE.search(raw_val)
    if h or m:
        total_mins = (float(h.group(1)) * 60.0 if h else 0.0) + (float(m.group(1)) if m else 0.0)
        out["duration_minutes"] = round(total_mins, 2)
    return out


def _parse_weight_kg(raw_val: Any) -> float | None:
    if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
        return float(raw_val)
    if not isinstance(raw_val, str):
        return None
    kg = _WEIGHT_KG_RE.search(raw_val)
    if kg:
        return round(float(kg.group(1)), 4)
    g = _WEIGHT_G_RE.search(raw_val)
    if g:
        return round(float(g.group(1)) / 1000.0, 4)
    return None


def _extract_images(norm_dict: dict[str, Any], base_url: str | None) -> list[str]:
    imgs: list[str] = []

    def _add(val: Any) -> None:
        if isinstance(val, str):
            s = val.strip()
            if s and not s.startswith(("data:", "javascript:")):
                resolved = canonicalize_url(s, base_url=base_url) or s
                if resolved not in imgs:
                    imgs.append(resolved)
        elif isinstance(val, dict):
            for k in ("url", "src", "secure_url", "href"):
                if isinstance(val.get(k), str):
                    _add(val[k])
                    break
        elif isinstance(val, list):
            for item in val[:5]:
                _add(item)

    for k in IMAGE_KEYS:
        if k in norm_dict:
            _add(norm_dict[k])
    return imgs


def _extract_name_from_nested(val: Any) -> tuple[str | None, str | None]:
    if isinstance(val, str):
        return normalize_whitespace(val), None
    if isinstance(val, dict):
        sn = {to_snake_case(k): v for k, v in val.items()}
        name = None
        for k in ("name", "full_name", "title", "display_name", "label"):
            if isinstance(sn.get(k), str) and sn[k].strip():
                name = normalize_whitespace(sn[k])
                break
        rec_id = sn.get("id") or sn.get("_id")
        return name, (str(rec_id) if rec_id not in (None, "") else None)
    return None, None


def _looks_like_entity_record(obj: dict[str, Any]) -> bool:
    if not isinstance(obj, dict) or len(obj) < 2:
        return False
    sn = {to_snake_case(k): v for k, v in obj.items()}
    has_title = any(isinstance(sn.get(k), str) and len(sn[k].strip()) >= 2 for k in TITLE_KEYS)
    if not has_title:
        return False
    # Exclude Crawl4AI top-level wrapper objects or pagination metadata
    if {"source_url", "crawl_status", "extracted_entities"} <= set(sn.keys()):
        return False
    if {"page", "limit", "total_pages"} <= set(sn.keys()):
        return False
    hits = sum(1 for k, v in sn.items() if k in ENTITY_SIGNAL_KEYS and v not in (None, "", [], {}))
    return hits >= 2


GENERIC_CONTAINER_KEYS = {
    "item",
    "items",
    "data",
    "result",
    "results",
    "record",
    "records",
    "extracted_entities",
    "list",
    "listing",
    "listings",
    "entry",
    "entries",
    "object",
    "objects",
    "page",
    "pages",
    "node",
    "nodes",
    "edge",
    "edges",
    "row",
    "rows",
    "hit",
    "hits",
    "doc",
    "docs",
    "document",
    "documents",
    "catalog",
    "collection",
    "content",
    "payload",
    "response",
    "property",
    "properties",
}


def _infer_entity_type(
    raw_obj: dict[str, Any],
    *,
    container_key: str,
    source_url: str | None,
    registry: SchemaRegistry,
) -> str:
    sn = {to_snake_case(k): v for k, v in raw_obj.items()}
    explicit = sn.get("entity_type") or sn.get("type") or sn.get("@type")
    if isinstance(explicit, str) and explicit.strip():
        resolved = registry.resolve_entity_type(explicit)
        if resolved not in ("item", "offering", "thing"):
            return resolved

    if container_key:
        c_resolved = registry.resolve_entity_type(container_key)
        if c_resolved not in GENERIC_CONTAINER_KEYS and container_key.lower() not in GENERIC_CONTAINER_KEYS:
            return c_resolved

    hint = f"{container_key} {source_url or ''} {' '.join(sn.keys())}".lower()
    for candidate in ("course", "hotel", "restaurant", "membership", "product", "service", "article", "event", "person"):
        if candidate in hint:
            return candidate
    if any(k in sn for k in ("cuisine", "menu", "dietary_options")):
        return "restaurant"
    if any(k in sn for k in ("bedrooms", "check_in", "amenities", "price_per_night", "nightly_rate")):
        return "hotel"
    if any(k in sn for k in ("total_lessons", "curriculum", "syllabus", "instructor", "trainer")):
        return "course"
    if any(k in sn for k in ("sku", "in_stock", "weight", "weight_kg", "brand")):
        return "product"

    if isinstance(explicit, str) and explicit.strip():
        return registry.resolve_entity_type(explicit)
    return "item"


def _flatten_raw_records(
    payload: Any,
    *,
    container_key: str = "",
    depth: int = 0,
    max_records: int = 500,
) -> list[tuple[dict[str, Any], str]]:
    """Extract individual entity dicts from Crawl4AI outputs or arbitrary nested JSON."""
    if depth > 7 or max_records <= 0:
        return []

    records: list[tuple[dict[str, Any], str]] = []

    if isinstance(payload, list):
        for item in payload:
            if len(records) >= max_records:
                break
            if isinstance(item, dict) and _looks_like_entity_record(item):
                records.append((item, container_key))
            elif isinstance(item, (dict, list)):
                records.extend(
                    _flatten_raw_records(
                        item,
                        container_key=container_key,
                        depth=depth + 1,
                        max_records=max_records - len(records),
                    )
                )
        return records

    if isinstance(payload, dict):
        # Fast-path for Crawl4AI processed outputs (single page or multi-page deep crawl)
        if "pages" in payload and isinstance(payload["pages"], list):
            for page in payload["pages"]:
                if len(records) >= max_records:
                    break
                records.extend(
                    _flatten_raw_records(
                        page,
                        container_key="pages",
                        depth=depth + 1,
                        max_records=max_records - len(records),
                    )
                )
        if "extracted_entities" in payload and isinstance(payload["extracted_entities"], list):
            for ent in payload["extracted_entities"]:
                if isinstance(ent, dict) and len(records) < max_records:
                    records.append((ent, "extracted_entities"))
            if records:
                return records

        # Generic nested JSON traversal (skip raw Crawl4AI noise keys)
        for key, val in payload.items():
            kl = to_snake_case(key)
            if kl in IGNORED_RAW_KEYS or kl in ("warnings", "errors", "page_metadata", "main_content", "relevant_internal_links", "useful_api_responses", "debug_artifacts", "pagination", "meta"):
                continue
            if isinstance(val, (list, dict)):
                records.extend(
                    _flatten_raw_records(
                        val,
                        container_key=kl,
                        depth=depth + 1,
                        max_records=max_records - len(records),
                    )
                )

        if not records and _looks_like_entity_record(payload):
            records.append((payload, container_key))

    return records


def normalize_single_record(
    raw_record: dict[str, Any],
    *,
    website_id: str,
    base_url: str | None,
    container_key: str,
    registry: SchemaRegistry,
    crawl_timestamp: datetime | None = None,
) -> dict[str, Any] | None:
    """Normalize one heterogeneous raw record into a UniversalEntity-compatible dict."""
    scrubbed = scrub_sensitive_data(raw_record)
    if not isinstance(scrubbed, dict):
        return None

    sn = {to_snake_case(k): v for k, v in scrubbed.items()}

    # Extract core name
    name: str | None = None
    for k in TITLE_KEYS:
        val = sn.get(k)
        if isinstance(val, str) and val.strip():
            name = normalize_whitespace(val)
            break
    if not name:
        return None

    # Extract description
    description: str | None = None
    for k in DESC_KEYS:
        val = sn.get(k)
        if isinstance(val, str) and val.strip():
            description = normalize_whitespace(val)
            break

    # Extract entity URL and source URL
    entity_url: str | None = None
    for k in URL_KEYS:
        val = sn.get(k)
        if isinstance(val, str) and val.strip():
            resolved = canonicalize_url(val, base_url=base_url) or val.strip()
            entity_url = resolved
            break
    source_url = entity_url or (canonicalize_url(str(sn.get("source_url") or ""), base_url=base_url) if sn.get("source_url") else None) or base_url

    entity_type = _infer_entity_type(
        scrubbed,
        container_key=container_key,
        source_url=source_url,
        registry=registry,
    )

    # Extract source record ID (for deterministic stable entity IDs)
    source_record_id: str | None = None
    for k in ID_KEYS:
        val = sn.get(k)
        if val not in (None, "") and isinstance(val, (str, int)):
            source_record_id = str(val).strip()
            break

    # Extract category & tags
    category: str | None = None
    for k in CATEGORY_KEYS:
        val = sn.get(k)
        if val not in (None, "", []):
            if isinstance(val, list) and val:
                cat_name, _ = _extract_name_from_nested(val[0])
                category = cat_name
            else:
                cat_name, _ = _extract_name_from_nested(val)
                category = cat_name
            if category:
                break

    tags: list[str] = []
    for k in TAG_KEYS:
        val = sn.get(k)
        if isinstance(val, list):
            for elem in val:
                t_name, _ = _extract_name_from_nested(elem)
                if t_name and t_name not in tags:
                    tags.append(t_name)
        elif isinstance(val, str) and val.strip():
            for part in val.split(","):
                p = normalize_whitespace(part)
                if p and p not in tags:
                    tags.append(p)

    # Dynamic attributes + relationships
    attributes: dict[str, Any] = {}
    relationships: list[dict[str, Any]] = []

    # Merge any pre-grouped `attributes` dict first
    pre_attrs = sn.get("attributes")
    flat_attr_inputs: dict[str, Any] = {}
    if isinstance(pre_attrs, dict):
        for ak, av in pre_attrs.items():
            flat_attr_inputs[to_snake_case(ak)] = av
    for k, v in sn.items():
        if k in IGNORED_RAW_KEYS or k in TITLE_KEYS or k in DESC_KEYS or k in IMAGE_KEYS or k in URL_KEYS or k in ID_KEYS or k in ("attributes", "relationships", "tags", "categories", "category"):
            continue
        flat_attr_inputs.setdefault(k, v)

    # Pre-extract currency hint
    currency_hint: str | None = None
    for ck in ("currency", "currency_code", "price_currency"):
        cv = flat_attr_inputs.get(ck)
        if isinstance(cv, str) and cv.strip():
            currency_hint = cv.strip().upper()
            break

    # Extract pre-existing structured relationships
    raw_rels = sn.get("relationships")
    if isinstance(raw_rels, dict):
        for rel_name, rel_val in raw_rels.items():
            t_name, t_id = _extract_name_from_nested(rel_val)
            if t_name or t_id:
                relationships.append(
                    EntityRelationship(
                        relation=to_snake_case(rel_name),
                        target_id=t_id,
                        target_name=t_name,
                    ).model_dump()
                )
    elif isinstance(raw_rels, list):
        for rel in raw_rels:
            if isinstance(rel, dict) and rel.get("relation"):
                relationships.append(rel)

    for raw_k, raw_v in flat_attr_inputs.items():
        if raw_v is None or raw_v == "" or raw_v == [] or raw_v == {}:
            continue
        if raw_k in IGNORED_RAW_KEYS:
            continue

        canonical_k = ATTRIBUTE_SYNONYMS.get(raw_k, raw_k)

        # Price normalization (never guess missing currency)
        if canonical_k == "price":
            local_hint = currency_hint
            if not local_hint and isinstance(raw_v, str) and _THB_RE.search(raw_v):
                local_hint = "THB"
            price_obj = normalize_price(raw_v, currency_hint=local_hint)
            if price_obj is not None:
                attributes["price"] = price_obj["amount"]
                if price_obj.get("currency"):
                    attributes["currency"] = price_obj["currency"]
                attributes["is_free"] = bool(price_obj.get("is_free", False))
            continue

        if canonical_k == "currency":
            if isinstance(raw_v, str) and raw_v.strip():
                attributes["currency"] = raw_v.strip().upper()
            continue

        if canonical_k in ("duration", "duration_minutes", "duration_weeks", "duration_days"):
            if canonical_k == "duration_weeks" and isinstance(raw_v, (int, float)):
                attributes["duration_weeks"] = float(raw_v)
            elif canonical_k == "duration_days" and isinstance(raw_v, (int, float)):
                attributes["duration_days"] = float(raw_v)
            elif canonical_k == "duration_minutes" and isinstance(raw_v, (int, float)):
                attributes["duration_minutes"] = float(raw_v)
            else:
                parsed_dur = _parse_duration_fields(raw_v)
                attributes.update(parsed_dur)
            continue

        if canonical_k in ("weight", "weight_kg", "weight_g"):
            w_kg = _parse_weight_kg(raw_v)
            if w_kg is not None:
                attributes["weight_kg"] = w_kg
            continue

        if canonical_k == "difficulty":
            if isinstance(raw_v, str) and raw_v.strip():
                attributes["difficulty"] = normalize_whitespace(raw_v).lower()
            continue

        if canonical_k == "rating":
            try:
                r_val = round(float(raw_v), 2)
                if 0.0 <= r_val <= 5.0:
                    attributes["rating"] = r_val
            except (TypeError, ValueError):
                pass
            continue

        if canonical_k == "review_count":
            try:
                rv = int(raw_v)
                if rv >= 0:
                    attributes["review_count"] = rv
            except (TypeError, ValueError):
                pass
            continue

        if canonical_k == "availability":
            if isinstance(raw_v, bool):
                attributes["availability"] = raw_v
            elif isinstance(raw_v, str):
                low = raw_v.strip().lower()
                if low in ("true", "yes", "in stock", "instock", "available", "open"):
                    attributes["availability"] = True
                elif low in ("false", "no", "out of stock", "outofstock", "unavailable", "sold out"):
                    attributes["availability"] = False
            continue

        if canonical_k == "provider":
            p_name, p_id = _extract_name_from_nested(raw_v)
            if p_name:
                attributes["provider"] = p_name
                if raw_k != "provider" and not any(r.get("target_name") == p_name for r in relationships):
                    relationships.append(
                        EntityRelationship(
                            relation=raw_k,
                            target_id=p_id,
                            target_name=p_name,
                            target_type="person" if raw_k in ("trainer", "instructor", "coach", "author") else "organization",
                        ).model_dump()
                    )
            continue

        # Preserve remaining domain-specific attributes cleanly
        if isinstance(raw_v, bool):
            attributes[canonical_k] = raw_v
        elif isinstance(raw_v, (int, float)):
            attributes[canonical_k] = raw_v
        elif isinstance(raw_v, str):
            cleaned_str = normalize_whitespace(raw_v)
            if cleaned_str:
                # Try coercing pure numeric strings for known numeric fields (e.g., "stars": "4.5")
                if canonical_k in ("stars", "bedrooms", "guests", "stock_quantity", "total_lessons", "total_sections", "total_enrollments"):
                    try:
                        num = float(cleaned_str)
                        attributes[canonical_k] = int(num) if num.is_integer() else num
                        continue
                    except ValueError:
                        pass
                attributes[canonical_k] = cleaned_str
        elif isinstance(raw_v, list):
            clean_list = []
            for item in raw_v[:20]:
                if isinstance(item, (str, int, float, bool)):
                    val_str = normalize_whitespace(str(item)) if isinstance(item, str) else item
                    if val_str not in (None, ""):
                        clean_list.append(val_str)
                elif isinstance(item, dict):
                    nm, _ = _extract_name_from_nested(item)
                    if nm:
                        clean_list.append(nm)
            if clean_list:
                attributes[canonical_k] = clean_list
        elif isinstance(raw_v, dict):
            nm, tid = _extract_name_from_nested(raw_v)
            if nm:
                attributes[canonical_k] = nm
                relationships.append(
                    EntityRelationship(
                        relation=canonical_k,
                        target_id=tid,
                        target_name=nm,
                    ).model_dump()
                )

    # Register or evolve schema dynamically at entity-type level
    schema_def = registry.register_or_evolve(entity_type, attributes)
    canonical_type = schema_def.entity_type

    entity_id = generate_stable_entity_id(
        website_id=website_id,
        entity_type=canonical_type,
        source_record_id=source_record_id,
        url=entity_url,
        name=name,
    )

    extraction_source = str(sn.get("extraction_source") or "json_ingestion")
    extraction_sources = sn.get("extraction_sources")
    if not isinstance(extraction_sources, list) or not extraction_sources:
        extraction_sources = [extraction_source]

    provenance = ExtractionProvenance(
        extraction_source=extraction_source,
        extraction_sources=[str(s) for s in extraction_sources],
        source_record_id=source_record_id,
        crawl_timestamp=crawl_timestamp,
        schema_version=schema_def.version,
    )

    return {
        "id": entity_id,
        "website_id": website_id,
        "entity_type": canonical_type,
        "name": name,
        "description": description,
        "category": category,
        "tags": tags,
        "attributes": attributes,
        "relationships": relationships,
        "source_url": source_url,
        "image_urls": _extract_images(sn, base_url=base_url),
        "provenance": provenance.model_dump(),
        "schema_version": schema_def.version,
        "last_updated": datetime.now(timezone.utc),
    }


def normalize_payload_to_entities(
    payload: Any,
    *,
    website_id: str | None = None,
    source_url: str | None = None,
    registry: SchemaRegistry | None = None,
) -> tuple[list[dict[str, Any]], SchemaRegistry, list[str]]:
    """Normalize any Crawl4AI output or arbitrary website JSON into universal entity dicts."""
    reg = registry or SchemaRegistry()
    warnings: list[str] = []

    inferred_url = source_url
    crawl_ts: datetime | None = None
    if isinstance(payload, dict):
        if not inferred_url:
            inferred_url = payload.get("final_url") or payload.get("source_url")
        raw_ts = payload.get("crawl_timestamp")
        if isinstance(raw_ts, str):
            try:
                crawl_ts = datetime.fromisoformat(raw_ts)
            except ValueError:
                crawl_ts = None

        # Refuse to ingest failed Crawl4AI error outputs as business records
        crawl_status = payload.get("crawl_status")
        if crawl_status and crawl_status not in ("success", "partial_success"):
            warnings.append(
                f"Input payload has non-success crawl_status={crawl_status!r}; skipping ingestion."
            )
            return [], reg, warnings

    resolved_website_id = derive_website_id(website_id=website_id, source_url=inferred_url)
    raw_pairs = _flatten_raw_records(payload)
    if not raw_pairs:
        warnings.append("No individual entity records detected in input payload.")
        return [], reg, warnings

    normalized: list[dict[str, Any]] = []
    for raw_rec, container_key in raw_pairs:
        ent = normalize_single_record(
            raw_rec,
            website_id=resolved_website_id,
            base_url=inferred_url,
            container_key=container_key,
            registry=reg,
            crawl_timestamp=crawl_ts,
        )
        if ent is not None:
            normalized.append(ent)

    return normalized, reg, warnings
