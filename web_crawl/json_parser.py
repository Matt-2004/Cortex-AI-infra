"""JSON and XML API response parsing and business-entity discovery."""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any

from .network_filter import FilteredResponse, scrub_sensitive_data

_XSSI_PREFIX_RE = re.compile(r"^\s*(?:\)\]\}'[,]?\s*|while\s*\(\s*1\s*\)\s*;\s*|for\s*\(\s*;\s*;\s*\)\s*;\s*)")
_JSONP_RE = re.compile(r"^\s*[a-zA-Z_$][\w$.]*\s*\((.*)\)\s*;?\s*$", re.DOTALL)

TITLE_KEYS = ("title", "name", "headline", "course_title", "product_name", "label", "subject")
DESC_KEYS = ("description", "summary", "subtitle", "excerpt", "short_description", "bio", "overview", "tagline", "body")
PRICE_KEYS = ("price", "cost", "amount", "fee", "sale_price", "original_price", "regular_price", "discount_price", "pricing")
CURRENCY_KEYS = ("currency", "currency_code", "currencyCode")
CATEGORY_KEYS = ("category", "categories", "tags", "level", "difficulty", "type", "department", "topic", "specialty")
IMAGE_KEYS = ("image", "image_url", "thumbnail", "thumbnail_url", "cover", "cover_image", "avatar", "photo", "poster", "banner")
URL_KEYS = ("url", "href", "link", "slug", "permalink", "path")
RATING_KEYS = ("rating", "average_rating", "avg_rating", "stars", "score")
REVIEW_COUNT_KEYS = ("review_count", "reviews_count", "num_reviews", "ratings_count", "total_reviews")
AUTHOR_KEYS = ("instructor", "trainer", "coach", "author", "creator", "brand", "seller", "provider", "vendor")
ID_KEYS = ("id", "_id", "uuid", "sku", "slug")

BUSINESS_SIGNAL_KEYS = set(
    TITLE_KEYS
    + DESC_KEYS
    + PRICE_KEYS
    + CATEGORY_KEYS
    + IMAGE_KEYS
    + RATING_KEYS
    + AUTHOR_KEYS
)

NOISE_WRAPPER_KEYS = {"meta", "pagination", "paging", "links", "debug", "trace", "status", "success", "ok"}


@dataclass(slots=True)
class ParsedAPIResponse:
    url: str
    status: int
    method: str
    resource_type: str
    format: str
    item_count: int = 0
    is_business_data: bool = False
    summary: dict[str, Any] = field(default_factory=dict)
    entities: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _to_snake_key(key: str) -> str:
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", key)
    s2 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1)
    return re.sub(r"[^a-z0-9]+", "_", s2.lower()).strip("_")


def parse_json_safely(text: str) -> tuple[Any | None, str | None]:
    """Parse JSON with support for XSSI prefixes and JSONP wrappers."""
    if not text or not text.strip():
        return None, "Empty JSON body"

    cleaned = _XSSI_PREFIX_RE.sub("", text.strip(), count=1)
    try:
        return json.loads(cleaned), None
    except json.JSONDecodeError as first_err:
        jsonp_match = _JSONP_RE.match(cleaned)
        if jsonp_match:
            try:
                return json.loads(jsonp_match.group(1)), None
            except json.JSONDecodeError:
                pass
        return None, f"Malformed or truncated JSON: {first_err.msg} (pos {first_err.pos})"


def _normalize_dict_keys(obj: dict[str, Any]) -> dict[str, Any]:
    return {_to_snake_key(str(k)): v for k, v in obj.items()}


def _looks_like_entity(obj: dict[str, Any]) -> bool:
    """Heuristically decide if a JSON dict represents a meaningful business entity."""
    if not isinstance(obj, dict) or len(obj) < 2:
        return False
    norm = _normalize_dict_keys(obj)
    has_title = any(
        isinstance(norm.get(k), str) and len(norm[k].strip()) >= 2 for k in TITLE_KEYS
    )
    signal_hits = sum(1 for k in norm if k in BUSINESS_SIGNAL_KEYS and norm[k] not in (None, "", [], {}))
    if has_title and signal_hits >= 2:
        return True
    # Also accept records with explicit price + any identifier/description
    has_price = any(k in norm and norm[k] is not None for k in PRICE_KEYS)
    if has_price and signal_hits >= 2:
        return True
    return False


def _infer_entity_type(norm: dict[str, Any], source_url: str, container_key: str = "") -> str:
    hint = f"{container_key} {source_url} {norm.get('type', '')}".lower()
    if any(w in hint for w in ("course", "lesson", "curriculum", "class", "workshop", "bootcamp")):
        return "course"
    if any(w in hint for w in ("product", "sku", "shop", "store", "merch", "cart", "catalog")):
        return "product"
    if any(w in hint for w in ("article", "post", "blog", "news", "story")):
        return "article"
    if any(w in hint for w in ("coach", "trainer", "instructor", "author", "team", "member", "speaker")):
        return "person"
    if any(w in hint for w in ("service", "plan", "package", "tier", "subscription")):
        return "service"
    if any(w in hint for w in ("event", "webinar", "session")):
        return "event"
    if any(w in hint for w in ("review", "testimonial")):
        return "review"
    if any(k in norm for k in PRICE_KEYS):
        return "offering"
    return "item"


def _extract_nested_name(value: Any) -> str | None:
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, dict):
        norm = _normalize_dict_keys(value)
        for k in ("name", "full_name", "title", "display_name", "username", "label"):
            val = norm.get(k)
            if isinstance(val, str) and val.strip():
                return val.strip()
        first = norm.get("first_name")
        last = norm.get("last_name")
        if isinstance(first, str) and isinstance(last, str):
            return f"{first.strip()} {last.strip()}".strip()
    return None


def _extract_image_value(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(value, dict):
        norm = _normalize_dict_keys(value)
        for k in ("url", "src", "secure_url", "href", "path"):
            v = norm.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip()
    if isinstance(value, list) and value:
        return _extract_image_value(value[0])
    return None


def _extract_entity_from_dict(
    raw_obj: dict[str, Any],
    *,
    source_url: str,
    container_key: str = "",
) -> dict[str, Any]:
    norm = _normalize_dict_keys(raw_obj)
    entity: dict[str, Any] = {
        "entity_type": _infer_entity_type(norm, source_url, container_key),
        "extraction_source": "json_api",
        "source_url": source_url,
    }

    for k in ID_KEYS:
        if norm.get(k) not in (None, ""):
            entity["id"] = str(norm[k])
            break

    for k in TITLE_KEYS:
        val = norm.get(k)
        if isinstance(val, str) and val.strip():
            entity["name"] = val.strip()
            break

    for k in DESC_KEYS:
        val = norm.get(k)
        if isinstance(val, str) and val.strip():
            entity["description"] = val.strip()
            break

    for k in PRICE_KEYS:
        if k in norm and norm[k] is not None:
            entity["price"] = norm[k]
            break

    for k in CURRENCY_KEYS:
        val = norm.get(k)
        if isinstance(val, str) and val.strip():
            entity["currency"] = val.strip().upper()
            break

    for k in CATEGORY_KEYS:
        val = norm.get(k)
        if val not in (None, "", []):
            if isinstance(val, list):
                items = [_extract_nested_name(x) or (str(x) if isinstance(x, (str, int, float)) else None) for x in val]
                clean_items = [x for x in items if x]
                if clean_items:
                    entity["categories"] = clean_items
            else:
                name = _extract_nested_name(val)
                if name:
                    entity["category"] = name
            break

    if isinstance(norm.get("level"), str) and norm["level"].strip():
        entity["level"] = norm["level"].strip()
    if isinstance(norm.get("difficulty"), str) and norm["difficulty"].strip():
        entity["level"] = norm["difficulty"].strip()

    for k in IMAGE_KEYS:
        img = _extract_image_value(norm.get(k))
        if img:
            entity["image"] = img
            break

    for k in URL_KEYS:
        val = norm.get(k)
        if isinstance(val, str) and val.strip():
            if k == "slug":
                entity["slug"] = val.strip()
            else:
                entity["url"] = val.strip()
            break

    for k in RATING_KEYS:
        val = norm.get(k)
        if isinstance(val, (int, float)):
            entity["rating"] = float(val)
            break

    for k in REVIEW_COUNT_KEYS:
        val = norm.get(k)
        if isinstance(val, int):
            entity["review_count"] = val
            break

    for k in AUTHOR_KEYS:
        val = norm.get(k)
        if val not in (None, ""):
            author_name = _extract_nested_name(val)
            if author_name:
                entity["provider"] = author_name
                if isinstance(val, dict):
                    rel_id = _normalize_dict_keys(val).get("id") or _normalize_dict_keys(val).get("_id")
                    if rel_id is not None:
                        entity.setdefault("relationships", {})[k] = {
                            "id": str(rel_id),
                            "name": author_name,
                        }
            break

    # Preserve a few additional scalar business attributes (duration, lessons, enrolled, stock, sku)
    extra_keys = (
        "duration",
        "duration_minutes",
        "total_duration",
        "lessons_count",
        "total_lessons",
        "module_count",
        "total_sections",
        "student_count",
        "enrolled_count",
        "enrollment_count",
        "total_enrollments",
        "total_students",
        "availability",
        "in_stock",
        "stock_quantity",
        "read_time",
        "published_at",
        "created_at",
        "updated_at",
        "language",
    )
    attributes: dict[str, Any] = {}
    for k in extra_keys:
        if k in norm and isinstance(norm[k], (str, int, float, bool)) and norm[k] != "":
            attributes[k] = norm[k]
    if attributes:
        entity["attributes"] = attributes

    return entity


def _collect_entities_from_json(
    data: Any,
    *,
    source_url: str,
    max_items: int = 50,
    container_key: str = "",
    depth: int = 0,
) -> list[dict[str, Any]]:
    if depth > 6 or max_items <= 0:
        return []

    entities: list[dict[str, Any]] = []
    if isinstance(data, list):
        dict_items = [x for x in data if isinstance(x, dict)]
        entity_items = [x for x in dict_items if _looks_like_entity(x)]
        if entity_items:
            for item in entity_items[:max_items]:
                entities.append(
                    _extract_entity_from_dict(item, source_url=source_url, container_key=container_key)
                )
            return entities
        # Otherwise recurse into nested containers
        for item in dict_items[:10]:
            remaining = max_items - len(entities)
            if remaining <= 0:
                break
            entities.extend(
                _collect_entities_from_json(
                    item,
                    source_url=source_url,
                    max_items=remaining,
                    container_key=container_key,
                    depth=depth + 1,
                )
            )
        return entities

    if isinstance(data, dict):
        # First check nested lists/dicts for collections (e.g., {"data": {"courses": [...]}})
        for key, val in data.items():
            if str(key).lower() in NOISE_WRAPPER_KEYS:
                continue
            if isinstance(val, (list, dict)):
                remaining = max_items - len(entities)
                if remaining <= 0:
                    break
                found = _collect_entities_from_json(
                    val,
                    source_url=source_url,
                    max_items=remaining,
                    container_key=str(key),
                    depth=depth + 1,
                )
                entities.extend(found)

        # If no child collections produced entities, check if this dict itself is a single entity
        if not entities and _looks_like_entity(data):
            entities.append(
                _extract_entity_from_dict(data, source_url=source_url, container_key=container_key)
            )
    return entities


def _compact_json_preview(data: Any, max_list_items: int = 5, depth: int = 0) -> Any:
    """Create a compact, LLM-friendly preview of a parsed JSON payload."""
    if depth > 4:
        return "..."
    if isinstance(data, list):
        preview = [_compact_json_preview(x, max_list_items=max_list_items, depth=depth + 1) for x in data[:max_list_items]]
        if len(data) > max_list_items:
            preview.append(f"... ({len(data) - max_list_items} more items)")
        return preview
    if isinstance(data, dict):
        out: dict[str, Any] = {}
        for idx, (k, v) in enumerate(data.items()):
            if idx >= 20:
                out["_truncated_keys"] = len(data) - 20
                break
            out[str(k)] = _compact_json_preview(v, max_list_items=max_list_items, depth=depth + 1)
        return out
    if isinstance(data, str) and len(data) > 300:
        return data[:300] + "..."
    return data


def parse_xml_response(response: FilteredResponse, *, max_items: int = 50) -> ParsedAPIResponse:
    """Parse XML/RSS/Atom feeds or XML APIs safely."""
    parsed = ParsedAPIResponse(
        url=response.url,
        status=response.status,
        method=response.method,
        resource_type=response.resource_type,
        format="xml",
    )
    try:
        root = ET.fromstring(response.body_text)
    except ET.ParseError as exc:
        parsed.warnings.append(f"Malformed XML response from {response.url}: {exc}")
        return parsed

    entities: list[dict[str, Any]] = []
    # Extract RSS <item> or Atom <entry> elements
    for tag_name in ("item", "{http://www.w3.org/2005/Atom}entry", "entry"):
        for elem in root.iter(tag_name):
            if len(entities) >= max_items:
                break
            title_el = elem.find("title") or elem.find("{http://www.w3.org/2005/Atom}title")
            desc_el = (
                elem.find("description")
                or elem.find("summary")
                or elem.find("{http://www.w3.org/2005/Atom}summary")
            )
            link_el = elem.find("link") or elem.find("{http://www.w3.org/2005/Atom}link")
            link_val = None
            if link_el is not None:
                link_val = link_el.attrib.get("href") or (link_el.text or "").strip() or None
            title_val = (title_el.text or "").strip() if title_el is not None else None
            if title_val:
                item_dict: dict[str, Any] = {
                    "entity_type": "article",
                    "name": title_val,
                    "extraction_source": "xml_api",
                    "source_url": response.url,
                }
                if desc_el is not None and (desc_el.text or "").strip():
                    item_dict["description"] = desc_el.text.strip()
                if link_val:
                    item_dict["url"] = link_val
                entities.append(item_dict)

    parsed.entities = entities
    parsed.item_count = len(entities)
    parsed.is_business_data = bool(entities)
    parsed.summary = {
        "url": response.url,
        "status": response.status,
        "method": response.method,
        "format": "xml",
        "root_tag": root.tag,
        "extracted_count": len(entities),
    }
    return parsed


def parse_api_response(
    response: FilteredResponse,
    *,
    max_items: int = 50,
    max_text_preview_chars: int = 1_000,
) -> ParsedAPIResponse:
    """Parse a filtered JSON, XML, or plain-text API response into structured data."""
    if response.detected_format == "xml":
        return parse_xml_response(response, max_items=max_items)

    parsed = ParsedAPIResponse(
        url=response.url,
        status=response.status,
        method=response.method,
        resource_type=response.resource_type,
        format=response.detected_format,
    )

    if response.truncated:
        parsed.warnings.append(f"Response body from {response.url} was truncated before parsing.")

    if response.detected_format == "json":
        payload, err = parse_json_safely(response.body_text)
        if err is not None:
            parsed.warnings.append(f"{response.url}: {err}")
            return parsed

        sanitized = scrub_sensitive_data(payload)
        entities = _collect_entities_from_json(
            sanitized,
            source_url=response.url,
            max_items=max_items,
        )
        parsed.entities = entities
        parsed.item_count = len(entities)

        top_keys = list(sanitized.keys())[:15] if isinstance(sanitized, dict) else []
        is_meaningful = bool(entities) or (
            isinstance(sanitized, list) and len(sanitized) > 0
        ) or (
            isinstance(sanitized, dict)
            and any(k.lower() not in NOISE_WRAPPER_KEYS for k in top_keys)
            and len(json.dumps(sanitized)) > 80
        )
        parsed.is_business_data = is_meaningful
        parsed.summary = {
            "url": response.url,
            "status": response.status,
            "method": response.method,
            "resource_type": response.resource_type,
            "format": "json",
            "top_level_type": type(sanitized).__name__,
            "top_level_keys": top_keys,
            "extracted_entity_count": len(entities),
            "sample": _compact_json_preview(sanitized, max_list_items=3),
        }
        return parsed

    if response.detected_format == "text":
        clean_text = scrub_sensitive_data(response.body_text.strip())
        if len(clean_text) >= 40:
            parsed.is_business_data = True
            parsed.summary = {
                "url": response.url,
                "status": response.status,
                "method": response.method,
                "resource_type": response.resource_type,
                "format": "text",
                "preview": clean_text[:max_text_preview_chars],
            }
        return parsed

    return parsed
