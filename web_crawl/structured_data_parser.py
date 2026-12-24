"""Extraction of embedded structured data: JSON-LD, Microdata, OpenGraph, Meta, and hydration blobs."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from bs4 import BeautifulSoup

from .json_parser import _collect_entities_from_json
from .network_filter import scrub_sensitive_data
from .rsc_parser import parse_rsc_payload

_NEXT_FLIGHT_PUSH_RE = re.compile(
    r'self\.__next_f\.push\(\[\s*1\s*,\s*("(?:\\.|[^"\\])*")\s*\]\)',
    re.DOTALL,
)

_SCHEMA_TYPE_MAP = {
    "course": "course",
    "courseinstance": "course",
    "product": "product",
    "offer": "offering",
    "service": "service",
    "article": "article",
    "newsarticle": "article",
    "blogposting": "article",
    "person": "person",
    "organization": "organization",
    "localbusiness": "organization",
    "event": "event",
    "faqpage": "faq",
    "question": "faq",
    "review": "review",
}

_SKIP_JSONLD_TYPES = {
    "website",
    "webpage",
    "breadcrumblist",
    "listitem",
    "searchaction",
    "imageobject",
}


@dataclass(slots=True)
class StructuredDataResult:
    metadata: dict[str, Any] = field(default_factory=dict)
    json_ld_objects: list[dict[str, Any]] = field(default_factory=list)
    entities: list[dict[str, Any]] = field(default_factory=list)
    inline_rsc_entities: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _flatten_jsonld_items(obj: Any) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if isinstance(obj, list):
        for elem in obj:
            items.extend(_flatten_jsonld_items(elem))
    elif isinstance(obj, dict):
        if "@graph" in obj and isinstance(obj["@graph"], list):
            items.extend(_flatten_jsonld_items(obj["@graph"]))
        else:
            items.append(obj)
            # Also unpack ItemList.itemListElement
            if isinstance(obj.get("itemListElement"), list):
                for elem in obj["itemListElement"]:
                    if isinstance(elem, dict):
                        nested = elem.get("item") if isinstance(elem.get("item"), dict) else elem
                        items.append(nested)
    return items


def _extract_jsonld_price(offers: Any) -> tuple[Any | None, str | None]:
    if isinstance(offers, list) and offers:
        offers = offers[0]
    if isinstance(offers, dict):
        price = offers.get("price") or offers.get("lowPrice")
        currency = offers.get("priceCurrency")
        return price, str(currency) if currency else None
    return None, None


def _convert_jsonld_to_entity(item: dict[str, Any], source_url: str) -> dict[str, Any] | None:
    raw_type = item.get("@type")
    if isinstance(raw_type, list):
        raw_type = next((t for t in raw_type if isinstance(t, str)), None)
    if not isinstance(raw_type, str):
        return None

    type_lower = raw_type.strip().lower()
    if type_lower in _SKIP_JSONLD_TYPES:
        return None

    name = item.get("name") or item.get("headline")
    if not isinstance(name, str) or not name.strip():
        return None

    entity: dict[str, Any] = {
        "entity_type": _SCHEMA_TYPE_MAP.get(type_lower, type_lower),
        "name": name.strip(),
        "extraction_source": "json_ld",
        "source_url": source_url,
    }

    if isinstance(item.get("description"), str) and item["description"].strip():
        entity["description"] = item["description"].strip()

    if isinstance(item.get("url"), str) and item["url"].strip():
        entity["url"] = item["url"].strip()

    img = item.get("image")
    if isinstance(img, str) and img.strip():
        entity["image"] = img.strip()
    elif isinstance(img, list) and img and isinstance(img[0], str):
        entity["image"] = img[0].strip()
    elif isinstance(img, dict) and isinstance(img.get("url"), str):
        entity["image"] = img["url"].strip()

    price, currency = _extract_jsonld_price(item.get("offers"))
    if price is not None:
        entity["price"] = price
    if currency:
        entity["currency"] = currency

    for provider_key in ("provider", "author", "brand", "creator", "organizer"):
        prov = item.get(provider_key)
        if isinstance(prov, dict) and isinstance(prov.get("name"), str):
            entity["provider"] = prov["name"].strip()
            break
        if isinstance(prov, str) and prov.strip():
            entity["provider"] = prov.strip()
            break

    agg = item.get("aggregateRating")
    if isinstance(agg, dict):
        if agg.get("ratingValue") is not None:
            try:
                entity["rating"] = float(agg["ratingValue"])
            except (TypeError, ValueError):
                pass
        for count_key in ("reviewCount", "ratingCount"):
            if agg.get(count_key) is not None:
                try:
                    entity["review_count"] = int(agg[count_key])
                    break
                except (TypeError, ValueError):
                    pass

    if isinstance(item.get("category"), str) and item["category"].strip():
        entity["category"] = item["category"].strip()

    return entity


def _extract_microdata(soup: BeautifulSoup, source_url: str) -> list[dict[str, Any]]:
    entities: list[dict[str, Any]] = []
    for scope in soup.find_all(attrs={"itemscope": True, "itemtype": True}):
        itemtype = str(scope.get("itemtype") or "")
        type_name = itemtype.rstrip("/").split("/")[-1].lower()
        if type_name in _SKIP_JSONLD_TYPES:
            continue

        props: dict[str, Any] = {}
        for prop_el in scope.find_all(attrs={"itemprop": True}):
            prop_name = str(prop_el.get("itemprop") or "").strip()
            if not prop_name or prop_name in props:
                continue
            val = (
                prop_el.get("content")
                or prop_el.get("href")
                or prop_el.get("src")
                or prop_el.get_text(" ", strip=True)
            )
            if val:
                props[prop_name] = str(val).strip()

        name = props.get("name") or props.get("headline")
        if name:
            entity: dict[str, Any] = {
                "entity_type": _SCHEMA_TYPE_MAP.get(type_name, type_name or "item"),
                "name": name,
                "extraction_source": "microdata",
                "source_url": source_url,
            }
            if props.get("description"):
                entity["description"] = props["description"]
            if props.get("price"):
                entity["price"] = props["price"]
            if props.get("priceCurrency"):
                entity["currency"] = props["priceCurrency"]
            if props.get("image"):
                entity["image"] = props["image"]
            if props.get("url"):
                entity["url"] = props["url"]
            entities.append(entity)
    return entities


def parse_structured_data(html: str, *, source_url: str = "") -> StructuredDataResult:
    """Extract JSON-LD, Microdata, OpenGraph/meta tags, and Next.js hydration data."""
    result = StructuredDataResult()
    if not html or not html.strip():
        return result

    soup = BeautifulSoup(html, "lxml")

    # 1. Page metadata (title, canonical, lang, description, OpenGraph, Twitter)
    meta: dict[str, Any] = {}
    html_tag = soup.find("html")
    if html_tag and html_tag.get("lang"):
        meta["language"] = str(html_tag.get("lang")).strip()

    if soup.title and soup.title.string:
        meta["title"] = soup.title.string.strip()

    canonical = soup.find("link", rel=lambda v: v and "canonical" in (v if isinstance(v, list) else [v]))
    if canonical and canonical.get("href"):
        meta["canonical_url"] = str(canonical["href"]).strip()

    meta_keys = {
        "description": "description",
        "keywords": "keywords",
        "author": "author",
        "robots": "robots",
        "og:title": "og_title",
        "og:description": "og_description",
        "og:type": "og_type",
        "og:image": "og_image",
        "og:site_name": "site_name",
        "twitter:title": "twitter_title",
        "twitter:description": "twitter_description",
    }
    for tag in soup.find_all("meta"):
        key = (tag.get("name") or tag.get("property") or "").strip().lower()
        content = (tag.get("content") or "").strip()
        if key in meta_keys and content:
            meta.setdefault(meta_keys[key], content)

    result.metadata = meta

    # 2. JSON-LD blocks
    for script in soup.find_all("script", attrs={"type": re.compile(r"application/ld\+json", re.I)}):
        raw_text = (script.string or script.get_text() or "").strip()
        if not raw_text:
            continue
        try:
            loaded = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            result.warnings.append(f"Skipping malformed JSON-LD block: {exc.msg}")
            continue

        sanitized = scrub_sensitive_data(loaded)
        for item in _flatten_jsonld_items(sanitized):
            result.json_ld_objects.append(item)
            entity = _convert_jsonld_to_entity(item, source_url=source_url)
            if entity:
                result.entities.append(entity)

    # 3. Microdata
    result.entities.extend(_extract_microdata(soup, source_url=source_url))

    # 4. __NEXT_DATA__ (Pages Router hydration JSON)
    next_data_script = soup.find("script", id="__NEXT_DATA__")
    if next_data_script:
        raw_next = (next_data_script.string or next_data_script.get_text() or "").strip()
        if raw_next:
            try:
                next_json = scrub_sensitive_data(json.loads(raw_next))
                page_props = (next_json.get("props") or {}).get("pageProps") if isinstance(next_json, dict) else None
                if isinstance(page_props, (dict, list)):
                    found = _collect_entities_from_json(page_props, source_url=source_url, max_items=40)
                    for ent in found:
                        ent["extraction_source"] = "next_data"
                    result.entities.extend(found)
            except json.JSONDecodeError:
                result.warnings.append("Failed to parse __NEXT_DATA__ hydration JSON.")

    # 5. Next.js App Router inline Flight chunks: self.__next_f.push([1, "..."])
    flight_chunks: list[str] = []
    for script in soup.find_all("script"):
        if script.get("src"):
            continue
        script_text = script.string or script.get_text() or ""
        if "__next_f.push" not in script_text:
            continue
        for match in _NEXT_FLIGHT_PUSH_RE.finditer(script_text):
            try:
                decoded_chunk = json.loads(match.group(1))
                if isinstance(decoded_chunk, str):
                    flight_chunks.append(decoded_chunk)
            except json.JSONDecodeError:
                continue

    if flight_chunks:
        combined_flight = "".join(flight_chunks)
        rsc_data = parse_rsc_payload(combined_flight, source_url=source_url)
        if rsc_data.entities:
            result.inline_rsc_entities.extend(rsc_data.entities)

    return result
