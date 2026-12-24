"""Dynamic entity discovery, table/detail merging, schema registration, and normalization.

Reuses `web_crawl.recommendation`'s SchemaRegistry, normalizer, validator, and deduplicator
without duplicating entity normalization logic.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from typing import Any

from web_crawl.normalizer import normalize_price
from web_crawl.recommendation.ingestion.deduplicator import deduplicate_entities
from web_crawl.recommendation.ingestion.normalizer import normalize_payload_to_entities
from web_crawl.recommendation.ingestion.semantic_builder import build_semantic_text, compute_content_hash
from web_crawl.recommendation.ingestion.validator import validate_raw_entities
from web_crawl.recommendation.schemas.entity import UniversalEntity
from web_crawl.recommendation.schemas.registry import SchemaRegistry

from .schemas import CrawlPageIR, PageType, ProcessingTarget

logger = logging.getLogger("cortex.ingestion.entity_pipeline")

_NAME_COL_RE = re.compile(r"^(?:name|plan|tier|package|product|course|room|service|item|model|space|membership)$", re.IGNORECASE)
_PRICE_COL_RE = re.compile(r"(?:price|cost|rate|fee|monthly|annual|amount)", re.IGNORECASE)
_DESC_COL_RE = re.compile(r"(?:description|details|features|includes|summary|overview)", re.IGNORECASE)


@dataclass(slots=True)
class EntityBatchResult:
    entities: list[UniversalEntity] = field(default_factory=list)
    entities_discovered: int = 0
    duplicates_removed: int = 0
    invalid_skipped: int = 0
    detected_entity_types: list[str] = field(default_factory=list)
    registered_schemas: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _extract_entities_from_tables(page: CrawlPageIR) -> list[dict[str, Any]]:
    """Discover plan/pricing/catalog rows from HTML tables on listing/pricing pages."""
    if not page.content.tables:
        return []
    is_pricing_or_listing = bool(
        set(page.page_types) & {PageType.PRICING.value, PageType.ENTITY_LISTING.value}
    )
    if not is_pricing_or_listing:
        return []

    default_type = "membership" if PageType.PRICING.value in page.page_types else "offering"
    discovered: list[dict[str, Any]] = []

    for table in page.content.tables:
        headers = [str(h or "").strip() for h in (table.get("headers") or [])]
        rows = table.get("rows") or []
        if len(headers) < 2 or not rows:
            continue

        name_idx = next((i for i, h in enumerate(headers) if _NAME_COL_RE.match(h)), 0)
        price_idx = next((i for i, h in enumerate(headers) if _PRICE_COL_RE.search(h)), None)
        desc_idx = next((i for i, h in enumerate(headers) if _DESC_COL_RE.search(h)), None)
        if price_idx is None and desc_idx is None:
            continue

        for raw_row in rows:
            if isinstance(raw_row, dict):
                row = [str(raw_row.get(h, "") or "").strip() for h in headers]
            elif isinstance(raw_row, list):
                row = [str(c or "").strip() for c in raw_row]
            else:
                continue
            if len(row) <= name_idx:
                continue
            name = row[name_idx]
            if not name or len(name) < 2 or len(name) > 120:
                continue
            row_sig = hashlib.sha256(f"{page.canonical_url}:{name.lower()}".encode("utf-8")).hexdigest()[:16]
            item: dict[str, Any] = {
                "id": f"tbl-{row_sig}",
                "entity_type": default_type,
                "name": name,
                "source_url": page.canonical_url,
                "extraction_source": "html_table",
            }
            if price_idx is not None and price_idx < len(row):
                parsed_price = normalize_price(row[price_idx])
                if parsed_price is not None:
                    item["price"] = parsed_price
            if desc_idx is not None and desc_idx < len(row):
                desc = row[desc_idx]
                if desc:
                    item["description"] = desc
            # Keep remaining table columns as dynamic attributes (never fabricated)
            for idx, col_header in enumerate(headers):
                if idx in (name_idx, price_idx, desc_idx) or idx >= len(row):
                    continue
                val = row[idx]
                if col_header and val:
                    key = re.sub(r"[^a-z0-9]+", "_", col_header.lower()).strip("_")
                    if key:
                        item[key] = val
            discovered.append(item)

    return discovered


def discover_and_normalize_entities(
    pages: list[CrawlPageIR],
    *,
    website_id: str,
    registry: SchemaRegistry | None = None,
) -> EntityBatchResult:
    """Discover, validate, merge (listing + detail), and deduplicate entities across all crawled pages."""
    active_registry = registry or SchemaRegistry()
    all_raw_payloads: list[dict[str, Any]] = []
    warnings: list[str] = []

    for page in pages:
        if ProcessingTarget.RECOMMENDATION.value not in page.processing_targets:
            continue

        # Exclude pure FAQ / non-recommendable items unless they represent actual offerings
        for ent in page.content.structured_data or []:
            etype = str(ent.get("entity_type") or "").lower()
            if etype in ("faq", "organization"):
                continue
            enriched = dict(ent)
            enriched.setdefault("source_url", page.canonical_url)
            # If detail page carries richer body prose and entity lacks description, use first paragraph
            if (
                PageType.ENTITY_DETAIL.value in page.page_types
                and not enriched.get("description")
                and page.content.cleaned_text
            ):
                first_para = page.content.cleaned_text.split("\n\n")[0].strip()
                if 20 <= len(first_para) <= 500:
                    enriched["description"] = first_para
            all_raw_payloads.append(enriched)

        # Also extract entities from structured pricing/catalog tables if present
        table_entities = _extract_entities_from_tables(page)
        all_raw_payloads.extend(table_entities)

    if not all_raw_payloads:
        return EntityBatchResult(
            registered_schemas=sorted(active_registry._schemas.keys()),
            warnings=warnings,
        )

    normalized_raw, active_registry, norm_warnings = normalize_payload_to_entities(
        {"extracted_entities": all_raw_payloads},
        website_id=website_id,
        registry=active_registry,
    )
    warnings.extend(norm_warnings)

    valid_entities, invalid_skipped, val_warnings = validate_raw_entities(normalized_raw)
    warnings.extend(val_warnings)

    deduped_entities, duplicates_removed = deduplicate_entities(valid_entities)

    # Rebuild semantic text and content_hash cleanly after cross-page merging
    final_entities: list[UniversalEntity] = []
    for ent in deduped_entities:
        ent_copy = ent.model_copy(deep=True)
        ent_copy.semantic_text = build_semantic_text(ent_copy)
        ent_copy.content_hash = compute_content_hash(ent_copy)
        final_entities.append(ent_copy)

    detected_types = sorted({e.entity_type for e in final_entities})
    return EntityBatchResult(
        entities=final_entities,
        entities_discovered=len(all_raw_payloads),
        duplicates_removed=duplicates_removed,
        invalid_skipped=invalid_skipped,
        detected_entity_types=detected_types,
        registered_schemas=sorted(active_registry._schemas.keys()),
        warnings=list(dict.fromkeys(warnings)),
    )
