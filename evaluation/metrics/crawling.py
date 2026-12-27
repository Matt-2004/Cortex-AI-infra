"""Web crawling, URL discovery, and structured entity extraction metrics."""

from __future__ import annotations

from typing import Any, Mapping, Sequence


def entity_extraction_prf(
    extracted_names: Sequence[str],
    expected_names: Sequence[str],
) -> dict[str, float]:
    """Compute entity extraction Precision, Recall, and F1 using case-insensitive substring matching."""
    ext_clean = [n.strip().lower() for n in extracted_names if n and n.strip()]
    exp_clean = [n.strip().lower() for n in expected_names if n and n.strip()]
    if not exp_clean:
        return {
            "precision": 1.0 if not ext_clean else 0.0,
            "recall": 1.0,
            "f1": 1.0 if not ext_clean else 0.0,
        }
    if not ext_clean:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    matched_expected: set[int] = set()
    matched_extracted = 0
    for ext in ext_clean:
        hit = False
        for idx, exp in enumerate(exp_clean):
            if exp in ext or ext in exp:
                matched_expected.add(idx)
                hit = True
        if hit:
            matched_extracted += 1

    precision = matched_extracted / len(ext_clean)
    recall = len(matched_expected) / len(exp_clean)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def compute_crawl_metrics(
    *,
    pages_crawled: int,
    pages_failed: int,
    crawled_urls: set[str],
    expected_relevant_urls: set[str],
    expected_important_urls: set[str],
    trap_or_invalid_urls: set[str],
    extracted_entities: Sequence[Mapping[str, Any]],
    expected_entity_names: Sequence[str],
    content_hashes: Sequence[str],
    required_entity_fields: Sequence[str] = ("name", "entity_type", "source_url"),
) -> dict[str, float]:
    """Aggregate deterministic crawling & extraction metrics for a website run."""
    total_attempted = pages_crawled + pages_failed
    crawl_success_rate = (pages_crawled / total_attempted) if total_attempted > 0 else 0.0

    rel_coverage = (
        len(crawled_urls & expected_relevant_urls) / len(expected_relevant_urls)
        if expected_relevant_urls
        else 1.0
    )
    important_discovery = (
        len(crawled_urls & expected_important_urls) / len(expected_important_urls)
        if expected_important_urls
        else 1.0
    )
    invalid_url_rate = (
        len(crawled_urls & trap_or_invalid_urls) / len(crawled_urls)
        if crawled_urls
        else 0.0
    )

    # Duplicate content rate from SHA-256 content hashes
    if content_hashes:
        unique_hashes = len(set(content_hashes))
        duplicate_content_rate = max(0.0, (len(content_hashes) - unique_hashes) / len(content_hashes))
    else:
        duplicate_content_rate = 0.0

    # Entity P/R/F1 & field completeness
    ext_names = [str(e.get("name") or "") for e in extracted_entities]
    prf = entity_extraction_prf(ext_names, expected_entity_names)

    if extracted_entities and required_entity_fields:
        total_slots = len(extracted_entities) * len(required_entity_fields)
        filled_slots = sum(
            1
            for ent in extracted_entities
            for f in required_entity_fields
            if ent.get(f) not in (None, "", [], {})
        )
        field_completeness = filled_slots / total_slots
    else:
        field_completeness = 1.0 if not expected_entity_names else 0.0

    # Structured data validity: fraction of entities having valid name + entity_type + non-negative price (if present)
    if extracted_entities:
        valid_entities = 0
        for ent in extracted_entities:
            price = (ent.get("attributes") or {}).get("price")
            price_ok = price is None or (isinstance(price, (int, float)) and price >= 0)
            if ent.get("name") and ent.get("entity_type") and price_ok:
                valid_entities += 1
        structured_validity = valid_entities / len(extracted_entities)
    else:
        structured_validity = 1.0 if not expected_entity_names else 0.0

    return {
        "crawl_success_rate": round(crawl_success_rate, 4),
        "relevant_url_coverage": round(rel_coverage, 4),
        "important_page_discovery_rate": round(important_discovery, 4),
        "entity_precision": prf["precision"],
        "entity_recall": prf["recall"],
        "entity_f1": prf["f1"],
        "entity_field_completeness": round(field_completeness, 4),
        "duplicate_content_rate": round(duplicate_content_rate, 4),
        "invalid_url_rate": round(invalid_url_rate, 4),
        "structured_data_validity": round(structured_validity, 4),
    }
