"""Recommendation-specific quality, diversity, catalog grounding, and constraint metrics."""

from __future__ import annotations

from typing import Any, Mapping, Sequence


def catalog_coverage(recommended_ids: set[str], total_catalog_size: int) -> float:
    if total_catalog_size <= 0:
        return 0.0
    return round(min(1.0, len(recommended_ids) / total_catalog_size), 4)


def recommendation_diversity(items: Sequence[Mapping[str, Any]]) -> float:
    """Intra-list diversity in [0, 1] based on unique categories and entity types."""
    if len(items) <= 1:
        return 1.0 if items else 0.0
    buckets = {
        (
            str(it.get("entity_type") or "").strip().lower(),
            str(it.get("category") or it.get("name") or "").strip().lower(),
        )
        for it in items
    }
    return round(len(buckets) / len(items), 4)


def invalid_recommendation_rate(
    recommended_ids: Sequence[str],
    valid_catalog_ids: set[str],
) -> float:
    """Fraction of recommended IDs that do NOT exist in the website's catalog (hallucinated items)."""
    if not recommended_ids:
        return 0.0
    invalid = sum(1 for eid in recommended_ids if eid not in valid_catalog_ids)
    return round(invalid / len(recommended_ids), 4)


def check_entity_constraints(
    item: Mapping[str, Any],
    constraints: Mapping[str, Any],
) -> tuple[bool, list[str]]:
    """Verify a single recommended item satisfies explicit user constraints."""
    violations: list[str] = []
    if not constraints:
        return True, violations

    attrs = item.get("relevant_attributes") or item.get("attributes") or {}
    price_obj = item.get("price")
    price_amount: float | None = None
    if isinstance(price_obj, Mapping) and price_obj.get("amount") is not None:
        price_amount = float(price_obj["amount"])
    elif isinstance(price_obj, (int, float)):
        price_amount = float(price_obj)
    elif attrs.get("price") is not None:
        price_amount = float(attrs["price"])

    if "max_price" in constraints and constraints["max_price"] is not None:
        if price_amount is None or price_amount > float(constraints["max_price"]):
            violations.append(f"price {price_amount} > max_price {constraints['max_price']}")

    if "min_price" in constraints and constraints["min_price"] is not None:
        if price_amount is None or price_amount < float(constraints["min_price"]):
            violations.append(f"price {price_amount} < min_price {constraints['min_price']}")

    if "entity_type" in constraints and constraints["entity_type"]:
        actual_type = str(item.get("entity_type") or "").strip().lower()
        if actual_type != str(constraints["entity_type"]).strip().lower():
            violations.append(f"entity_type '{actual_type}' != '{constraints['entity_type']}'")

    if "category" in constraints and constraints["category"]:
        actual_cat = str(item.get("category") or "").strip().lower()
        expected_cat = str(constraints["category"]).strip().lower()
        if expected_cat not in actual_cat:
            violations.append(f"category '{actual_cat}' does not match '{expected_cat}'")

    if "min_rating" in constraints and constraints["min_rating"] is not None:
        rating = attrs.get("rating")
        if rating is None or float(rating) < float(constraints["min_rating"]):
            violations.append(f"rating {rating} < min_rating {constraints['min_rating']}")

    if "location" in constraints and constraints["location"]:
        loc = str(attrs.get("location") or "").strip().lower()
        if str(constraints["location"]).strip().lower() not in loc:
            violations.append(f"location '{loc}' does not contain '{constraints['location']}'")

    if "available" in constraints and constraints["available"] is True:
        avail = attrs.get("availability", attrs.get("in_stock", True))
        if avail is False or str(avail).strip().lower() in ("false", "out_of_stock", "sold_out"):
            violations.append("item is unavailable")

    req_attrs = constraints.get("required_attributes") or {}
    for k, expected_val in req_attrs.items():
        actual_val = attrs.get(k)
        if actual_val is None or str(expected_val).strip().lower() not in str(actual_val).strip().lower():
            violations.append(f"attribute {k}={actual_val!r} != {expected_val!r}")

    return len(violations) == 0, violations


def constraint_satisfaction_rate(
    items: Sequence[Mapping[str, Any]],
    constraints: Mapping[str, Any],
) -> float:
    """Fraction of returned items satisfying every explicit hard constraint."""
    if not items:
        return 1.0
    satisfied = sum(1 for item in items if check_entity_constraints(item, constraints)[0])
    return round(satisfied / len(items), 4)
