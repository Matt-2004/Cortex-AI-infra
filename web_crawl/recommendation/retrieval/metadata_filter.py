"""Strict metadata filtering where missing/unknown values NEVER satisfy strict constraints."""

from __future__ import annotations

from typing import Any

from web_crawl.recommendation.schemas.entity import UniversalEntity
from web_crawl.recommendation.schemas.query import FilterOperator, MetadataFilter, StructuredQuery

# Conservative reference FX rates to USD for cross-currency budget comparison ONLY when both currencies are explicit
_FX_TO_USD: dict[str, float] = {
    "USD": 1.0,
    "EUR": 1.08,
    "GBP": 1.27,
    "THB": 0.029,
    "SGD": 0.74,
    "AUD": 0.65,
    "CAD": 0.72,
    "JPY": 0.0065,
    "INR": 0.012,
}


def _convert_currency(amount: float, from_cur: str, to_cur: str) -> float | None:
    f = from_cur.upper()
    t = to_cur.upper()
    if f == t:
        return amount
    if f not in _FX_TO_USD or t not in _FX_TO_USD:
        return None
    usd_val = amount * _FX_TO_USD[f]
    return usd_val / _FX_TO_USD[t]


def _get_entity_field_value(entity: UniversalEntity, field_name: str) -> Any:
    f = field_name.lower()
    if f == "website_id":
        return entity.website_id
    if f == "entity_type":
        return entity.entity_type
    if f == "category":
        return entity.category
    if f == "name":
        return entity.name
    if f == "tags":
        return entity.tags
    return entity.attributes.get(f)


def entity_matches_filter(entity: UniversalEntity, flt: MetadataFilter) -> bool:
    """Evaluate a single strict MetadataFilter against an entity.

    Missing (`None`) values NEVER count as a confirmed match for strict constraints.
    """
    actual = _get_entity_field_value(entity, flt.field)

    if flt.operator == FilterOperator.EXISTS:
        return actual is not None and actual != "" and actual != []

    if actual is None:
        return False

    # Special currency-aware handling for strict price filters
    if flt.field == "price":
        try:
            actual_num = float(actual)
            target_num = float(flt.value)
        except (TypeError, ValueError):
            return False

        entity_cur = entity.attributes.get("currency")
        if flt.currency:
            # Free items (price == 0) satisfy any upper-bound budget in any currency
            if actual_num == 0.0 and flt.operator in (FilterOperator.LTE, FilterOperator.LT, FilterOperator.EQ):
                pass
            elif entity_cur:
                converted = _convert_currency(actual_num, str(entity_cur), flt.currency)
                if converted is None:
                    return False
                actual_num = converted
            else:
                # Entity currency is unknown while user specified a strict currency budget -> do not guess
                return False

        return _compare_numeric(actual_num, target_num, flt.operator)

    # Numeric comparisons
    if flt.operator in (FilterOperator.LT, FilterOperator.LTE, FilterOperator.GT, FilterOperator.GTE):
        if isinstance(actual, bool) or isinstance(flt.value, bool):
            return False
        try:
            return _compare_numeric(float(actual), float(flt.value), flt.operator)
        except (TypeError, ValueError):
            return False

    # Boolean equality
    if isinstance(flt.value, bool):
        if not isinstance(actual, bool):
            return False
        return (actual == flt.value) if flt.operator == FilterOperator.EQ else (actual != flt.value)

    # Equality / inequality
    if flt.operator == FilterOperator.EQ:
        if isinstance(actual, (int, float)) and isinstance(flt.value, (int, float)):
            return float(actual) == float(flt.value)
        return str(actual).strip().lower() == str(flt.value).strip().lower()

    if flt.operator == FilterOperator.NEQ:
        if isinstance(actual, (int, float)) and isinstance(flt.value, (int, float)):
            return float(actual) != float(flt.value)
        return str(actual).strip().lower() != str(flt.value).strip().lower()

    # Membership
    if flt.operator == FilterOperator.IN:
        if not isinstance(flt.value, (list, tuple, set)):
            return False
        allowed = {str(v).strip().lower() for v in flt.value}
        if isinstance(actual, list):
            return any(str(a).strip().lower() in allowed for a in actual)
        return str(actual).strip().lower() in allowed

    # Substring / list containment
    if flt.operator == FilterOperator.CONTAINS:
        needle = str(flt.value).strip().lower()
        if isinstance(actual, list):
            return any(needle in str(item).lower() for item in actual)
        return needle in str(actual).lower()

    return False


def _compare_numeric(actual: float, target: float, op: FilterOperator) -> bool:
    if op == FilterOperator.EQ:
        return actual == target
    if op == FilterOperator.NEQ:
        return actual != target
    if op == FilterOperator.LT:
        return actual < target
    if op == FilterOperator.LTE:
        return actual <= target
    if op == FilterOperator.GT:
        return actual > target
    if op == FilterOperator.GTE:
        return actual >= target
    return False


def apply_hard_filters(
    entities: list[UniversalEntity],
    query: StructuredQuery,
) -> list[UniversalEntity]:
    """Return only entities that satisfy website_id, entity_type, and ALL strict hard_filters."""
    matched: list[UniversalEntity] = []
    for entity in entities:
        if query.website_id and entity.website_id != query.website_id:
            continue
        if query.entity_type and entity.entity_type != query.entity_type:
            continue
        if all(entity_matches_filter(entity, flt) for flt in query.hard_filters):
            matched.append(entity)
    return matched
