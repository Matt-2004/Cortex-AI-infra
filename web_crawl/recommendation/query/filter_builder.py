"""Schema-validated filter normalization and safe parameterized SQL predicate generation."""

from __future__ import annotations

import re
from typing import Any

from web_crawl.recommendation.ingestion.normalizer import ATTRIBUTE_SYNONYMS
from web_crawl.recommendation.schemas.query import FilterOperator, MetadataFilter, StructuredQuery
from web_crawl.recommendation.schemas.registry import SchemaRegistry

_SAFE_ATTR_KEY_RE = re.compile(r"^[a-z][a-z0-9_]{0,62}$")

_NUMERIC_SQL_OPS = {
    FilterOperator.EQ: "=",
    FilterOperator.NEQ: "!=",
    FilterOperator.LT: "<",
    FilterOperator.LTE: "<=",
    FilterOperator.GT: ">",
    FilterOperator.GTE: ">=",
}


def validate_filters(
    query: StructuredQuery,
    registry: SchemaRegistry,
) -> tuple[StructuredQuery, list[str]]:
    """Validate and canonicalize query entity_type and filters against the SchemaRegistry."""
    warnings: list[str] = list(query.warnings)
    resolved_type = registry.resolve_entity_type(query.entity_type) if query.entity_type else None
    if resolved_type == "item" and not query.entity_type:
        resolved_type = None

    valid_filters: list[MetadataFilter] = []
    for flt in query.hard_filters:
        canonical_field = ATTRIBUTE_SYNONYMS.get(flt.field, flt.field)
        if not _SAFE_ATTR_KEY_RE.match(canonical_field):
            warnings.append(f"Dropped unsafe filter field name: {flt.field!r}")
            continue

        # Validate against known schema attributes (allow dynamic attributes across registered schemas)
        if not registry.is_known_attribute(canonical_field, entity_type=resolved_type) and not registry.is_known_attribute(canonical_field):
            warnings.append(
                f"Filter field {canonical_field!r} is not present in currently indexed schemas; "
                "strict matching may yield zero results."
            )

        valid_filters.append(
            flt.model_copy(update={"field": canonical_field})
        )

    validated = query.model_copy(
        update={
            "entity_type": resolved_type,
            "hard_filters": valid_filters,
            "warnings": warnings,
        }
    )
    return validated, warnings


def build_postgres_filter_clauses(
    query: StructuredQuery,
) -> tuple[list[str], list[Any]]:
    """Generate strictly parameterized PostgreSQL WHERE clauses (never raw LLM SQL)."""
    clauses: list[str] = []
    params: list[Any] = []

    if query.website_id:
        clauses.append("website_id = %s")
        params.append(query.website_id)

    if query.entity_type:
        clauses.append("entity_type = %s")
        params.append(query.entity_type)

    for flt in query.hard_filters:
        key = flt.field
        if not _SAFE_ATTR_KEY_RE.match(key):
            continue

        if key == "category":
            if flt.operator == FilterOperator.EQ:
                clauses.append("LOWER(category) = LOWER(%s)")
                params.append(str(flt.value))
            elif flt.operator == FilterOperator.CONTAINS:
                clauses.append("LOWER(category) LIKE LOWER(%s)")
                params.append(f"%{flt.value}%")
            continue

        # Dynamic JSONB attribute filtering (always parameterized; NULL/missing never matches!)
        if isinstance(flt.value, (int, float)) and not isinstance(flt.value, bool) and flt.operator in _NUMERIC_SQL_OPS:
            sql_op = _NUMERIC_SQL_OPS[flt.operator]
            clauses.append(
                f"(attributes ? %s AND (attributes->>%s) ~ '^-?[0-9]+(\\.[0-9]+)?$' "
                f"AND (attributes->>%s)::double precision {sql_op} %s)"
            )
            params.extend([key, key, key, float(flt.value)])
            if key == "price" and flt.currency:
                clauses.append(
                    "((attributes->>'is_free')::boolean = TRUE OR UPPER(COALESCE(attributes->>'currency', '')) = UPPER(%s))"
                )
                params.append(flt.currency)
        elif isinstance(flt.value, bool) and flt.operator in (FilterOperator.EQ, FilterOperator.NEQ):
            sql_op = "=" if flt.operator == FilterOperator.EQ else "!="
            clauses.append(f"(attributes ? %s AND (attributes->>%s)::boolean {sql_op} %s)")
            params.extend([key, key, flt.value])
        elif flt.operator == FilterOperator.CONTAINS:
            clauses.append("(attributes ? %s AND LOWER(attributes->>%s) LIKE LOWER(%s))")
            params.extend([key, key, f"%{flt.value}%"])
        elif flt.operator == FilterOperator.EQ:
            clauses.append("(attributes ? %s AND LOWER(attributes->>%s) = LOWER(%s))")
            params.extend([key, key, str(flt.value)])
        elif flt.operator == FilterOperator.IN and isinstance(flt.value, list):
            clauses.append("(attributes ? %s AND LOWER(attributes->>%s) = ANY(%s))")
            params.extend([key, key, [str(v).lower() for v in flt.value]])
        elif flt.operator == FilterOperator.EXISTS:
            clauses.append("(attributes ? %s AND attributes->>%s IS NOT NULL)")
            params.extend([key, key])

    return clauses, params


def suggest_relaxations(query: StructuredQuery) -> list[str]:
    """Generate user-facing suggestions when strict constraints return 0 candidates."""
    suggestions: list[str] = []
    for flt in query.hard_filters:
        if flt.field == "price" and flt.operator in (FilterOperator.LTE, FilterOperator.LT):
            cur = f" {flt.currency}" if flt.currency else ""
            if isinstance(flt.value, (int, float)) and flt.value > 0:
                suggestions.append(f"Increase maximum price above {flt.value:g}{cur} (e.g., to {flt.value * 1.25:g}{cur}).")
            else:
                suggestions.append("Include paid items in addition to free items.")
        elif flt.field == "rating" and flt.operator in (FilterOperator.GTE, FilterOperator.GT):
            suggestions.append(f"Lower minimum rating requirement below {flt.value}.")
        elif flt.field == "location":
            suggestions.append(f"Broaden location filter beyond {flt.value!r}.")
        else:
            suggestions.append(f"Relax strict filter `{flt.field} {flt.operator.value} {flt.value}`.")
    if query.entity_type:
        suggestions.append(f"Search across all entity types instead of restricting to `{query.entity_type}`.")
    return suggestions
