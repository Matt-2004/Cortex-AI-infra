"""Standard IR and recommendation quality, constraint, coverage, and latency metrics."""

from __future__ import annotations

import math
from typing import Sequence

from web_crawl.recommendation.retrieval.metadata_filter import entity_matches_filter
from web_crawl.recommendation.schemas.entity import UniversalEntity
from web_crawl.recommendation.schemas.query import MetadataFilter


def precision_at_k(recommended: Sequence[str], relevant: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    top = list(recommended[:k])
    if not top:
        return 0.0
    hits = sum(1 for eid in top if eid in relevant)
    return hits / k


def recall_at_k(recommended: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant or k <= 0:
        return 0.0
    top = list(recommended[:k])
    hits = sum(1 for eid in top if eid in relevant)
    return hits / len(relevant)


def ndcg_at_k(
    recommended: Sequence[str],
    relevance_grades: dict[str, float] | set[str],
    k: int,
) -> float:
    if k <= 0:
        return 0.0
    grades = (
        {eid: 1.0 for eid in relevance_grades}
        if isinstance(relevance_grades, set)
        else relevance_grades
    )
    if not grades:
        return 0.0

    dcg = 0.0
    for idx, eid in enumerate(recommended[:k], start=1):
        rel = float(grades.get(eid, 0.0))
        if rel > 0:
            dcg += (2.0**rel - 1.0) / math.log2(idx + 1)

    ideal_rels = sorted((float(v) for v in grades.values() if v > 0), reverse=True)[:k]
    idcg = sum((2.0**rel - 1.0) / math.log2(idx + 1) for idx, rel in enumerate(ideal_rels, start=1))
    return (dcg / idcg) if idcg > 0 else 0.0


def mrr(recommended: Sequence[str], relevant: set[str]) -> float:
    for idx, eid in enumerate(recommended, start=1):
        if eid in relevant:
            return 1.0 / idx
    return 0.0


def hit_rate_at_k(recommended: Sequence[str], relevant: set[str], k: int) -> float:
    if k <= 0 or not relevant:
        return 0.0
    return 1.0 if any(eid in relevant for eid in recommended[:k]) else 0.0


def constraint_violation_rate(
    recommended_entities: Sequence[UniversalEntity],
    hard_filters: Sequence[MetadataFilter],
) -> float:
    """Fraction of returned entities violating at least one strict MetadataFilter."""
    if not recommended_entities or not hard_filters:
        return 0.0
    violations = sum(
        1
        for ent in recommended_entities
        if not all(entity_matches_filter(ent, flt) for flt in hard_filters)
    )
    return violations / len(recommended_entities)


def catalog_coverage(
    all_recommended_lists: Sequence[Sequence[str]],
    catalog_ids: set[str],
) -> float:
    if not catalog_ids:
        return 0.0
    seen: set[str] = set()
    for rec_list in all_recommended_lists:
        seen.update(eid for eid in rec_list if eid in catalog_ids)
    return len(seen) / len(catalog_ids)


def summarize_latencies(latencies_ms: Sequence[float]) -> dict[str, float]:
    if not latencies_ms:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0}
    ordered = sorted(float(x) for x in latencies_ms)
    n = len(ordered)
    p50 = ordered[int(0.50 * (n - 1))]
    p95 = ordered[int(0.95 * (n - 1))]
    return {
        "mean_ms": round(sum(ordered) / n, 2),
        "p50_ms": round(p50, 2),
        "p95_ms": round(p95, 2),
    }
