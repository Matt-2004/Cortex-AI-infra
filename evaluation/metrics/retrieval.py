"""Information retrieval ranking metrics (binary and graded relevance)."""

from __future__ import annotations

import math
from typing import Mapping, Sequence


def precision_at_k(retrieved: Sequence[str], relevant: set[str] | Mapping[str, float], k: int) -> float:
    if k <= 0:
        return 0.0
    rel_set = {rid for rid, g in relevant.items() if g > 0} if isinstance(relevant, Mapping) else relevant
    top = list(retrieved)[:k]
    if not top:
        return 0.0
    hits = sum(1 for item in top if item in rel_set)
    return hits / k


def recall_at_k(retrieved: Sequence[str], relevant: set[str] | Mapping[str, float], k: int) -> float:
    rel_set = {rid for rid, g in relevant.items() if g > 0} if isinstance(relevant, Mapping) else relevant
    if not rel_set or k <= 0:
        return 0.0
    top = list(retrieved)[:k]
    hits = sum(1 for item in top if item in rel_set)
    return hits / len(rel_set)


def hit_rate_at_k(retrieved: Sequence[str], relevant: set[str] | Mapping[str, float], k: int) -> float:
    rel_set = {rid for rid, g in relevant.items() if g > 0} if isinstance(relevant, Mapping) else relevant
    if not rel_set or k <= 0:
        return 0.0
    return 1.0 if any(item in rel_set for item in list(retrieved)[:k]) else 0.0


def mrr(retrieved: Sequence[str], relevant: set[str] | Mapping[str, float]) -> float:
    rel_set = {rid for rid, g in relevant.items() if g > 0} if isinstance(relevant, Mapping) else relevant
    for idx, item in enumerate(retrieved, start=1):
        if item in rel_set:
            return 1.0 / idx
    return 0.0


def average_precision(
    retrieved: Sequence[str],
    relevant: set[str] | Mapping[str, float],
    *,
    k: int | None = None,
) -> float:
    """Average Precision (AP) for a single ranked list."""
    rel_set = {rid for rid, g in relevant.items() if g > 0} if isinstance(relevant, Mapping) else relevant
    if not rel_set:
        return 0.0
    items = list(retrieved)[:k] if k is not None else list(retrieved)
    hits = 0
    precision_sum = 0.0
    for idx, item in enumerate(items, start=1):
        if item in rel_set:
            hits += 1
            precision_sum += hits / idx
    return precision_sum / len(rel_set)


def mean_average_precision(
    retrieved_lists: Sequence[Sequence[str]],
    relevant_lists: Sequence[set[str] | Mapping[str, float]],
    *,
    k: int | None = None,
) -> float:
    """Mean Average Precision (MAP) averaged across queries."""
    if not retrieved_lists or len(retrieved_lists) != len(relevant_lists):
        return 0.0
    scores = [average_precision(r, rel, k=k) for r, rel in zip(retrieved_lists, relevant_lists)]
    return sum(scores) / len(scores)


def ndcg_at_k(
    retrieved: Sequence[str],
    relevance_grades: set[str] | Mapping[str, float],
    k: int,
) -> float:
    """Normalized Discounted Cumulative Gain @K supporting binary sets or graded dicts."""
    if k <= 0:
        return 0.0
    grades: dict[str, float] = (
        {str(k_): float(v_) for k_, v_ in relevance_grades.items()}
        if isinstance(relevance_grades, Mapping)
        else {str(item): 1.0 for item in relevance_grades}
    )
    if not grades:
        return 0.0

    dcg = 0.0
    for idx, item in enumerate(list(retrieved)[:k], start=1):
        rel = grades.get(item, 0.0)
        if rel > 0:
            dcg += (2.0**rel - 1.0) / math.log2(idx + 1.0)

    ideal_rels = sorted((v for v in grades.values() if v > 0), reverse=True)[:k]
    idcg = sum((2.0**rel - 1.0) / math.log2(idx + 1.0) for idx, rel in enumerate(ideal_rels, start=1))
    return (dcg / idcg) if idcg > 0.0 else 0.0
