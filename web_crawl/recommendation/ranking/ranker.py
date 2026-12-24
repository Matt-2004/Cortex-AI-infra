"""Calibrated multi-signal final ranker that never penalizes missing optional attributes."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from web_crawl.recommendation.config import RankingWeights
from web_crawl.recommendation.ranking.cross_encoder import RerankedCandidate
from web_crawl.recommendation.schemas.entity import UniversalEntity
from web_crawl.recommendation.schemas.query import SortPreference, StructuredQuery


@dataclass(slots=True)
class RankedEntity:
    entity: UniversalEntity
    final_score: float
    signal_scores: dict[str, float] = field(default_factory=dict)


def _min_max_normalize(values: list[float]) -> list[float]:
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    if hi - lo < 1e-9:
        return [1.0 if hi > 0 else 0.5 for _ in values]
    return [(v - lo) / (hi - lo) for v in values]


def _preference_match_score(entity: UniversalEntity, soft_prefs: dict[str, Any]) -> float | None:
    """Compute [0, 1] match against soft preferences only when preferences exist."""
    if not soft_prefs:
        return None
    hits = 0.0
    evaluated = 0
    for key, desired in soft_prefs.items():
        if desired is None:
            continue
        evaluated += 1
        actual = entity.attributes.get(key)
        if actual is None:
            if key == "category":
                actual = entity.category
            elif key == "tags":
                actual = entity.tags
        if actual is None:
            continue
        des_low = str(desired).strip().lower()
        if isinstance(actual, list):
            if any(des_low in str(x).lower() for x in actual):
                hits += 1.0
        else:
            act_low = str(actual).strip().lower()
            if act_low == des_low or des_low in act_low or act_low == "all levels":
                hits += 1.0 if act_low == des_low else 0.7
    if evaluated == 0:
        return None
    return hits / evaluated


def _rating_score(entity: UniversalEntity) -> float | None:
    raw_rating = entity.attributes.get("rating")
    if not isinstance(raw_rating, (int, float)):
        return None
    r = max(0.0, min(5.0, float(raw_rating)))
    reviews = entity.attributes.get("review_count")
    if isinstance(reviews, (int, float)) and reviews > 0:
        # Bayesian smoothing toward 4.0 prior with m=5 reviews
        bayesian = (reviews * r + 5.0 * 4.0) / (reviews + 5.0)
        return bayesian / 5.0
    return r / 5.0


def _raw_popularity(entity: UniversalEntity) -> float | None:
    for key in ("total_enrollments", "review_count", "popularity_score", "bookings_count"):
        val = entity.attributes.get(key)
        if isinstance(val, (int, float)) and val >= 0:
            return math.log1p(float(val))
    return None


def _freshness_score(entity: UniversalEntity) -> float | None:
    raw_ts = entity.attributes.get("published_at") or entity.attributes.get("updated_at")
    dt: datetime | None = None
    if isinstance(raw_ts, str):
        try:
            dt = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
        except ValueError:
            dt = None
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    age_days = max(0.0, (datetime.now(timezone.utc) - dt).total_seconds() / 86400.0)
    # Smooth half-life of ~365 days
    return math.exp(-age_days / 365.0)


def _availability_score(entity: UniversalEntity) -> float | None:
    avail = entity.attributes.get("availability")
    if isinstance(avail, bool):
        return 1.0 if avail else 0.0
    return None


class FinalRanker:
    """Combines calibrated signals with configurable weights without penalizing missing fields."""

    def __init__(self, weights: RankingWeights | None = None) -> None:
        self.weights = weights or RankingWeights()

    def rank(
        self,
        candidates: list[RerankedCandidate],
        query: StructuredQuery,
    ) -> list[RankedEntity]:
        if not candidates:
            return []

        rrf_norm = _min_max_normalize([c.fused.rrf_score for c in candidates])

        raw_pops = [_raw_popularity(c.entity) for c in candidates]
        present_pops = [p for p in raw_pops if p is not None]
        pop_min = min(present_pops) if present_pops else 0.0
        pop_max = max(present_pops) if present_pops else 0.0

        ranked: list[RankedEntity] = []
        w = self.weights

        for idx, cand in enumerate(candidates):
            ent = cand.entity
            signals: dict[str, float] = {}
            weighted_sum = 0.0
            weight_total = 0.0

            def _add(name: str, score: float | None, weight: float) -> None:
                nonlocal weighted_sum, weight_total
                if score is None or weight <= 0:
                    return
                clamped = max(0.0, min(1.0, float(score)))
                signals[name] = round(clamped, 4)
                weighted_sum += clamped * weight
                weight_total += weight

            _add("cross_encoder", cand.calibrated_score, w.cross_encoder)
            _add("retrieval_fusion", rrf_norm[idx], w.retrieval_fusion)
            _add("preference_match", _preference_match_score(ent, query.soft_preferences), w.preference_match)
            _add("rating", _rating_score(ent), w.rating)

            pop = raw_pops[idx]
            if pop is not None:
                pop_norm = 1.0 if (pop_max - pop_min) < 1e-9 else (pop - pop_min) / (pop_max - pop_min)
                _add("popularity", pop_norm, w.popularity)

            _add("freshness", _freshness_score(ent), w.freshness)
            _add("availability", _availability_score(ent), w.availability)

            final_score = (weighted_sum / weight_total) if weight_total > 0 else rrf_norm[idx]
            ranked.append(
                RankedEntity(
                    entity=ent,
                    final_score=round(final_score, 4),
                    signal_scores=signals,
                )
            )

        ranked.sort(key=lambda r: r.final_score, reverse=True)

        # Apply explicit user sort preference when requested (preserving relevance as tiebreaker)
        if query.sort_by is not None:
            ranked = self._apply_sort_preference(ranked, query.sort_by)

        return ranked[: query.top_k]

    def _apply_sort_preference(
        self,
        ranked: list[RankedEntity],
        sort_pref: SortPreference,
    ) -> list[RankedEntity]:
        field_name = sort_pref.field
        reverse = sort_pref.direction == "desc"

        def _sort_key(item: RankedEntity):
            val = item.entity.attributes.get(field_name)
            if val is None and field_name == "last_updated":
                val = item.entity.last_updated.timestamp()
            missing = val is None
            if isinstance(val, (int, float)):
                num = float(val)
            else:
                num = 0.0
            # Keep items with the sort attribute ahead of items missing it
            return (1 if missing else 0, -num if reverse else num, -item.final_score)

        return sorted(ranked, key=_sort_key)
