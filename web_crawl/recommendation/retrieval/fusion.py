"""Reciprocal Rank Fusion (RRF) combining dense and sparse retrieval candidates."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class FusedCandidate:
    entity_id: str
    rrf_score: float
    dense_score: float | None = None
    sparse_score: float | None = None
    dense_rank: int | None = None
    sparse_rank: int | None = None


def reciprocal_rank_fusion(
    dense_results: list[tuple[str, float]],
    sparse_results: list[tuple[str, float]],
    *,
    rrf_k: int = 60,
    dense_weight: float = 0.55,
    sparse_weight: float = 0.45,
    top_k: int = 50,
) -> list[FusedCandidate]:
    """Fuse ranked dense and sparse candidate lists using weighted Reciprocal Rank Fusion."""
    by_id: dict[str, FusedCandidate] = {}

    for rank, (eid, score) in enumerate(dense_results, start=1):
        contrib = dense_weight / (rrf_k + rank)
        by_id[eid] = FusedCandidate(
            entity_id=eid,
            rrf_score=contrib,
            dense_score=score,
            dense_rank=rank,
        )

    for rank, (eid, score) in enumerate(sparse_results, start=1):
        contrib = sparse_weight / (rrf_k + rank)
        existing = by_id.get(eid)
        if existing is None:
            by_id[eid] = FusedCandidate(
                entity_id=eid,
                rrf_score=contrib,
                sparse_score=score,
                sparse_rank=rank,
            )
        else:
            existing.rrf_score += contrib
            existing.sparse_score = score
            existing.sparse_rank = rank

    fused = sorted(by_id.values(), key=lambda c: c.rrf_score, reverse=True)
    return fused[:top_k]
