"""
search.py: hybrid search, dense (embedding) + sparse (keyword), fused with Reciprocal Rank Fusion,
plus retrieval confidence scoring.

RECEIVES  organization_id, the question, its embedding, and k
RETURNS
  compute_confidence(dense, sparse)      float in [0.0, 1.0] measuring retrieval confidence
  search_with_confidence(org, q, emb, k) (hits, confidence) where hits is up to k fused passages
                                         ([] when confidence < MIN_DENSE_SCORE)
  hybrid_search(org, q, emb, k)          hits list (backwards-compatible wrapper)
"""

import asyncio

from app.core.config import MIN_DENSE_SCORE, VERY_LOW_CONFIDENCE_SCORE
from app.repositories import chunks
from app.services.retrieval.code_filter import without_code


def compute_confidence(dense: list, sparse: list) -> float:
    """
    Confidence score in [0.0, 1.0] from code-filtered dense (cosine) and sparse (ts_rank) matches.
    - Primarily driven by best dense cosine similarity (multilingual via voyage-4).
    - If dense similarity is below VERY_LOW_CONFIDENCE_SCORE, accidental single-word sparse matches
      do not inflate the score.
    - When top-5 dense and sparse results agree on at least one chunk, adds a small bounded boost.
    """
    if not dense and not sparse:
        return 0.0

    best_dense = max((float(s) for _, s in dense if s is not None), default=0.0)
    best_dense = max(0.0, min(1.0, best_dense))
    best_sparse = max((float(s) for _, s in sparse if s is not None), default=0.0)

    # Edge case for code-heavy documents where all dense top-candidates were stripped as pure code
    # but full-text search found a strong multi-term prose match.
    if not dense and best_sparse >= 0.20:
        return min(0.45, 0.25 + best_sparse * 0.5)

    if best_dense < VERY_LOW_CONFIDENCE_SCORE:
        return best_dense

    dense_top = {node.node_id for node, _ in dense[:5]}
    sparse_top = {node.node_id for node, _ in sparse[:5]}
    if dense_top & sparse_top:
        return min(1.0, best_dense + min(0.06, best_sparse * 0.25))

    return best_dense


async def search_with_confidence(
    organization_id: str,
    question: str,
    embedding: list,
    k: int = 4,
    candidates: int = 20,
    rrf_k: int = 60,
) -> tuple[list, float]:
    dense, sparse = await asyncio.gather(
        chunks.dense_search(organization_id, embedding, candidates),
        chunks.sparse_search(organization_id, question, candidates),
    )
    dense, sparse = without_code(dense), without_code(sparse)
    confidence = compute_confidence(dense, sparse)

    if confidence < MIN_DENSE_SCORE:
        return [], confidence

    fused = {}
    for name, pairs in (("dense", dense), ("sparse", sparse)):
        for rank, (node, score) in enumerate(pairs):
            hit = fused.setdefault(
                node.node_id,
                {"node": node, "rrf": 0.0, "dense": None, "sparse": None},
            )
            hit["rrf"] += 1 / (rrf_k + rank + 1)
            hit[name] = score
    hits = sorted(fused.values(), key=lambda h: h["rrf"], reverse=True)[:k]
    return hits, confidence


async def hybrid_search(
    organization_id: str,
    question: str,
    embedding: list,
    k: int = 4,
    candidates: int = 20,
    rrf_k: int = 60,
) -> list:
    hits, _ = await search_with_confidence(
        organization_id, question, embedding, k=k, candidates=candidates, rrf_k=rrf_k
    )
    return hits
