"""Hard negative mining using BM25 / dense similarity for contrastive bi-encoder training."""

from __future__ import annotations

from web_crawl.recommendation.retrieval.sparse_retriever import SparseRetriever
from web_crawl.recommendation.schemas.entity import UniversalEntity


def mine_hard_negatives(
    query: str,
    *,
    positive_ids: set[str],
    candidate_pool: list[UniversalEntity],
    top_k: int = 3,
    same_website_id: str | None = None,
) -> list[str]:
    """Mine high-lexical-overlap non-positive candidates as informative hard negatives."""
    pool = [
        ent
        for ent in candidate_pool
        if ent.id not in positive_ids and (same_website_id is None or ent.website_id == same_website_id)
    ]
    if not pool:
        return []

    sparse = SparseRetriever()
    hits = sparse.retrieve(query, candidates=pool, top_k=top_k * 2)
    mined = [eid for eid, _ in hits if eid not in positive_ids][:top_k]

    # If BM25 found fewer than top_k, backfill with remaining distinct entities from pool
    if len(mined) < top_k:
        for ent in pool:
            if ent.id not in mined:
                mined.append(ent.id)
                if len(mined) >= top_k:
                    break
    return mined
