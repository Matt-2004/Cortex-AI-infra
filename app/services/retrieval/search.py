"""
search.py: hybrid search, dense (embedding) + sparse (keyword), fused with Reciprocal Rank Fusion.
Same idea as hybrid_search() in RAG.ipynb, async so requests don't block each other.

RECEIVES  organization_id, the question, its embedding, and k
RETURNS   up to k hits, best first:
            [{"node": TextNode (code removed), "rrf": float,
              "dense": cosine | None, "sparse": ts_rank | None}, ...]
          [] when nothing is relevant (no keyword match anywhere and best cosine < MIN_DENSE_SCORE);
          the caller refuses without calling the model
"""

import asyncio

from app.core.config import MIN_DENSE_SCORE
from app.repositories import chunks
from app.services.retrieval.code_filter import without_code


async def hybrid_search(organization_id: str, question: str, embedding: list, k: int = 4,
                        candidates: int = 20, rrf_k: int = 60) -> list:
    dense, sparse = await asyncio.gather(
        chunks.dense_search(organization_id, embedding, candidates),
        chunks.sparse_search(organization_id, question, candidates),
    )
    dense, sparse = without_code(dense), without_code(sparse)

    best_dense = max((s for _, s in dense if s is not None), default=0.0)
    if not sparse and best_dense < MIN_DENSE_SCORE:
        return []

    fused = {}
    for name, pairs in (("dense", dense), ("sparse", sparse)):
        for rank, (node, score) in enumerate(pairs):
            hit = fused.setdefault(node.node_id, {"node": node, "rrf": 0.0, "dense": None, "sparse": None})
            hit["rrf"] += 1 / (rrf_k + rank + 1)
            hit[name] = score
    return sorted(fused.values(), key=lambda h: h["rrf"], reverse=True)[:k]
