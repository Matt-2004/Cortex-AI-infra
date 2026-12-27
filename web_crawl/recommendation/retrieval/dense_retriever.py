"""Dense vector similarity retriever backed by repository vector search or preloaded vectors."""

from __future__ import annotations

import numpy as np

from web_crawl.recommendation.embeddings.encoder import CachedEmbeddingService
from web_crawl.recommendation.storage.repository import BaseRecommendationRepository


class DenseRetriever:
    """Performs semantic vector similarity search within strict candidate boundaries."""

    def __init__(
        self,
        repository: BaseRecommendationRepository,
        embedding_service: CachedEmbeddingService,
    ) -> None:
        self.repository = repository
        self.embedding_service = embedding_service

    def _resolve_query_vector(
        self,
        query_text: str,
        query_vector: np.ndarray | None,
    ) -> np.ndarray:
        if query_vector is not None:
            arr = np.asarray(query_vector, dtype=np.float32).reshape(-1)
            if arr.shape[0] == self.embedding_service.dimension:
                norm = float(np.linalg.norm(arr))
                return (arr / norm) if norm > 0.0 else arr
        return self.embedding_service.embed_query(query_text)

    @staticmethod
    def _in_memory_cosine_search(
        query_vec: np.ndarray,
        preloaded_vectors: dict[str, np.ndarray],
        allowed_ids: set[str],
        top_k: int,
    ) -> list[tuple[str, float]]:
        ids: list[str] = []
        vecs: list[np.ndarray] = []
        q_dim = query_vec.shape[0]
        for eid in allowed_ids:
            vec = preloaded_vectors.get(eid)
            if vec is not None and vec.shape[0] == q_dim:
                ids.append(eid)
                vecs.append(vec)
        if not ids:
            return []

        q_norm = float(np.linalg.norm(query_vec))
        if q_norm == 0.0:
            return []
        q_unit = (query_vec / q_norm).astype(np.float32)

        mat = np.vstack(vecs).astype(np.float32, copy=False)
        row_norms = np.linalg.norm(mat, axis=1)
        valid_mask = row_norms > 0.0
        if not np.any(valid_mask):
            return []
        sims = np.zeros(len(ids), dtype=np.float32)
        sims[valid_mask] = (mat[valid_mask] @ q_unit) / row_norms[valid_mask]

        order = np.argsort(-sims)[:top_k]
        return [(ids[int(i)], float(sims[int(i)])) for i in order]

    def retrieve(
        self,
        query_text: str,
        *,
        allowed_ids: set[str],
        website_id: str | None = None,
        top_k: int = 50,
        query_vector: np.ndarray | None = None,
        preloaded_vectors: dict[str, np.ndarray] | None = None,
    ) -> list[tuple[str, float]]:
        if not query_text.strip() or not allowed_ids:
            return []
        query_vec = self._resolve_query_vector(query_text, query_vector)
        if preloaded_vectors is not None:
            return self._in_memory_cosine_search(query_vec, preloaded_vectors, allowed_ids, top_k)
        return self.repository.vector_search(
            query_vec,
            allowed_ids=allowed_ids,
            website_id=website_id,
            model_version=self.embedding_service.model_version,
            top_k=top_k,
        )
