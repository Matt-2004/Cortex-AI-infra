"""Vector storage and cosine similarity search with embedding model version tracking."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class VectorRecord:
    entity_id: str
    website_id: str
    vector: np.ndarray
    model_name: str
    model_version: str


class InMemoryVectorStore:
    """Fast NumPy cosine vector store with website isolation and version tracking."""

    def __init__(self) -> None:
        self._records: dict[str, VectorRecord] = {}

    def upsert(
        self,
        *,
        entity_id: str,
        website_id: str,
        vector: np.ndarray,
        model_name: str,
        model_version: str,
    ) -> None:
        arr = np.asarray(vector, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        if norm > 0:
            arr = arr / norm
        self._records[entity_id] = VectorRecord(
            entity_id=entity_id,
            website_id=website_id,
            vector=arr,
            model_name=model_name,
            model_version=model_version,
        )

    def get(self, entity_id: str) -> VectorRecord | None:
        return self._records.get(entity_id)

    def delete(self, entity_id: str) -> bool:
        return self._records.pop(entity_id, None) is not None

    def delete_by_website(self, website_id: str) -> int:
        to_delete = [eid for eid, rec in self._records.items() if rec.website_id == website_id]
        for eid in to_delete:
            del self._records[eid]
        return len(to_delete)

    def search(
        self,
        query_vector: np.ndarray,
        *,
        allowed_ids: set[str] | None = None,
        website_id: str | None = None,
        model_version: str | None = None,
        top_k: int = 50,
    ) -> list[tuple[str, float]]:
        """Return [(entity_id, cosine_similarity)] sorted descending."""
        q = np.asarray(query_vector, dtype=np.float32)
        q_norm = float(np.linalg.norm(q))
        if q_norm == 0.0:
            return []
        q = q / q_norm

        candidates: list[VectorRecord] = []
        for eid, rec in self._records.items():
            if allowed_ids is not None and eid not in allowed_ids:
                continue
            if website_id is not None and rec.website_id != website_id:
                continue
            if model_version is not None and rec.model_version != model_version:
                continue
            if rec.vector.shape[0] != q.shape[0]:
                continue
            candidates.append(rec)

        if not candidates:
            return []

        matrix = np.vstack([c.vector for c in candidates])
        scores = matrix @ q
        order = np.argsort(-scores)[:top_k]
        return [(candidates[int(i)].entity_id, float(scores[int(i)])) for i in order]
