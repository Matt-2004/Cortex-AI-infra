"""Shared embedding service for both recommendation entities and policy document chunks.

Reuses existing encoders from `web_crawl.recommendation.embeddings.encoder` (Voyage AI `voyage-4`,
local `BAAI/bge-m3` via sentence-transformers, or deterministic hash fallback), adds centralized
Redis caching by content fingerprint, dimension validation, and batch inference tracking.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from dataclasses import dataclass
from typing import Any

import numpy as np

from app.core import config
from infrastructure.cache import CacheService
from web_crawl.recommendation.config import EmbeddingConfig
from web_crawl.recommendation.embeddings.encoder import (
    BaseEmbeddingEncoder,
    HashEmbeddingEncoder,
    SentenceTransformerEncoder,
    VoyageEmbeddingEncoder,
)

logger = logging.getLogger("cortex.ingestion.embeddings")


@dataclass(slots=True)
class EmbeddingBatchOutput:
    vectors: np.ndarray
    generated_count: int
    cached_count: int
    model_name: str
    model_version: str
    dimension: int


def _text_fingerprint(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:32]


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 0 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (arr / norms).astype(np.float32)


class SharedEmbeddingService:
    """Process-shared embedding service with Redis fingerprint caching and incremental generation."""

    def __init__(
        self,
        *,
        encoder: BaseEmbeddingEncoder | None = None,
        cache: CacheService | None = None,
        backend: str | None = None,
        model_name: str | None = None,
        model_version: str | None = None,
        dimension: int | None = None,
        batch_size: int = 32,
        device: str | None = None,
    ) -> None:
        self._cache = cache
        self._backend = (backend or config.REC_EMBED_BACKEND or "auto").lower()
        self._requested_model = model_name or config.VOYAGE_MODEL
        self._dimension = int(dimension or config.EMBED_DIM)
        self._requested_version = model_version or f"{self._requested_model}-d{self._dimension}-v1"
        self._batch_size = max(1, int(batch_size))
        self._device = device or config.INTENT_MODEL_DEVICE
        self._encoder: BaseEmbeddingEncoder | None = encoder
        self._loaded: bool = encoder is not None

    @property
    def is_loaded(self) -> bool:
        return self._loaded and self._encoder is not None

    @property
    def model_name(self) -> str:
        return self._encoder.model_name if self._encoder is not None else self._requested_model

    @property
    def model_version(self) -> str:
        return self._encoder.model_version if self._encoder is not None else self._requested_version

    @property
    def dimension(self) -> int:
        return self._encoder.dimension if self._encoder is not None else self._dimension

    def load(self) -> None:
        """Load the configured embedding encoder once per worker process."""
        if self._loaded and self._encoder is not None:
            return

        emb_cfg = EmbeddingConfig(
            model_name=self._requested_model,
            model_version=self._requested_version,
            backend=self._backend,
            output_dimension=self._dimension,
            voyage_api_key=config.VOYAGE_API_KEY,
            device=self._device,
            batch_size=self._batch_size,
            fallback_dim=self._dimension,
            cache_path=None,
        )

        if self._backend == "hash":
            self._encoder = HashEmbeddingEncoder(
                dimension=self._dimension,
                model_version=f"{self._requested_version}-hash",
            )
        elif self._backend == "voyage" or (
            self._backend == "auto" and self._requested_model.lower().startswith("voyage")
        ):
            if config.VOYAGE_API_KEY:
                self._encoder = VoyageEmbeddingEncoder(emb_cfg)
            elif self._backend == "voyage":
                raise RuntimeError("VOYAGE_API_KEY is required when embedding backend is 'voyage'.")
            else:
                logger.warning("VOYAGE_API_KEY not set; SharedEmbeddingService using deterministic hash encoder.")
                self._encoder = HashEmbeddingEncoder(
                    dimension=self._dimension,
                    model_version=f"{self._requested_version}-hash",
                )
        elif self._backend in ("auto", "sentence_transformers", "local"):
            try:
                local_cfg = EmbeddingConfig(
                    model_name=self._requested_model if "/" in self._requested_model else "BAAI/bge-m3",
                    model_version=self._requested_version,
                    backend="sentence_transformers",
                    device=self._device,
                    batch_size=self._batch_size,
                    fallback_dim=self._dimension,
                    cache_path=None,
                )
                self._encoder = SentenceTransformerEncoder(local_cfg)
            except Exception as exc:
                if self._backend in ("sentence_transformers", "local"):
                    raise
                logger.warning("Local sentence-transformers unavailable (%s); falling back to hash encoder.", exc)
                self._encoder = HashEmbeddingEncoder(
                    dimension=self._dimension,
                    model_version=f"{self._requested_version}-hash",
                )
        else:
            self._encoder = HashEmbeddingEncoder(
                dimension=self._dimension,
                model_version=f"{self._requested_version}-hash",
            )

        self._loaded = True
        logger.info(
            "SharedEmbeddingService loaded (model=%s, version=%s, dim=%d)",
            self.model_name,
            self.model_version,
            self.dimension,
        )

    async def embed_texts(
        self,
        texts: list[str],
        *,
        content_hashes: list[str] | None = None,
        input_type: str = "document",
        tenant_id: str | None = None,
    ) -> EmbeddingBatchOutput:
        """Batch-embed texts with Redis content-fingerprint caching and dimension validation."""
        if not self._loaded:
            await asyncio.to_thread(self.load)
        assert self._encoder is not None

        if not texts:
            return EmbeddingBatchOutput(
                vectors=np.zeros((0, self.dimension), dtype=np.float32),
                generated_count=0,
                cached_count=0,
                model_name=self.model_name,
                model_version=self.model_version,
                dimension=self.dimension,
            )

        fingerprints = content_hashes or [_text_fingerprint(t) for t in texts]
        results: list[np.ndarray | None] = [None] * len(texts)
        cached_count = 0

        # 1. Batch lookup in centralized Redis cache (`embedding` namespace)
        cache_keys: list[str] = []
        if self._cache is not None and self._cache.policies.is_enabled("embedding"):
            cache_keys = [
                self._cache.keys.embedding_key(
                    text=fp,
                    model_version=self.model_version,
                    dimensions=self.dimension,
                    tenant=tenant_id,
                    input_type=input_type,
                )
                for fp in fingerprints
            ]
            cached_map = await self._cache.get_many(cache_keys, namespace="embedding")
            for idx, ck in enumerate(cache_keys):
                raw_vec = cached_map.get(ck)
                if isinstance(raw_vec, list) and len(raw_vec) == self.dimension:
                    results[idx] = np.asarray(raw_vec, dtype=np.float32)
                    cached_count += 1

        # 2. Compute embeddings ONLY for cache misses
        missing_indices = [i for i, v in enumerate(results) if v is None]
        generated_count = len(missing_indices)
        if missing_indices:
            missing_texts = [texts[i] for i in missing_indices]
            computed_batches: list[np.ndarray] = []
            for start in range(0, len(missing_texts), self._batch_size):
                batch_texts = missing_texts[start : start + self._batch_size]
                batch_vecs = await asyncio.to_thread(
                    self._encoder.encode_batch,
                    batch_texts,
                    input_type=input_type,
                )
                batch_arr = _l2_normalize(batch_vecs)
                if batch_arr.shape != (len(batch_texts), self.dimension):
                    raise ValueError(
                        f"Embedding dimension mismatch: expected ({len(batch_texts)}, {self.dimension}), "
                        f"got {batch_arr.shape}."
                    )
                computed_batches.append(batch_arr)

            computed = np.vstack(computed_batches).astype(np.float32)
            to_cache: dict[str, Any] = {}
            for local_i, orig_i in enumerate(missing_indices):
                vec = computed[local_i]
                results[orig_i] = vec
                if cache_keys:
                    to_cache[cache_keys[orig_i]] = [round(float(x), 6) for x in vec.tolist()]

            if to_cache and self._cache is not None:
                await self._cache.set_many(to_cache, namespace="embedding")

        matrix = np.vstack([v for v in results if v is not None]).astype(np.float32)
        return EmbeddingBatchOutput(
            vectors=matrix,
            generated_count=generated_count,
            cached_count=cached_count,
            model_name=self.model_name,
            model_version=self.model_version,
            dimension=self.dimension,
        )

    async def embed_query(self, query: str, *, tenant_id: str | None = None) -> np.ndarray:
        out = await self.embed_texts([query], input_type="query", tenant_id=tenant_id)
        return out.vectors[0]
