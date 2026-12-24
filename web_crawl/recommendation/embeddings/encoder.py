"""Configurable embedding encoders (Voyage AI `voyage-4` default, sentence-transformers, and hash fallback)."""

from __future__ import annotations

import hashlib
import logging
import re
from abc import ABC, abstractmethod

import httpx
import numpy as np

from web_crawl.recommendation.config import EmbeddingConfig
from web_crawl.recommendation.embeddings.cache import EmbeddingCache, text_sha256

logger = logging.getLogger("recommendation.embeddings")

# Multilingual token regex supporting Latin, Thai, CJK, Cyrillic, Arabic, and digits
_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+|[\u0E00-\u0E7F]+|[\u4E00-\u9FFF]|[\u0400-\u04FF]+|[\u0600-\u06FF]+")


def resolve_device(requested: str = "auto") -> str:
    """Resolve best available compute device across CUDA, Apple Silicon MPS, and CPU."""
    req = (requested or "auto").strip().lower()
    if req != "auto":
        return req
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def _l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (matrix / norms).astype(np.float32)


class BaseEmbeddingEncoder(ABC):
    """Interface for fixed-dimensional entity and query embedding encoders."""

    model_name: str
    model_version: str
    dimension: int

    @abstractmethod
    def encode_batch(self, texts: list[str], *, input_type: str = "document") -> np.ndarray:
        """Encode a batch of texts into shape (N, dimension) float32 array."""


class VoyageEmbeddingEncoder(BaseEmbeddingEncoder):
    """Voyage AI embedding encoder (default: `voyage-4`, configurable `output_dimension`)."""

    def __init__(self, config: EmbeddingConfig) -> None:
        if not config.voyage_api_key:
            raise ValueError("VOYAGE_API_KEY is required to use VoyageEmbeddingEncoder.")
        self.config = config
        self.model_name = config.model_name
        self.model_version = config.model_version
        self.dimension = int(config.output_dimension)
        self._api_key = config.voyage_api_key
        self._base_url = config.voyage_base_url
        self._timeout_s = config.request_timeout_s
        self._batch_size = min(128, max(1, config.batch_size))

    def encode_batch(self, texts: list[str], *, input_type: str = "document") -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)

        all_vectors: list[np.ndarray] = []
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        with httpx.Client(timeout=self._timeout_s) as client:
            for start in range(0, len(texts), self._batch_size):
                chunk = texts[start : start + self._batch_size]
                payload = {
                    "input": chunk,
                    "model": self.model_name,
                    "input_type": input_type,
                    "output_dimension": self.dimension,
                }
                resp = client.post(self._base_url, headers=headers, json=payload)
                resp.raise_for_status()
                body = resp.json()
                data_rows = sorted(body.get("data", []), key=lambda item: item.get("index", 0))
                if len(data_rows) != len(chunk):
                    raise RuntimeError(
                        f"Voyage API returned {len(data_rows)} embeddings for {len(chunk)} inputs."
                    )
                batch_arr = np.asarray([row["embedding"] for row in data_rows], dtype=np.float32)
                all_vectors.append(batch_arr)

        matrix = np.vstack(all_vectors).astype(np.float32)
        if matrix.shape[1] != self.dimension:
            self.dimension = int(matrix.shape[1])
        return _l2_normalize_rows(matrix) if self.config.normalize_embeddings else matrix


class SentenceTransformerEncoder(BaseEmbeddingEncoder):
    """Local pretrained bi-encoder powered by sentence-transformers."""

    def __init__(self, config: EmbeddingConfig) -> None:
        from sentence_transformers import SentenceTransformer

        self.config = config
        self.model_name = config.model_name
        self.model_version = config.model_version
        self.device = resolve_device(config.device)
        logger.info("Loading local embedding model %s on device=%s", self.model_name, self.device)
        self._model = SentenceTransformer(self.model_name, device=self.device)
        dim = self._model.get_sentence_embedding_dimension()
        self.dimension = int(dim) if dim else config.output_dimension

    def encode_batch(self, texts: list[str], *, input_type: str = "document") -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        vectors = self._model.encode(
            texts,
            batch_size=self.config.batch_size,
            normalize_embeddings=self.config.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


class HashEmbeddingEncoder(BaseEmbeddingEncoder):
    """Deterministic multilingual character-ngram & word feature-hashing encoder.

    Used for fast offline unit tests and as a graceful fallback if API/neural weights are unavailable.
    """

    def __init__(self, dimension: int = 512, model_version: str = "hash-fallback-v1") -> None:
        self.model_name = "deterministic-multilingual-hash"
        self.model_version = model_version
        self.dimension = dimension

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        lowered = (text or "").lower()
        tokens = _TOKEN_RE.findall(lowered)

        features: list[tuple[str, float]] = []
        for tok in tokens:
            features.append((f"w:{tok}", 2.0))
            if len(tok) >= 3:
                for i in range(len(tok) - 2):
                    features.append((f"c3:{tok[i:i+3]}", 1.0))
        for i in range(len(tokens) - 1):
            features.append((f"b:{tokens[i]}_{tokens[i+1]}", 1.5))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * weight

        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec

    def encode_batch(self, texts: list[str], *, input_type: str = "document") -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return np.vstack([self._encode_one(t) for t in texts]).astype(np.float32)


class CachedEmbeddingService:
    """Batch embedding service with content-hash caching, input_type separation, and model version tracking."""

    def __init__(
        self,
        encoder: BaseEmbeddingEncoder,
        cache: EmbeddingCache | None = None,
    ) -> None:
        self.encoder = encoder
        self.cache = cache or EmbeddingCache(db_path=None)

    @property
    def model_name(self) -> str:
        return self.encoder.model_name

    @property
    def model_version(self) -> str:
        return self.encoder.model_version

    @property
    def dimension(self) -> int:
        return self.encoder.dimension

    def embed_texts(
        self,
        texts: list[str],
        content_hashes: list[str] | None = None,
        *,
        input_type: str = "document",
    ) -> tuple[np.ndarray, int, int]:
        """Return (embeddings_matrix, generated_count, cached_count)."""
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32), 0, 0

        raw_hashes = content_hashes or [text_sha256(t) for t in texts]
        # Namespace cache keys by input_type so Voyage document vs query vectors never collide
        cache_keys = [f"{input_type}:{h}" for h in raw_hashes]

        results: list[np.ndarray | None] = [None] * len(texts)
        missing_indices: list[int] = []
        missing_texts: list[str] = []
        cached_count = 0

        for idx, (txt, ckey) in enumerate(zip(texts, cache_keys)):
            hit = self.cache.get(self.model_name, self.model_version, ckey)
            if hit is not None and hit.shape[0] == self.dimension:
                results[idx] = hit
                cached_count += 1
            else:
                missing_indices.append(idx)
                missing_texts.append(txt)

        generated_count = len(missing_indices)
        if missing_texts:
            computed = self.encoder.encode_batch(missing_texts, input_type=input_type)
            to_cache: list[tuple[str, np.ndarray]] = []
            for local_i, orig_i in enumerate(missing_indices):
                vec = computed[local_i]
                results[orig_i] = vec
                to_cache.append((cache_keys[orig_i], vec))
            self.cache.set_many(self.model_name, self.model_version, to_cache)

        matrix = np.vstack([r for r in results if r is not None]).astype(np.float32)
        return matrix, generated_count, cached_count

    def embed_query(self, query: str) -> np.ndarray:
        """Generate a single query embedding using `input_type='query'` for asymmetric retrieval models."""
        mat, _, _ = self.embed_texts([query], input_type="query")
        return mat[0]


def build_embedding_service(config: EmbeddingConfig) -> CachedEmbeddingService:
    """Factory creating the configured embedding service (defaults to Voyage AI `voyage-4`)."""
    cache = EmbeddingCache(db_path=config.cache_path)
    backend = (config.backend or "auto").strip().lower()

    if backend == "hash":
        return CachedEmbeddingService(
            HashEmbeddingEncoder(dimension=config.fallback_dim, model_version=f"{config.model_version}-hash"),
            cache=cache,
        )

    if backend == "voyage" or (backend == "auto" and config.model_name.lower().startswith("voyage")):
        if config.voyage_api_key:
            return CachedEmbeddingService(VoyageEmbeddingEncoder(config), cache=cache)
        if backend == "voyage":
            raise ValueError(
                "REC_EMBED_BACKEND=voyage requires VOYAGE_API_KEY to be set in the environment."
            )
        logger.warning(
            "VOYAGE_API_KEY is not set for %s; falling back to HashEmbeddingEncoder (%d-dim).",
            config.model_name,
            config.fallback_dim,
        )
        return CachedEmbeddingService(
            HashEmbeddingEncoder(dimension=config.fallback_dim, model_version=f"{config.model_version}-hash"),
            cache=cache,
        )

    if backend in ("auto", "sentence_transformers"):
        try:
            encoder = SentenceTransformerEncoder(config)
            return CachedEmbeddingService(encoder, cache=cache)
        except Exception as exc:
            if backend == "sentence_transformers":
                raise
            logger.warning(
                "Falling back to HashEmbeddingEncoder because loading %s failed: %s",
                config.model_name,
                exc,
            )

    return CachedEmbeddingService(
        HashEmbeddingEncoder(dimension=config.fallback_dim, model_version=f"{config.model_version}-hash"),
        cache=cache,
    )
