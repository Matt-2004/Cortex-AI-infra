"""Configuration models for the universal multi-domain recommendation system."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class EmbeddingConfig:
    """Embedding model configuration (defaults to Voyage AI `voyage-4`, 512-dim)."""

    model_name: str = field(default_factory=lambda: os.getenv("REC_EMBED_MODEL", "voyage-4"))
    model_version: str = field(default_factory=lambda: os.getenv("REC_EMBED_VERSION", "voyage-4-d512-v1"))
    backend: str = field(default_factory=lambda: os.getenv("REC_EMBED_BACKEND", "auto"))  # auto | voyage | sentence_transformers | hash
    output_dimension: int = field(default_factory=lambda: int(os.getenv("EMBED_DIM", "512")))
    voyage_api_key: str | None = field(default_factory=lambda: os.getenv("VOYAGE_API_KEY"))
    voyage_base_url: str = field(default_factory=lambda: os.getenv("VOYAGE_BASE_URL", "https://api.voyageai.com/v1/embeddings"))
    request_timeout_s: float = 30.0
    device: str = field(default_factory=lambda: os.getenv("REC_DEVICE", "auto"))  # auto | cpu | cuda | mps
    batch_size: int = 32
    normalize_embeddings: bool = True
    fallback_dim: int = field(default_factory=lambda: int(os.getenv("EMBED_DIM", "512")))
    cache_path: Path | None = Path(".rec_cache/embeddings.sqlite")


@dataclass(slots=True)
class RerankerConfig:
    """Cross-encoder reranking configuration."""

    enabled: bool = True
    model_name: str = field(default_factory=lambda: os.getenv("REC_RERANKER_MODEL", "BAAI/bge-reranker-v2-m3"))
    backend: str = field(default_factory=lambda: os.getenv("REC_RERANKER_BACKEND", "auto"))  # auto | cross_encoder | lexical | none
    device: str = field(default_factory=lambda: os.getenv("REC_DEVICE", "auto"))
    batch_size: int = 16
    max_candidates: int = 50
    max_length: int = 512


@dataclass(slots=True)
class RetrievalConfig:
    """Hybrid retrieval and fusion settings."""

    initial_candidates: int = 50
    dense_top_k: int = 50
    sparse_top_k: int = 50
    rrf_k: int = 60
    dense_weight: float = 0.55
    sparse_weight: float = 0.45
    min_dense_score: float = field(default_factory=lambda: float(os.getenv("REC_MIN_DENSE_SCORE", "0.45")))
    default_top_k: int = 5
    max_top_k: int = 25


@dataclass(slots=True)
class RankingWeights:
    """Configurable weights for calibrated final ranking signals.

    Signals that are absent for a given entity/website are excluded from that
    entity's denominator rather than penalized.
    """

    cross_encoder: float = 0.45
    retrieval_fusion: float = 0.25
    preference_match: float = 0.12
    rating: float = 0.08
    popularity: float = 0.05
    freshness: float = 0.03
    availability: float = 0.02


@dataclass(slots=True)
class StorageConfig:
    """PostgreSQL + pgvector or in-memory storage configuration."""

    backend: str = field(default_factory=lambda: os.getenv("REC_STORAGE_BACKEND", "memory"))  # memory | postgres
    pg_dsn: str | None = field(default_factory=lambda: os.getenv("REC_PG_DSN") or os.getenv("PG_DSN"))
    embedding_dim: int = field(default_factory=lambda: int(os.getenv("EMBED_DIM", "512")))  # voyage-4 dimension (512)


@dataclass(slots=True)
class LLMConfig:
    """Optional LLM configuration for query parsing and grounded explanation generation."""

    enable_query_parser_llm: bool = False
    enable_explanation_llm: bool = False
    provider: str = field(default_factory=lambda: os.getenv("REC_LLM_PROVIDER", "openai/gpt-4o-mini"))
    api_key: str | None = field(
        default_factory=lambda: os.getenv("REC_LLM_API_KEY")
        or os.getenv("LLM_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or os.getenv("GROQ_API_KEY")
    )
    max_explanation_tokens: int = 220


@dataclass(slots=True)
class RecommendationConfig:
    """Top-level configuration for the recommendation subsystem."""

    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    reranker: RerankerConfig = field(default_factory=RerankerConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    ranking: RankingWeights = field(default_factory=RankingWeights)
    storage: StorageConfig = field(default_factory=StorageConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    log_level: str = "INFO"
