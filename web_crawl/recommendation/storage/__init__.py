"""Storage repositories and vector index backends (InMemory + PostgreSQL/pgvector)."""

from web_crawl.recommendation.storage.repository import (
    BaseRecommendationRepository,
    InMemoryRepository,
    PostgresRepository,
    build_repository,
)
from web_crawl.recommendation.storage.vector_store import InMemoryVectorStore

__all__ = [
    "BaseRecommendationRepository",
    "InMemoryRepository",
    "InMemoryVectorStore",
    "PostgresRepository",
    "build_repository",
]
