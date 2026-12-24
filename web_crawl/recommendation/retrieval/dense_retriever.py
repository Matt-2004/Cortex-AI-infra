"""Dense vector similarity retriever backed by repository vector search."""

from __future__ import annotations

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

    def retrieve(
        self,
        query_text: str,
        *,
        allowed_ids: set[str],
        website_id: str | None = None,
        top_k: int = 50,
    ) -> list[tuple[str, float]]:
        if not query_text.strip() or not allowed_ids:
            return []
        query_vec = self.embedding_service.embed_query(query_text)
        return self.repository.vector_search(
            query_vec,
            allowed_ids=allowed_ids,
            website_id=website_id,
            model_version=self.embedding_service.model_version,
            top_k=top_k,
        )
