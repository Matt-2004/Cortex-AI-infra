"""
recommendation_service.py: application service wrapping `web_crawl.recommendation.RecommendationPipeline`
with centralized Redis caching, async offloading, and cache invalidation on catalog updates.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from app.core import config
from app.core.errors import ServiceError, ValidationServiceError
from app.core.logs import log
from infrastructure.cache import CacheKeyBuilder, CacheService
from web_crawl.recommendation.config import (
    EmbeddingConfig,
    RecommendationConfig,
    RerankerConfig,
    StorageConfig,
)
from web_crawl.recommendation.pipeline import RecommendationPipeline


class RecommendationService:
    """Application service for universal multi-domain product/item recommendation."""

    def __init__(
        self,
        *,
        pipeline: RecommendationPipeline | None = None,
        rec_config: RecommendationConfig | None = None,
        cache: CacheService | None = None,
        catalog_version: str | None = None,
        bootstrap_data_path: Path | None = None,
        bootstrap_website_id: str | None = None,
    ) -> None:
        self._rec_config = rec_config or RecommendationConfig(
            embedding=EmbeddingConfig(
                model_name=config.VOYAGE_MODEL,
                model_version=f"{config.VOYAGE_MODEL}-d{config.EMBED_DIM}-v1",
                backend=config.REC_EMBED_BACKEND,
                output_dimension=config.EMBED_DIM,
                voyage_api_key=config.VOYAGE_API_KEY,
                fallback_dim=config.EMBED_DIM,
                cache_path=config.REC_EMBED_CACHE_PATH,
            ),
            reranker=RerankerConfig(
                enabled=config.REC_RERANKER_ENABLED,
                backend=config.REC_RERANKER_BACKEND,
                device=config.INTENT_MODEL_DEVICE,
            ),
            storage=StorageConfig(
                backend=config.REC_STORAGE_BACKEND,
                pg_dsn=config.REC_PG_DSN,
                embedding_dim=config.EMBED_DIM,
            ),
        )
        self._pipeline: RecommendationPipeline | None = pipeline
        self._cache = cache
        self._catalog_version = catalog_version or config.REC_CATALOG_VERSION
        self._bootstrap_data_path = (
            bootstrap_data_path if bootstrap_data_path is not None else config.REC_BOOTSTRAP_DATA_PATH
        )
        self._bootstrap_website_id = bootstrap_website_id or config.REC_BOOTSTRAP_WEBSITE_ID
        self._fallback_keys = CacheKeyBuilder(environment=config.APP_ENV)
        self._load_error: str | None = None

    @property
    def is_ready(self) -> bool:
        return self._pipeline is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    @property
    def catalog_version(self) -> str:
        return self._catalog_version

    def status_summary(self) -> dict[str, Any]:
        if self._pipeline is None:
            return {
                "ready": False,
                "error": self._load_error,
                "catalog_version": self._catalog_version,
            }
        entities = self._pipeline.repository.list_entities()
        return {
            "ready": True,
            "catalog_version": self._catalog_version,
            "storage_backend": self._rec_config.storage.backend,
            "embedding_model": self._pipeline.embedding_service.model_name,
            "embedding_version": self._pipeline.embedding_service.model_version,
            "reranker_model": self._pipeline.reranker.model_label,
            "indexed_entities": len(entities),
            "error": self._load_error,
        }

    async def startup(self) -> None:
        """Initialize the recommendation pipeline once during FastAPI lifespan startup."""
        if self._pipeline is None:
            try:
                self._pipeline = await asyncio.to_thread(RecommendationPipeline, self._rec_config)
                # In local dev only (never against Render production DB), ensure rec_* pgvector tables exist
                if (
                    self._rec_config.storage.backend == "postgres"
                    and config.LOCAL_STORAGE_ENABLED
                    and ".render.com" not in (self._rec_config.storage.pg_dsn or "").lower()
                    and hasattr(self._pipeline.repository, "run_migrations")
                ):
                    await asyncio.to_thread(self._pipeline.repository.run_migrations)
                self._load_error = None
                log.info(
                    "RecommendationService ready (storage=%s, embedding=%s, reranker=%s)",
                    self._rec_config.storage.backend,
                    self._pipeline.embedding_service.model_version,
                    self._pipeline.reranker.model_label,
                )
            except Exception as exc:
                self._load_error = f"{type(exc).__name__}: {exc}"
                log.error("Failed to initialize RecommendationService: %s", self._load_error)
                return

        # Optional seed catalog load on startup (e.g. local dev / in-memory mode)
        if (
            self._bootstrap_data_path is not None
            and self._bootstrap_data_path.is_file()
            and not self._pipeline.repository.list_entities()
        ):
            try:
                raw = json.loads(self._bootstrap_data_path.read_text(encoding="utf-8"))
                res = await asyncio.to_thread(
                    self._pipeline.ingest,
                    raw,
                    website_id=self._bootstrap_website_id,
                )
                log.info(
                    "Bootstrapped %d recommendation entities for website_id=%s from %s",
                    res.entities_ingested,
                    res.website_id,
                    self._bootstrap_data_path.name,
                )
            except Exception as exc:
                log.warning("Failed to bootstrap recommendation catalog from %s: %s", self._bootstrap_data_path, exc)

    async def shutdown(self) -> None:
        """Release recommendation resources cleanly on shutdown."""
        self._pipeline = None

    def _require_pipeline(self) -> RecommendationPipeline:
        if self._pipeline is None:
            raise ServiceError(
                503,
                "Recommendation service is not initialized.",
                code="recommendation_unavailable",
                details={"reason": self._load_error} if self._load_error else None,
            )
        return self._pipeline

    async def invalidate_website_cache(self, *, website_id: str | None = None) -> int:
        """Invalidate cached recommendation results for a website/tenant via bounded SCAN."""
        if self._cache is None:
            return 0
        deleted = 0
        targets = {website_id} if website_id else {"*"}
        targets.add("default")
        for tenant in targets:
            pattern = self._cache.keys.namespace_pattern(
                namespace="recommendation",
                tenant=tenant,
            )
            deleted += await self._cache.invalidate_pattern(pattern)
        return deleted

    async def ingest(
        self,
        data: Any,
        *,
        website_id: str | None = None,
        source_url: str | None = None,
        prune_missing: bool = False,
    ) -> dict[str, Any]:
        """Ingest product/course/entity JSON and invalidate stale recommendation caches."""
        pipeline = self._require_pipeline()
        result = await asyncio.to_thread(
            pipeline.ingest,
            data,
            website_id=website_id,
            source_url=source_url,
            prune_missing=prune_missing,
        )
        await self.invalidate_website_cache(website_id=result.website_id)
        return result.model_dump(mode="json")

    async def recommend(
        self,
        query: str,
        *,
        website_id: str | None = None,
        top_k: int | None = None,
        retrieval_mode: str = "hybrid_rerank",
        bypass_cache: bool = False,
    ) -> dict[str, Any]:
        """Retrieve and rank relevant products/entities using cache-aside when Redis is active."""
        cleaned = (query or "").strip()
        if not cleaned:
            raise ValidationServiceError("Recommendation query cannot be empty.")

        pipeline = self._require_pipeline()
        keys = self._cache.keys if self._cache is not None else self._fallback_keys
        cache_key = keys.recommendation_key(
            query_payload={
                "query": cleaned,
                "website_id": website_id,
                "top_k": top_k,
                "retrieval_mode": retrieval_mode,
                "embedding_version": pipeline.embedding_service.model_version,
                "reranker_model": pipeline.reranker.model_label,
            },
            catalog_version=self._catalog_version,
            tenant=website_id,
        )

        async def _compute() -> dict[str, Any]:
            resp = await pipeline.recommend(
                cleaned,
                website_id=website_id,
                top_k=top_k,
                retrieval_mode=retrieval_mode,
            )
            return resp.model_dump(mode="json")

        if self._cache is not None:
            computed = await self._cache.get_or_compute(
                key=cache_key,
                compute_fn=_compute,
                namespace="recommendation",
                force_refresh=bypass_cache,
                should_cache=lambda r: isinstance(r, dict) and "recommendations" in r,
                use_distributed_lock=True,
                lock_ttl_ms=15_000,
            )
            return {
                **computed.value,
                "cached": computed.cached,
                "cached_at": computed.cached_at,
                "cache_ttl_remaining": computed.ttl_remaining,
            }

        data = await _compute()
        return {
            **data,
            "cached": False,
            "cached_at": None,
            "cache_ttl_remaining": None,
        }

    def list_entities(
        self,
        *,
        website_id: str | None = None,
        entity_type: str | None = None,
    ) -> list[dict[str, Any]]:
        pipeline = self._require_pipeline()
        entities = pipeline.repository.list_entities(
            website_id=website_id,
            entity_type=entity_type,
        )
        return [e.model_dump(mode="json") for e in entities]

    async def delete_entity(
        self,
        entity_id: str,
        *,
        website_id: str | None = None,
    ) -> bool:
        pipeline = self._require_pipeline()
        deleted = pipeline.repository.delete_entity(entity_id, website_id=website_id)
        if deleted:
            await self.invalidate_website_cache(website_id=website_id)
        return deleted
