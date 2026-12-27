"""
lifespan.py: shared FastAPI application container and startup/shutdown lifecycle management.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from typing import Any

from fastapi import FastAPI

from app.core import clients, config
from app.core.logs import log
from app.repositories import database
from app.repositories.cache import CacheService, build_cache_service
from app.services.ai_service import AIService
from app.services.crawl_service import CrawlService
from app.services.intent_service import IntentService
from app.services.recommendation_service import RecommendationService
from app.services.website_ingestion_service import WebsiteIngestionService
from app.workers import ingestion as ingestion_worker


@dataclass
class AppContainer:
    """Holds process-scoped shared services and infrastructure handles."""

    cache: CacheService
    intent_service: IntentService
    crawl_service: CrawlService
    recommendation_service: RecommendationService
    website_ingestion_service: WebsiteIngestionService
    ai_service: AIService
    startup_errors: dict[str, str] = field(default_factory=dict)
    worker_task: asyncio.Task[Any] | None = None


def build_default_container() -> AppContainer:
    """Construct default service graph without performing expensive I/O at import time."""
    cache = build_cache_service()
    intent_service = IntentService(cache=cache)
    crawl_service = CrawlService(cache=cache)
    recommendation_service = RecommendationService(cache=cache)
    website_ingestion_service = WebsiteIngestionService(
        recommendation_service=recommendation_service,
        cache=cache,
        max_concurrent_jobs=config.INGESTION_MAX_CONCURRENT_JOBS,
    )
    ai_service = AIService(
        intent_service=intent_service,
        crawl_service=crawl_service,
        recommendation_service=recommendation_service,
        website_ingestion_service=website_ingestion_service,
    )
    return AppContainer(
        cache=cache,
        intent_service=intent_service,
        crawl_service=crawl_service,
        recommendation_service=recommendation_service,
        website_ingestion_service=website_ingestion_service,
        ai_service=ai_service,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    container: AppContainer = getattr(app.state, "container", None) or build_default_container()
    app.state.container = container

    # 1. Centralized Redis cache pool (never blocks startup on unavailability)
    if container.cache.enabled:
        ok = await container.cache.connect()
        if not ok and container.cache.last_error:
            container.startup_errors["redis_cache"] = container.cache.last_error

    # 2. Intent classification model & semantic anchors
    if config.INTENT_INIT_ON_STARTUP and not container.intent_service.is_ready:
        try:
            await container.intent_service.startup(require_model=config.INTENT_REQUIRE_MODEL)
            if container.intent_service.load_error:
                container.startup_errors["intent_model"] = container.intent_service.load_error
        except Exception as exc:
            container.startup_errors["intent_model"] = f"{type(exc).__name__}: {exc}"
            log.error("Critical intent startup failure: %s", exc)
            raise

    # 3. Crawler availability & optional browser pre-warm
    await container.crawl_service.startup(init_browser=config.CRAWL_INIT_BROWSER_ON_STARTUP)
    if container.crawl_service.last_error:
        container.startup_errors["web_crawler"] = container.crawl_service.last_error

    # 4. Recommendation service initialization
    await container.recommendation_service.startup()
    if container.recommendation_service.load_error:
        container.startup_errors["recommendation_engine"] = container.recommendation_service.load_error

    # 5. Universal website ingestion service & shared embedding initialization
    await container.website_ingestion_service.startup()

    # 6. Existing SQS document ingestion worker
    if ingestion_worker.enabled():
        container.worker_task = asyncio.create_task(ingestion_worker.run())

    try:
        yield
    finally:
        if container.worker_task is not None:
            container.worker_task.cancel()
            with suppress(asyncio.CancelledError):
                await container.worker_task
            container.worker_task = None

        await container.website_ingestion_service.shutdown()
        await container.recommendation_service.shutdown()
        await container.crawl_service.shutdown()
        await container.intent_service.shutdown()
        await container.cache.close()
        await clients.close_clients()
        await database.close()
        from web_crawl.recommendation.storage.pg_driver import close_all_pg_pools

        close_all_pg_pools()
