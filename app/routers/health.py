"""Health, liveness, component readiness, and cache observability routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from app.core import config
from app.dependencies import get_cache_service, get_container
from app.lifespan import AppContainer
from app.repositories.cache import CacheService
from app.schemas.health import ComponentHealth, LivenessResponse, ReadinessResponse

router = APIRouter(tags=["health"])


@router.get("/health")
async def health():
    """Backward-compatible basic health check."""
    return {"status": "ok"}


@router.get("/health/live", response_model=LivenessResponse)
async def health_live() -> LivenessResponse:
    """Liveness probe confirming the FastAPI process is running."""
    return LivenessResponse(status="alive")


@router.get("/health/cache")
async def health_cache(cache: CacheService = Depends(get_cache_service)):
    """Expose centralized cache policies, connectivity, and structured metrics."""
    if cache.enabled:
        await cache.ping()
    return await cache.health_snapshot()


@router.get("/health/ready", response_model=ReadinessResponse)
async def health_ready(container: AppContainer = Depends(get_container)):
    """Readiness probe reporting real availability of all service components."""
    intent_info = container.intent_service.status_summary()
    crawl_info = container.crawl_service.status_summary()
    rec_info = container.recommendation_service.status_summary()
    ing_info = container.website_ingestion_service.status_summary()

    # Optional Redis cache: degraded/disabled does NOT make the application unavailable
    if not container.cache.enabled:
        redis_status = "disabled"
    else:
        redis_ok = await container.cache.ping()
        redis_status = "ok" if redis_ok else "degraded"

    cache_snapshot = await container.cache.health_snapshot()
    llm_configured = container.intent_service.llm_fallback_configured
    components = {
        "fastapi": ComponentHealth(status="ok", required=True, details={}),
        "intent_model": ComponentHealth(
            status="ok" if intent_info["ready"] else "unavailable",
            required=True,
            details=intent_info,
        ),
        "web_crawler": ComponentHealth(
            status="ok" if crawl_info["ready"] else "unavailable",
            required=config.CRAWL_REQUIRE_ENGINE,
            details=crawl_info,
        ),
        "recommendation_engine": ComponentHealth(
            status="ok" if rec_info["ready"] else "unavailable",
            required=True,
            details=rec_info,
        ),
        "website_ingestion": ComponentHealth(
            status="ok" if ing_info["ready"] else "unavailable",
            required=False,
            details=ing_info,
        ),
        "redis_cache": ComponentHealth(
            status=redis_status,
            required=False,
            details=cache_snapshot,
        ),
        "llm_fallback": ComponentHealth(
            status="configured" if llm_configured else "unconfigured",
            required=False,
            details={"configured": llm_configured},
        ),
    }

    required_ready = all(
        comp.status == "ok" for comp in components.values() if comp.required
    )
    overall_status = "ready" if required_ready else "not_ready"
    if required_ready and redis_status == "degraded":
        overall_status = "degraded"

    payload = ReadinessResponse(
        status=overall_status,
        ready=required_ready,
        components=components,
    )
    status_code = 200 if required_ready else 503
    return JSONResponse(status_code=status_code, content=payload.model_dump())
