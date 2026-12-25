"""
dependencies.py: FastAPI dependency injection providers and tenant identity extraction.
"""

from __future__ import annotations

from fastapi import Request

from app.core import config
from app.core.errors import ServiceError
from app.lifespan import AppContainer, build_default_container
from app.repositories.cache import CacheService
from app.services.ai_service import AIService
from app.services.crawl_service import CrawlService
from app.services.intent_service import IntentService
from app.services.recommendation_service import RecommendationService
from app.services.website_ingestion_service import WebsiteIngestionService


def get_container(request: Request) -> AppContainer:
    container = getattr(request.app.state, "container", None)
    if container is None:
        container = build_default_container()
        request.app.state.container = container
    return container


def request_tenant_id(request: Request) -> str | None:
    """Resolve authenticated tenant identity from request state or trusted gateway header."""
    state_tenant = getattr(request.state, "tenant_id", None)
    if isinstance(state_tenant, str) and state_tenant.strip():
        return state_tenant.strip()

    header_tenant = (
        request.headers.get("X-Tenant-Id")
        or request.headers.get("X-Organization-Id")
        or ""
    ).strip()
    if header_tenant:
        return header_tenant[:128]

    return None


def resolve_organization(request: Request, organization_id: str | None = None) -> str:
    tenant = request_tenant_id(request)
    if tenant is not None:
        if organization_id is not None and tenant != organization_id:
            raise ServiceError(403, "Organization does not match the request tenant.", code="tenant_mismatch")
        return tenant
    if config.REQUIRE_TENANT_AUTH:
        raise ServiceError(
            401,
            "Authenticated tenant identity (X-Tenant-Id) is required.",
            code="unauthorized_tenant",
        )
    return organization_id or "default"


def get_tenant_id(request: Request) -> str:
    return resolve_organization(request)


def get_cache_service(request: Request) -> CacheService:
    return get_container(request).cache


# Backward-compatible alias
get_cache = get_cache_service


def get_intent_service(request: Request) -> IntentService:
    return get_container(request).intent_service


def get_crawl_service(request: Request) -> CrawlService:
    return get_container(request).crawl_service


def get_recommendation_service(request: Request) -> RecommendationService:
    return get_container(request).recommendation_service


def get_website_ingestion_service(request: Request) -> WebsiteIngestionService:
    return get_container(request).website_ingestion_service


def get_ai_service(request: Request) -> AIService:
    return get_container(request).ai_service
