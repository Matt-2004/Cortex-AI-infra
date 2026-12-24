"""
main.py: builds the unified Cortex AI FastAPI application: CORS, lifespan, routers, and centralized error handling.

Run:   uvicorn app.main:app --reload --port 8000 --env-file .env
"""

from __future__ import annotations

import uuid

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.core.config import CORS_ORIGINS, LOCAL_STORAGE_ENABLED
from app.core.errors import ServiceError
from app.core.logs import log
from app.core.rate_limit import SlidingWindowRateLimiter
from app.lifespan import AppContainer, lifespan
from app.routers import chat, documents, health
from app.routers.v1.router import router as v1_router
from infrastructure.cache import reset_request_id, set_request_id


def create_app(
    *,
    container: AppContainer | None = None,
    rate_limiter: SlidingWindowRateLimiter | None = None,
) -> FastAPI:
    """Create and configure the unified Cortex AI FastAPI instance."""
    application = FastAPI(
        title="Cortex AI Infrastructure",
        version="1.0.0",
        lifespan=lifespan,
    )
    if container is not None:
        application.state.container = container

    limiter = rate_limiter or SlidingWindowRateLimiter()
    application.state.rate_limiter = limiter

    application.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Accept", "Authorization", "X-Request-ID", "X-Tenant-Id", "X-Organization-Id"],
    )

    @application.middleware("http")
    async def enforce_rate_limit(request: Request, call_next):
        if not limiter.enabled:
            return await call_next(request)

        route_info = limiter.classify_route(request.method, request.url.path)
        if route_info is None:
            return await call_next(request)

        bucket, limit = route_info
        client_key = limiter.resolve_client_key(request)
        decision = limiter.check(client_key=client_key, bucket=bucket, limit=limit)

        if not decision.allowed:
            msg = f"Rate limit exceeded. Try again in {decision.reset_after_seconds} seconds."
            return JSONResponse(
                status_code=429,
                content={
                    "detail": msg,
                    "error": {
                        "code": "rate_limit_exceeded",
                        "message": msg,
                    },
                },
                headers={
                    "Retry-After": str(decision.reset_after_seconds),
                    "X-RateLimit-Limit": str(decision.limit),
                    "X-RateLimit-Remaining": "0",
                    "X-RateLimit-Reset": str(decision.reset_after_seconds),
                },
            )

        response = await call_next(request)
        response.headers["X-RateLimit-Limit"] = str(decision.limit)
        response.headers["X-RateLimit-Remaining"] = str(decision.remaining)
        response.headers["X-RateLimit-Reset"] = str(decision.reset_after_seconds)
        return response

    @application.middleware("http")
    async def attach_request_id(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        token = set_request_id(req_id)
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = req_id
            return response
        finally:
            reset_request_id(token)

    @application.exception_handler(ServiceError)
    async def handle_service_error(request: Request, exc: ServiceError):
        body = {
            "detail": exc.message,
            "error": {
                "code": exc.code,
                "message": exc.message,
            },
        }
        if exc.details is not None:
            body["error"]["details"] = exc.details
        return JSONResponse(status_code=exc.status, content=body)

    @application.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, exc: RequestValidationError):
        errors = [
            {
                "loc": list(err.get("loc", [])),
                "msg": err.get("msg", "Invalid value"),
                "type": err.get("type", "value_error"),
            }
            for err in exc.errors()
        ]
        return JSONResponse(
            status_code=422,
            content={
                "detail": errors,
                "error": {
                    "code": "validation_error",
                    "message": "Request validation failed.",
                    "details": {"fields": errors},
                },
            },
        )

    @application.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception):
        log.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={
                "detail": "Internal server error.",
                "error": {
                    "code": "internal_error",
                    "message": "An unexpected internal error occurred.",
                },
            },
        )

    # Health & readiness routes
    application.include_router(health.router)

    # Existing RAG & knowledge-base routes (preserved)
    application.include_router(chat.router)
    if LOCAL_STORAGE_ENABLED:
        # Local development only: stores raw uploaded files in local pgvector instead of S3/.NET backend
        from app.routers import local_documents

        application.include_router(local_documents.router)
    application.include_router(documents.router)

    # Unified AI API v1 routes (/api/v1/intent, /api/v1/crawl, /api/v1/ai)
    application.include_router(v1_router)

    return application


app = create_app()
