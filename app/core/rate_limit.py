"""
rate_limit.py: lightweight per-tenant / per-IP sliding-window HTTP rate limiter.

Works in-memory with zero external dependencies (suitable for production without Redis),
applies tiered limits for expensive crawl/ingestion vs AI/LLM vs general routes, and
exempts health probes, CORS preflight, and job/status polling.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass

from fastapi import Request

from app.core import config


@dataclass(slots=True)
class RateLimitDecision:
    allowed: bool
    limit: int
    remaining: int
    reset_after_seconds: int
    bucket: str


class SlidingWindowRateLimiter:
    """Bounded-memory sliding-window rate limiter keyed by (tenant_or_ip, bucket)."""

    def __init__(
        self,
        *,
        enabled: bool | None = None,
        window_seconds: int | None = None,
        crawl_limit: int | None = None,
        ai_limit: int | None = None,
        default_limit: int | None = None,
        max_keys: int = 10_000,
    ) -> None:
        self.enabled = config.RATE_LIMIT_ENABLED if enabled is None else enabled
        self.window_seconds = max(1, int(window_seconds if window_seconds is not None else config.RATE_LIMIT_WINDOW_SECONDS))
        self.crawl_limit = max(1, int(crawl_limit if crawl_limit is not None else config.RATE_LIMIT_CRAWL_PER_MINUTE))
        self.ai_limit = max(1, int(ai_limit if ai_limit is not None else config.RATE_LIMIT_AI_PER_MINUTE))
        self.default_limit = max(1, int(default_limit if default_limit is not None else config.RATE_LIMIT_DEFAULT_PER_MINUTE))
        self._max_keys = max(100, max_keys)
        self._hits: dict[str, deque[float]] = {}

    def classify_route(self, method: str, path: str) -> tuple[str, int] | None:
        """Return (bucket_name, limit) for a route, or None if the route is exempt."""
        m = method.upper()
        if m == "OPTIONS":
            return None

        # Exempt health checks and frontend polling endpoints
        if path == "/health" or path.startswith("/health/"):
            return None
        if m == "GET" and (
            path.startswith("/api/v1/jobs/")
            or (path.startswith("/api/v1/websites/") and path.endswith("/status"))
        ):
            return None

        # Tier 1 (strictest): expensive crawling & website ingestion endpoints
        if m == "POST" and (
            path in ("/api/v1/crawl", "/api/v1/crawl/ingest", "/api/v1/websites/ingest")
            or (path.startswith("/api/v1/websites/") and path.endswith("/refresh"))
        ):
            return "crawl", self.crawl_limit

        # Tier 2: AI / LLM / embedding / retrieval endpoints
        if m == "POST" and path in (
            "/api/v1/ai/process",
            "/api/v1/ai/process/stream",
            "/api/v1/intent/classify",
            "/api/v1/recommendations/query",
            "/policy/stream",
        ):
            return "ai", self.ai_limit

        # Tier 3: general API routes
        return "default", self.default_limit

    @staticmethod
    def resolve_client_key(request: Request) -> str:
        """Key rate limits by authenticated tenant header first, else client IP."""
        tenant = (
            getattr(request.state, "tenant_id", None)
            or request.headers.get("X-Tenant-Id")
            or request.headers.get("X-Organization-Id")
            or ""
        ).strip()
        if tenant:
            return f"tenant:{tenant[:128]}"

        forwarded = (request.headers.get("X-Forwarded-For") or "").split(",")[0].strip()
        if forwarded:
            return f"ip:{forwarded[:64]}"
        host = request.client.host if request.client else "unknown"
        return f"ip:{host}"

    def _prune_store_if_needed(self, now: float) -> None:
        if len(self._hits) < self._max_keys:
            return
        cutoff = now - self.window_seconds
        stale_keys = [k for k, dq in self._hits.items() if not dq or dq[-1] <= cutoff]
        for k in stale_keys:
            self._hits.pop(k, None)
        # If still at capacity, evict oldest entries
        if len(self._hits) >= self._max_keys:
            for k in list(self._hits.keys())[: max(1, self._max_keys // 10)]:
                self._hits.pop(k, None)

    def check(self, *, client_key: str, bucket: str, limit: int, now: float | None = None) -> RateLimitDecision:
        ts = time.monotonic() if now is None else now
        cutoff = ts - self.window_seconds
        full_key = f"{bucket}:{client_key}"

        self._prune_store_if_needed(ts)
        dq = self._hits.get(full_key)
        if dq is None:
            dq = deque()
            self._hits[full_key] = dq

        while dq and dq[0] <= cutoff:
            dq.popleft()

        if len(dq) >= limit:
            reset_after = max(1, math.ceil((dq[0] + self.window_seconds) - ts))
            return RateLimitDecision(
                allowed=False,
                limit=limit,
                remaining=0,
                reset_after_seconds=reset_after,
                bucket=bucket,
            )

        dq.append(ts)
        remaining = max(0, limit - len(dq))
        reset_after = max(1, math.ceil((dq[0] + self.window_seconds) - ts))
        return RateLimitDecision(
            allowed=True,
            limit=limit,
            remaining=remaining,
            reset_after_seconds=reset_after,
            bucket=bucket,
        )
