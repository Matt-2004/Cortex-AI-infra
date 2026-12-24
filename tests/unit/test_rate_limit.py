"""Unit tests for per-tenant / per-IP tiered HTTP rate limiting middleware."""

from __future__ import annotations

import httpx
import pytest

from app.core.rate_limit import SlidingWindowRateLimiter
from app.main import create_app
from tests.conftest import build_test_app


def test_sliding_window_resets_after_window_expires() -> None:
    limiter = SlidingWindowRateLimiter(enabled=True, window_seconds=10, ai_limit=2)
    d1 = limiter.check(client_key="tenant:a", bucket="ai", limit=2, now=100.0)
    d2 = limiter.check(client_key="tenant:a", bucket="ai", limit=2, now=101.0)
    d3 = limiter.check(client_key="tenant:a", bucket="ai", limit=2, now=102.0)
    d4 = limiter.check(client_key="tenant:a", bucket="ai", limit=2, now=111.0)

    assert d1.allowed is True and d1.remaining == 1
    assert d2.allowed is True and d2.remaining == 0
    assert d3.allowed is False and d3.reset_after_seconds >= 8
    assert d4.allowed is True and d4.remaining == 1


@pytest.mark.asyncio
async def test_rate_limit_middleware_enforces_per_tenant_tiers_and_exempts_health_and_polling() -> None:
    _, container = build_test_app()
    limiter = SlidingWindowRateLimiter(
        enabled=True,
        window_seconds=60,
        crawl_limit=1,
        ai_limit=2,
        default_limit=5,
    )
    app = create_app(container=container, rate_limiter=limiter)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. AI tier allows 2 requests for tenant-a, blocks 3rd with 429
        r1 = await client.post(
            "/api/v1/intent/classify",
            json={"text": "Recommend running shoes"},
            headers={"X-Tenant-Id": "tenant-a"},
        )
        assert r1.status_code == 200
        assert r1.headers["X-RateLimit-Limit"] == "2"
        assert r1.headers["X-RateLimit-Remaining"] == "1"

        r2 = await client.post(
            "/api/v1/intent/classify",
            json={"text": "Recommend hiking shoes"},
            headers={"X-Tenant-Id": "tenant-a"},
        )
        assert r2.status_code == 200
        assert r2.headers["X-RateLimit-Remaining"] == "0"

        r3 = await client.post(
            "/api/v1/intent/classify",
            json={"text": "Recommend jackets"},
            headers={"X-Tenant-Id": "tenant-a"},
        )
        assert r3.status_code == 429
        assert r3.json()["error"]["code"] == "rate_limit_exceeded"
        assert int(r3.headers["Retry-After"]) >= 1

        # 2. Separate tenant (tenant-b) has its own independent bucket
        r_b = await client.post(
            "/api/v1/intent/classify",
            json={"text": "Recommend running shoes"},
            headers={"X-Tenant-Id": "tenant-b"},
        )
        assert r_b.status_code == 200

        # 3. Crawl tier uses stricter limit (1/min)
        c1 = await client.post(
            "/api/v1/websites/ingest",
            json={"url": "http://127.0.0.1/blocked"},
            headers={"X-Tenant-Id": "tenant-crawl"},
        )
        assert c1.status_code == 403  # SSRF blocked, still consumes crawl rate bucket
        assert c1.headers["X-RateLimit-Limit"] == "1"

        c2 = await client.post(
            "/api/v1/websites/ingest",
            json={"url": "http://127.0.0.1/blocked"},
            headers={"X-Tenant-Id": "tenant-crawl"},
        )
        assert c2.status_code == 429

        # 4. Health checks & job status polling are exempt (never return 429)
        for _ in range(5):
            h = await client.get("/health/live", headers={"X-Tenant-Id": "tenant-a"})
            assert h.status_code == 200
            assert "X-RateLimit-Limit" not in h.headers

            j = await client.get("/api/v1/jobs/job_missing", headers={"X-Tenant-Id": "tenant-a"})
            assert j.status_code == 404
            assert "X-RateLimit-Limit" not in j.headers
