"""Unit tests for CrawlService: SSRF blocking, timeouts, HTTP errors, concurrency, and caching."""

from __future__ import annotations

import asyncio
import socket
from typing import Any

import pytest

from app.core.errors import (
    BlockedURLServiceError,
    CrawlTimeoutServiceError,
    CrawlUpstreamServiceError,
    ValidationServiceError,
)
from app.repositories.cache import build_cache_service
from app.services.crawl_service import CrawlService
from tests.conftest import FakeRedisClient
from web_crawl import CrawlStatus


class FakeCrawlerPipeline:
    """Configurable async double for web_crawl.WebCrawlerPipeline."""

    def __init__(
        self,
        *,
        result: dict[str, Any] | None = None,
        delay_s: float = 0.0,
        raise_exc: Exception | None = None,
        counter: dict[str, int] | None = None,
        concurrency_tracker: dict[str, int] | None = None,
    ) -> None:
        self.result = result
        self.delay_s = delay_s
        self.raise_exc = raise_exc
        self.counter = counter
        self.concurrency_tracker = concurrency_tracker

    async def crawl(self, raw_url: str, *, crawler: Any = None) -> tuple[dict[str, Any], Any]:
        if self.counter is not None:
            self.counter["calls"] = self.counter.get("calls", 0) + 1
        if self.concurrency_tracker is not None:
            self.concurrency_tracker["active"] += 1
            self.concurrency_tracker["peak"] = max(
                self.concurrency_tracker["peak"],
                self.concurrency_tracker["active"],
            )
        try:
            if self.delay_s > 0:
                await asyncio.sleep(self.delay_s)
            if self.raise_exc is not None:
                raise self.raise_exc
            if self.result is not None:
                return dict(self.result), None
            return (
                {
                    "source_url": raw_url,
                    "final_url": raw_url,
                    "http_status": 200,
                    "crawl_status": CrawlStatus.SUCCESS.value,
                    "page_metadata": {"title": "Catalog"},
                    "main_content": {"title": "Catalog", "headings": [], "text": "Sample content", "tables": []},
                    "extracted_entities": [
                        {
                            "entity_type": "product",
                            "name": "Trail Runner",
                            "description": "Lightweight trail runner shoes with responsive cushioning.",
                            "category": "Footwear",
                            "price": {"amount": 95, "currency": "USD"},
                        }
                    ],
                    "relevant_internal_links": [],
                    "useful_api_responses": [],
                    "extraction_method": "deterministic:json_ld",
                    "warnings": [],
                    "errors": [],
                },
                None,
            )
        finally:
            if self.concurrency_tracker is not None:
                self.concurrency_tracker["active"] -= 1


def _patch_public_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_getaddrinfo(host, port, type=0):  # noqa: A002
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "blocked_url",
    [
        "http://localhost:8000/admin",
        "http://127.0.0.1/secret",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/internal",
        "http://192.168.1.1/",
        "http://metadata.google.internal/",
    ],
)
async def test_crawl_service_blocks_ssrf_urls(blocked_url: str) -> None:
    svc = CrawlService(
        allow_private_networks=False,
        pipeline_factory=lambda cfg: FakeCrawlerPipeline(),
        shared_crawler=object(),
    )
    with pytest.raises(BlockedURLServiceError):
        await svc.crawl(blocked_url)


@pytest.mark.asyncio
async def test_crawl_service_rejects_malformed_url() -> None:
    svc = CrawlService(
        allow_private_networks=False,
        pipeline_factory=lambda cfg: FakeCrawlerPipeline(),
        shared_crawler=object(),
    )
    with pytest.raises(ValidationServiceError):
        await svc.crawl("javascript:alert(1)")


@pytest.mark.asyncio
async def test_crawl_service_handles_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_public_dns(monkeypatch)
    svc = CrawlService(
        default_timeout_s=0.05,
        pipeline_factory=lambda cfg: FakeCrawlerPipeline(delay_s=0.3),
        shared_crawler=object(),
    )
    with pytest.raises(CrawlTimeoutServiceError):
        await svc.crawl("https://example.com/slow")


@pytest.mark.asyncio
async def test_crawl_service_handles_upstream_http_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_public_dns(monkeypatch)
    err_payload = {
        "source_url": "https://example.com/missing",
        "final_url": "https://example.com/missing",
        "http_status": 404,
        "crawl_status": CrawlStatus.HTTP_ERROR.value,
        "errors": ["HTTP 404 error returned for https://example.com/missing."],
        "warnings": [],
    }
    svc = CrawlService(
        pipeline_factory=lambda cfg: FakeCrawlerPipeline(result=err_payload),
        shared_crawler=object(),
    )
    with pytest.raises(CrawlUpstreamServiceError) as exc_info:
        await svc.crawl("https://example.com/missing")
    assert exc_info.value.status == 502
    assert exc_info.value.code == "crawl_http_error"
    assert exc_info.value.details["status_code"] == 404


@pytest.mark.asyncio
async def test_crawl_service_handles_ssrf_redirect_and_robots_block(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_public_dns(monkeypatch)
    redirect_err = {
        "source_url": "https://example.com/redir",
        "final_url": "https://example.com/redir",
        "http_status": None,
        "crawl_status": CrawlStatus.VALIDATION_ERROR.value,
        "errors": ["Blocked unsafe redirect destination: Blocked non-public IP address (SSRF protection)"],
        "warnings": [],
    }
    svc = CrawlService(
        pipeline_factory=lambda cfg: FakeCrawlerPipeline(result=redirect_err),
        shared_crawler=object(),
    )
    with pytest.raises(BlockedURLServiceError):
        await svc.crawl("https://example.com/redir")

    robots_err = {
        "source_url": "https://example.com/private",
        "final_url": "https://example.com/private",
        "http_status": None,
        "crawl_status": CrawlStatus.BLOCKED_BY_ROBOTS.value,
        "errors": ["Crawling disallowed by robots.txt for https://example.com/private."],
        "warnings": [],
    }
    svc_robots = CrawlService(
        pipeline_factory=lambda cfg: FakeCrawlerPipeline(result=robots_err),
        shared_crawler=object(),
    )
    with pytest.raises(BlockedURLServiceError):
        await svc_robots.crawl("https://example.com/private")


@pytest.mark.asyncio
async def test_crawl_service_concurrency_limit_and_caching_and_force_refresh(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_public_dns(monkeypatch)
    counter = {"calls": 0}
    tracker = {"active": 0, "peak": 0}
    fake_redis = FakeRedisClient()
    cache = build_cache_service(redis_client=fake_redis, environment="test", jitter_ratio=0.0)

    svc = CrawlService(
        cache=cache,
        max_concurrent=2,
        pipeline_factory=lambda cfg: FakeCrawlerPipeline(
            delay_s=0.05,
            counter=counter,
            concurrency_tracker=tracker,
        ),
        shared_crawler=object(),
    )

    # 4 distinct URLs concurrently -> semaphore bounds peak concurrency to 2
    results = await asyncio.gather(
        svc.crawl("https://example.com/p1"),
        svc.crawl("https://example.com/p2"),
        svc.crawl("https://example.com/p3"),
        svc.crawl("https://example.com/p4"),
    )
    assert all(r["success"] for r in results)
    assert tracker["peak"] <= 2
    assert counter["calls"] == 4

    # Repeated crawl hits Redis cache
    cached_res = await svc.crawl("https://example.com/p1")
    assert cached_res["metadata"]["cached"] is True
    assert counter["calls"] == 4

    # force_refresh bypasses cache and updates it
    refreshed = await svc.crawl("https://example.com/p1", options={"force_refresh": True})
    assert refreshed["metadata"]["cached"] is False
    assert counter["calls"] == 5

    # Cache invalidation removes entry
    await svc.invalidate_cache("https://example.com/p1")
    after_inv = await svc.crawl("https://example.com/p1")
    assert after_inv["metadata"]["cached"] is False
    assert counter["calls"] == 6
