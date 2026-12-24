"""Tests for HybridUniversalCrawler (Fast HTTP -> Crawl4AI/Playwright escalation -> Public JSON API fallback),
including reproduction of Next.js CSR pages like fit-lab-psi.vercel.app/courses.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest

from web_crawl.crawler import HybridUniversalCrawler, looks_like_csr_shell
from web_crawl.recommendation.config import EmbeddingConfig, RecommendationConfig, RerankerConfig
from web_crawl.recommendation.pipeline import RecommendationPipeline
from website_ingestion import (
    InMemoryIngestionStore,
    IngestionJobRecord,
    IngestionOptions,
    JobStatus,
    SharedEmbeddingService,
    UniversalWebsiteIngestionPipeline,
    WebsiteRecord,
    derive_website_identity,
)


def test_looks_like_csr_shell_distinguishes_ssr_from_js_shells() -> None:
    # 1. Empty Next.js CSR shell -> True
    next_csr = (
        '<!DOCTYPE html><html><head><title>Browse Courses · FitLab</title></head>'
        '<body><div id="__next"><main>Loading...</main></div>'
        '<script src="/_next/static/chunks/main.js"></script></body></html>'
    )
    assert looks_like_csr_shell(next_csr) is True

    # 2. Empty Vite/React SPA shell -> True
    vite_csr = (
        '<!DOCTYPE html><html><head><title>Shop</title></head>'
        '<body><div id="root"></div><script type="module" src="/assets/index.js"></script></body></html>'
    )
    assert looks_like_csr_shell(vite_csr) is True

    # 3. SSR page with real prose -> False (stays on fast HTTP)
    ssr_html = (
        "<!DOCTYPE html><html><head><title>Return Policy</title></head><body><main>"
        "<h1>Return Policy</h1><p>Customers may return unworn items in original packaging within 30 days "
        "of delivery for a full refund to the original payment method. Exchanges ship free of charge.</p>"
        '<script src="/_next/static/chunks/main.js"></script></main></body></html>'
    )
    assert looks_like_csr_shell(ssr_html) is False

    # 4. Page with JSON-LD structured data -> False (HTTP extraction already works)
    ld_html = (
        '<!DOCTYPE html><html><head><script type="application/ld+json">'
        '{"@type":"Product","name":"Shoe"}</script></head>'
        '<body><div id="__next"></div><script src="/_next/static/chunks/main.js"></script></body></html>'
    )
    assert looks_like_csr_shell(ld_html) is False


@dataclass
class _StubBrowserResult:
    url: str
    redirected_url: str
    status_code: int = 200
    redirected_status_code: int | None = None
    html: str = ""
    success: bool = True
    error_message: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    network_requests: list[dict[str, Any]] = field(default_factory=list)


class _StubBrowserCrawler:
    def __init__(self, html_by_url: dict[str, tuple[str, list[dict[str, Any]]]]) -> None:
        self.html_by_url = html_by_url
        self.calls: list[str] = []

    async def arun(self, url: str, config: Any = None) -> _StubBrowserResult:
        self.calls.append(url)
        html, net = self.html_by_url[url]
        return _StubBrowserResult(url=url, redirected_url=url, html=html, network_requests=net)

    async def close(self) -> None:
        return None


@pytest.mark.asyncio
async def test_hybrid_crawler_fast_http_for_ssr_and_browser_escalation_for_csr() -> None:
    ssr_url = "https://hybrid.demo.test/policy"
    csr_url = "https://hybrid.demo.test/courses"
    missing_url = "https://hybrid.demo.test/missing"

    ssr_html = (
        "<html><head><title>Policy</title></head><body><main>"
        "<h1>Refund Policy</h1><p>All courses include a 14-day full refund guarantee with zero cancellation fees "
        "when requested through customer support before completing 25 percent of the curriculum.</p>"
        "</main></body></html>"
    )
    csr_shell = (
        '<html><head><title>Courses</title></head><body><div id="__next"></div>'
        '<script src="/_next/static/chunks/courses.js"></script></body></html>'
    )
    rendered_csr_html = (
        "<html><head><title>Courses</title></head><body><main>"
        "<h1>All Courses</h1><article><h3>Morning Yoga Flow</h3><p>Six-week morning practice.</p></article>"
        "</main></body></html>"
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        if u == ssr_url:
            if request.headers.get("if-none-match") == '"pol-v1"':
                return httpx.Response(304, headers={"etag": '"pol-v1"'}, request=request)
            return httpx.Response(200, text=ssr_html, headers={"etag": '"pol-v1"'}, request=request)
        if u == csr_url:
            return httpx.Response(200, text=csr_shell, headers={"etag": '"csr-v1"'}, request=request)
        return httpx.Response(404, text="Not Found", request=request)

    stub_browser = _StubBrowserCrawler(
        html_by_url={
            csr_url: (
                rendered_csr_html,
                [
                    {"event_type": "request", "url": "https://hybrid.demo.test/api/courses", "method": "GET", "resource_type": "fetch"},
                    {
                        "event_type": "response",
                        "url": "https://hybrid.demo.test/api/courses",
                        "status": 200,
                        "headers": {"content-type": "application/json"},
                        "body": json.dumps({"courses": [{"id": "c1", "name": "Morning Yoga Flow", "price": 59}]}),
                        "resource_type": "fetch",
                    },
                ],
            )
        }
    )

    crawler = HybridUniversalCrawler(
        allow_private_networks=False,
        resolve_dns=False,
        transport=httpx.MockTransport(_handler),
        browser_crawler=stub_browser,
        enable_browser=True,
    )
    await crawler.start()
    try:
        # 1. SSR page -> stays on fast Tier 1 HTTP (0 browser calls!)
        res_ssr = await crawler.arun(ssr_url)
        assert res_ssr.success is True
        assert "14-day full refund" in res_ssr.html
        assert crawler.browser_escalations == 0

        # 2. HTTP 304 -> never escalates to browser!
        res_304 = await crawler.arun(ssr_url, etag='"pol-v1"')
        assert res_304.not_modified is True
        assert crawler.browser_escalations == 0

        # 3. HTTP 404 -> never escalates to browser!
        res_404 = await crawler.arun(missing_url)
        assert res_404.status_code == 404
        assert crawler.browser_escalations == 0

        # 4. CSR empty shell -> automatically escalates to Tier 2a browser + preserves ETag!
        res_csr = await crawler.arun(csr_url)
        assert crawler.browser_escalations == 1
        assert stub_browser.calls == [csr_url]
        assert "Morning Yoga Flow" in res_csr.html
        assert len(res_csr.network_requests) == 2
        assert getattr(res_csr, "etag", None) == '"csr-v1"'
    finally:
        await crawler.close()


@pytest.mark.asyncio
async def test_fitlab_csr_site_ingests_via_tier2b_api_probe_when_browser_absent() -> None:
    """Reproduces the exact fit-lab-psi.vercel.app Next.js CSR scenario without Playwright."""
    root = "https://fitlab-csr.demo.test"

    home_html = (
        "<!DOCTYPE html><html lang='en'><head><title>FitLab</title></head><body>"
        "<header><nav>"
        "<a href='/courses'>Courses</a>"
        "<a href='/courses?category=Yoga'>Yoga</a>"
        "<a href='/refund-policy'>Refund Policy</a>"
        "</nav></header>"
        "<main><h1>Train With Certified Fitness Coaches</h1>"
        "<p>FitLab offers structured strength, yoga, HIIT, and mobility programs online.</p>"
        "<a href='/courses/6aae54dd157abb66d69eb362'>Strength Primer</a>"
        "<a href='/courses/6aae54dd157abb66d69eb364'>Morning Yoga Flow</a>"
        "</main></body></html>"
    )
    empty_csr_shell = (
        '<!DOCTYPE html><html lang="en"><head><title>Browse Courses · FitLab</title></head>'
        '<body><div id="__next"><main>Loading...</main></div>'
        '<script src="/_next/static/chunks/app-courses.js"></script></body></html>'
    )
    policy_html = (
        "<!DOCTYPE html><html lang='en'><head><title>Refund Policy · FitLab</title></head><body><main>"
        "<h1>Refund Policy</h1>"
        "<h2>14-Day Money-Back Guarantee</h2>"
        "<p>All paid FitLab courses include a 14-day full refund guarantee if you are not satisfied.</p>"
        "</main></body></html>"
    )

    course_1 = {
        "id": "6aae54dd157abb66d69eb362",
        "name": "Strength Primer: Seven Days",
        "description": "A free one-week introduction to resistance training with dumbbells.",
        "category": "Strength Training",
        "level": "Beginner",
        "price": 0,
        "currency": "USD",
        "rating": 4.5,
        "url": f"{root}/courses/6aae54dd157abb66d69eb362",
    }
    course_2 = {
        "id": "6aae54dd157abb66d69eb364",
        "name": "Morning Yoga Flow",
        "description": "Six-week morning yoga practice for flexibility and calm.",
        "category": "Yoga",
        "level": "Beginner",
        "price": 59,
        "currency": "USD",
        "rating": 4.8,
        "url": f"{root}/courses/6aae54dd157abb66d69eb364",
    }

    def _handler(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        if u in (f"{root}/", root):
            return httpx.Response(200, text=home_html, headers={"content-type": "text/html"}, request=request)
        if u == f"{root}/refund-policy":
            return httpx.Response(200, text=policy_html, headers={"content-type": "text/html"}, request=request)
        if u in (
            f"{root}/courses",
            f"{root}/courses?category=Yoga",
            f"{root}/courses/6aae54dd157abb66d69eb362",
            f"{root}/courses/6aae54dd157abb66d69eb364",
        ):
            return httpx.Response(200, text=empty_csr_shell, headers={"content-type": "text/html"}, request=request)
        if u == f"{root}/api/courses":
            return httpx.Response(
                200,
                json={"courses": [course_1, course_2]},
                headers={"content-type": "application/json"},
                request=request,
            )
        if u == f"{root}/api/courses?category=Yoga":
            return httpx.Response(
                200,
                json={"courses": [course_2]},
                headers={"content-type": "application/json"},
                request=request,
            )
        if u == f"{root}/api/courses/6aae54dd157abb66d69eb362":
            return httpx.Response(200, json={"course": course_1}, headers={"content-type": "application/json"}, request=request)
        if u == f"{root}/api/courses/6aae54dd157abb66d69eb364":
            return httpx.Response(200, json={"course": course_2}, headers={"content-type": "application/json"}, request=request)
        return httpx.Response(404, text="Not Found", request=request)

    crawler = HybridUniversalCrawler(
        allow_private_networks=False,
        resolve_dns=False,
        transport=httpx.MockTransport(_handler),
        enable_browser=False,  # Force Tier 2b fallback even with no Chromium installed
        enable_api_probe_fallback=True,
    )
    await crawler.start()
    try:
        store = InMemoryIngestionStore()
        rec_pipe = RecommendationPipeline(
            RecommendationConfig(
                embedding=EmbeddingConfig(backend="hash", cache_path=None),
                reranker=RerankerConfig(backend="lexical"),
            )
        )
        emb = SharedEmbeddingService(backend="hash", dimension=512)
        emb.load()

        identity = derive_website_identity(f"{root}/", tenant_id="fitlab-dev", resolve_dns=False)
        website = WebsiteRecord(
            website_id=identity.website_id,
            tenant_id="fitlab-dev",
            root_url=identity.root_url,
            canonical_root_url=identity.canonical_root_url,
            domain=identity.domain,
        )
        job = IngestionJobRecord(
            job_id="job_fitlab_csr",
            website_id=website.website_id,
            tenant_id="fitlab-dev",
            url=website.root_url,
            options=IngestionOptions(max_pages=20, max_depth=3, rate_limit_delay_s=0.0),
        )
        pipeline = UniversalWebsiteIngestionPipeline(
            store=store,
            embedding_service=emb,
            recommendation_repository=rec_pipe.repository,
            schema_registry=rec_pipe.registry,
            crawler=crawler,
            allow_private_networks=False,
            resolve_dns=False,
        )
        done_job, done_site = await pipeline.run(job=job, website=website)

        assert done_job.status == JobStatus.READY, f"Errors: {done_job.errors}, Warnings: {done_job.warnings}"
        assert done_job.statistics.pages_failed == 0
        assert crawler.api_probe_hits >= 4
        assert done_site.capabilities.recommendation["ready"] is True
        assert done_site.capabilities.policy_question["ready"] is True

        names = {e.name for e in rec_pipe.repository.list_entities(website_id=website.website_id)}
        assert "Strength Primer: Seven Days" in names
        assert "Morning Yoga Flow" in names

        rec_res = await rec_pipe.recommend("beginner morning yoga flexibility course", website_id=website.website_id, top_k=2)
        assert any(r.name == "Morning Yoga Flow" for r in rec_res.recommendations)
    finally:
        await crawler.close()
