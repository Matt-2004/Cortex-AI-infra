"""Integration tests against local HTTP server fixtures (static, dynamic JS/API, RSC, 404, 401, deep crawl)."""

from __future__ import annotations

import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Iterator

import pytest

from web_crawl.config import CrawlerSettings, PipelineConfig
from web_crawl.crawler import WebCrawlerPipeline
from web_crawl.response_validator import CrawlStatus

_HAS_CRAWL4AI_BROWSER = (
    importlib.util.find_spec("crawl4ai") is not None
    and importlib.util.find_spec("playwright") is not None
)
pytestmark = pytest.mark.skipif(
    not _HAS_CRAWL4AI_BROWSER,
    reason="Crawl4AI/Playwright browser integration tests require crawl4ai + playwright installed",
)


STATIC_HTML = """<!doctype html>
<html lang="en">
  <head>
    <title>Static Catalog - Acme</title>
    <meta name="description" content="Curated hardware products from Acme." />
    <script type="application/ld+json">
      {
        "@context": "https://schema.org",
        "@type": "Product",
        "name": "Ergonomic Keyboard",
        "description": "Split mechanical keyboard for all-day typing comfort.",
        "offers": {"@type": "Offer", "price": "199.00", "priceCurrency": "USD"}
      }
    </script>
  </head>
  <body>
    <header><nav><a href="/static">Catalog</a><a href="/login">Sign In</a><a href="/page2">Page 2</a></nav></header>
    <main>
      <h1>Acme Hardware Catalog</h1>
      <p>Precision tools engineered for daily software development workflows.</p>
      <a href="/page2">Explore Page 2</a>
    </main>
    <footer><p>All rights reserved 2026</p></footer>
  </body>
</html>
"""

PAGE2_HTML = """<!doctype html>
<html lang="en">
  <head><title>Page 2 - Acme</title></head>
  <body>
    <main>
      <h1>Accessories</h1>
      <p>High-durability cables, wrist rests, and travel sleeves built to last.</p>
      <a href="/static">Back to Catalog</a>
    </main>
  </body>
</html>
"""

DYNAMIC_HTML = """<!doctype html>
<html lang="en">
  <head>
    <title>Dynamic Courses</title>
    <meta name="description" content="Client-side rendered course catalog." />
  </head>
  <body>
    <header><nav><a href="/dynamic">Courses</a><a href="/login">Login</a></nav></header>
    <main id="app">
      <h1>Available Courses</h1>
      <div class="animate-pulse">Loading courses...</div>
    </main>
    <script>
      setTimeout(async () => {
        const res = await fetch('/api/courses');
        const data = await res.json();
        const app = document.getElementById('app');
        app.innerHTML = '<h1>Available Courses</h1><div class="grid">' + data.courses.map(c => `
          <article>
            <img src="${c.thumbnail}" alt="${c.title}" />
            <h3>${c.title}</h3>
            <p>${c.description}</p>
            <span>$${c.price}</span>
            <a href="/courses/${c.id}">View</a>
          </article>
        `).join('') + '</div>';
      }, 250);
    </script>
  </body>
</html>
"""

RSC_PAGE_HTML = """<!doctype html>
<html lang="en">
  <head><title>RSC Page</title></head>
  <body>
    <main>
      <h1>RSC Fallback Services</h1>
      <div class="services">
        <article>
          <h3>Cloud Architecture Audit</h3>
          <p>Comprehensive reliability and cost review of your production cloud infrastructure.</p>
          <span>$499</span>
          <a href="/services/audit">Details</a>
        </article>
        <article>
          <h3>RAG Pipeline Tuning</h3>
          <p>Hybrid search optimization, evaluation harness setup, and latency profiling.</p>
          <span>$799</span>
          <a href="/services/rag">Details</a>
        </article>
      </div>
    </main>
    <script>
      fetch('/rsc-stream?_rsc=test1');
    </script>
  </body>
</html>
"""

RSC_PAYLOAD = "\n".join([
    '2:I[101,[],"ClientComponent"]',
    '0:["$","$L2",null,{"children":"$L3"}]',
    'c:[["$","title","0",{"children":"RSC Page"}]]',
])

COURSES_API_JSON = {
    "success": True,
    "courses": [
        {
            "id": "course-1",
            "title": "Async Python Mastery",
            "description": "Master asyncio, structured concurrency, and resilient network services.",
            "price": 79,
            "category": "Programming",
            "level": "Intermediate",
            "instructor": {"id": "inst-1", "name": "Elena Vance"},
            "thumbnail": "/static/python.jpg",
            "access_token": "should-be-redacted",
        },
        {
            "id": "course-2",
            "title": "Applied Machine Learning",
            "description": "Build production ML pipelines with rigorous evaluation and monitoring.",
            "price": 0,
            "category": "AI",
            "level": "Beginner",
            "instructor": {"id": "inst-2", "name": "Liam Chen"},
            "thumbnail": "/static/ml.jpg",
        },
    ],
}


class _FixtureHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def _send(self, status: int, content_type: str, body: str) -> None:
        raw = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/robots.txt":
            self._send(200, "text/plain", "User-agent: *\nAllow: /\nDisallow: /blocked\n")
        elif path == "/static":
            self._send(200, "text/html; charset=utf-8", STATIC_HTML)
        elif path == "/page2":
            self._send(200, "text/html; charset=utf-8", PAGE2_HTML)
        elif path == "/dynamic":
            self._send(200, "text/html; charset=utf-8", DYNAMIC_HTML)
        elif path == "/api/courses":
            self._send(200, "application/json", json.dumps(COURSES_API_JSON))
        elif path == "/rsc":
            self._send(200, "text/html; charset=utf-8", RSC_PAGE_HTML)
        elif path == "/rsc-stream":
            self._send(200, "text/x-component", RSC_PAYLOAD)
        elif path == "/auth":
            self._send(401, "text/html; charset=utf-8", "<html><body><h1>401 Unauthorized</h1></body></html>")
        elif path == "/blocked":
            self._send(200, "text/html; charset=utf-8", "<html><body><h1>Secret</h1></body></html>")
        else:
            self._send(404, "text/html; charset=utf-8", "<html><head><title>404 Not Found</title></head><body><h1>404</h1><p>Page not found.</p></body></html>")


@pytest.fixture(scope="module")
def local_server_url() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FixtureHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()


def _make_local_config(**crawler_overrides) -> PipelineConfig:
    defaults = dict(
        allow_private_networks=True,
        max_retries=0,
        rate_limit_delay_s=0.0,
        scan_full_page=False,
        delay_before_return_s=0.2,
    )
    defaults.update(crawler_overrides)
    return PipelineConfig(crawler=CrawlerSettings(**defaults))


@pytest.mark.asyncio
async def test_integration_static_site_jsonld_and_boilerplate_removal(local_server_url: str) -> None:
    pipeline = WebCrawlerPipeline(_make_local_config())
    result, _ = await pipeline.crawl(f"{local_server_url}/static")

    assert result["http_status"] == 200
    assert result["crawl_status"] == CrawlStatus.SUCCESS.value
    assert "All rights reserved" not in result["main_content"]["text"]
    assert "Precision tools engineered" in result["main_content"]["text"]
    assert len(result["extracted_entities"]) == 1
    assert result["extracted_entities"][0]["name"] == "Ergonomic Keyboard"
    assert result["extracted_entities"][0]["price"]["amount"] == 199.0
    assert result["extracted_entities"][0]["price"]["currency"] == "USD"
    assert "debug_artifacts" not in result


@pytest.mark.asyncio
async def test_integration_dynamic_js_site_loads_api_and_merges_entities(local_server_url: str) -> None:
    pipeline = WebCrawlerPipeline(_make_local_config())
    result, _ = await pipeline.crawl(f"{local_server_url}/dynamic")

    assert result["http_status"] == 200
    assert result["crawl_status"] == CrawlStatus.SUCCESS.value
    assert "Loading courses..." not in result["main_content"]["text"]
    assert "Async Python Mastery" in result["main_content"]["text"]
    assert len(result["useful_api_responses"]) == 1
    assert result["useful_api_responses"][0]["url"].endswith("/api/courses")
    assert "should-be-redacted" not in json.dumps(result)

    names = {e["name"] for e in result["extracted_entities"]}
    assert names == {"Async Python Mastery", "Applied Machine Learning"}
    py_course = next(e for e in result["extracted_entities"] if e["name"] == "Async Python Mastery")
    assert py_course["price"]["amount"] == 79.0
    assert py_course["price"]["currency"] == "USD"
    assert py_course["provider"] == "Elena Vance"


@pytest.mark.asyncio
async def test_integration_rsc_incomplete_falls_back_to_rendered_html(local_server_url: str) -> None:
    pipeline = WebCrawlerPipeline(_make_local_config())
    result, _ = await pipeline.crawl(f"{local_server_url}/rsc")

    assert result["http_status"] == 200
    assert result["crawl_status"] in (CrawlStatus.SUCCESS.value, CrawlStatus.PARTIAL_SUCCESS.value)
    names = {e["name"] for e in result["extracted_entities"]}
    assert "Cloud Architecture Audit" in names
    assert "RAG Pipeline Tuning" in names
    assert any("RSC" in w for w in result["warnings"])


@pytest.mark.asyncio
async def test_integration_http_404_classified_as_failure(local_server_url: str) -> None:
    pipeline = WebCrawlerPipeline(_make_local_config())
    result, _ = await pipeline.crawl(f"{local_server_url}/does-not-exist")

    assert result["http_status"] == 404
    assert result["crawl_status"] == CrawlStatus.HTTP_ERROR.value
    assert result["extracted_entities"] == []
    assert len(result["errors"]) >= 1


@pytest.mark.asyncio
async def test_integration_http_401_and_robots_block(local_server_url: str) -> None:
    pipeline = WebCrawlerPipeline(_make_local_config())
    auth_res, _ = await pipeline.crawl(f"{local_server_url}/auth")
    assert auth_res["http_status"] == 401
    assert auth_res["crawl_status"] == CrawlStatus.AUTH_REQUIRED.value

    blocked_res, _ = await pipeline.crawl(f"{local_server_url}/blocked")
    assert blocked_res["crawl_status"] == CrawlStatus.BLOCKED_BY_ROBOTS.value


@pytest.mark.asyncio
async def test_integration_deep_crawl_prevents_cycles(local_server_url: str) -> None:
    pipeline = WebCrawlerPipeline(_make_local_config(max_depth=2, max_pages=5))
    result, _ = await pipeline.crawl(f"{local_server_url}/static")

    assert result["crawl_status"] == CrawlStatus.SUCCESS.value
    assert result["pages_crawled"] == 2
    crawled_urls = [p["source_url"] for p in result["pages"]]
    assert len(crawled_urls) == len(set(crawled_urls))
