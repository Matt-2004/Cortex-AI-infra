"""Integration test running real Crawl4AI + FastAPI POST /api/v1/crawl against a local HTTP fixture server."""

from __future__ import annotations

import importlib.util
import os
import threading
from contextlib import asynccontextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Iterator

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.core.errors import ServiceError
from app.repositories.cache import build_cache_service
from app.schemas.crawl import CrawlRequest, CrawlResponse
from app.services.crawl_service import CrawlService

FIXTURE_HTML = """<!doctype html>
<html lang="en">
  <head>
    <title>FitLab Courses</title>
    <meta name="description" content="Structured fitness programs." />
    <script type="application/ld+json">
      {
        "@context": "https://schema.org",
        "@type": "Course",
        "name": "Beginner Strength Foundations",
        "description": "8-week progressive strength course for beginners.",
        "offers": {"@type": "Offer", "price": "49.00", "priceCurrency": "USD"}
      }
    </script>
  </head>
  <body>
    <main>
      <h1>FitLab Courses</h1>
      <p>Progressive training plans designed by certified coaches for home and gym workouts.</p>
    </main>
  </body>
</html>
"""


class _LocalFixtureHandler(BaseHTTPRequestHandler):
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
            self._send(200, "text/plain", "User-agent: *\nAllow: /\n")
        elif path == "/courses":
            self._send(200, "text/html; charset=utf-8", FIXTURE_HTML)
        else:
            self._send(
                404,
                "text/html; charset=utf-8",
                "<html><head><title>404 Not Found</title></head><body>404</body></html>",
            )


@pytest.fixture(scope="module")
def fixture_server_url() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _LocalFixtureHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.skipif(
    importlib.util.find_spec("crawl4ai") is None,
    reason="crawl4ai is not installed in the current virtual environment",
)
@pytest.mark.asyncio
async def test_crawl_api_with_real_crawl4ai_browser(fixture_server_url: str) -> None:
    os.environ["CRAWL4_AI_BASE_DIRECTORY"] = "/tmp/cortex-crawl4ai-test"

    cache = build_cache_service(enabled=False, redis_url="")
    crawl_service = CrawlService(
        cache=cache,
        allow_private_networks=True,  # Localhost fixture server only
        crawler_base_dir="/tmp/cortex-crawl4ai-test",
    )

    @asynccontextmanager
    async def _lifespan(app: FastAPI):
        await crawl_service.startup(init_browser=True)
        try:
            yield
        finally:
            await crawl_service.shutdown()

    app = FastAPI(lifespan=_lifespan)

    @app.exception_handler(ServiceError)
    async def _err(request: Request, exc: ServiceError):
        return JSONResponse(
            status_code=exc.status,
            content={"detail": exc.message, "error": {"code": exc.code, "message": exc.message, "details": exc.details}},
        )

    @app.post("/api/v1/crawl", response_model=CrawlResponse)
    async def _crawl(body: CrawlRequest) -> CrawlResponse:
        res = await crawl_service.crawl(
            url=body.url,
            options=body.options.model_dump(exclude_none=True),
            tenant_scope=body.website_id,
        )
        return CrawlResponse(**res)

    async with _lifespan(app):
        assert crawl_service.browser_started is True

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/api/v1/crawl",
                json={
                    "url": f"{fixture_server_url}/courses",
                    "options": {
                        "capture_network_requests": True,
                        "scan_full_page": False,
                        "force_refresh": False,
                    },
                },
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["success"] is True
            assert body["status_code"] == 200
            entities = body["data"]["extracted_entities"]
            assert len(entities) == 1
            assert entities[0]["name"] == "Beginner Strength Foundations"
            assert entities[0]["price"]["amount"] == 49.0

            # 404 fixture -> HTTP 502 crawl_http_error
            resp_404 = await client.post(
                "/api/v1/crawl",
                json={"url": f"{fixture_server_url}/not-found"},
            )
            assert resp_404.status_code == 502
            assert resp_404.json()["error"]["code"] == "crawl_http_error"

    assert crawl_service.browser_started is False
