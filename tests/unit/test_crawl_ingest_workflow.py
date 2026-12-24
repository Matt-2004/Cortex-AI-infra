"""End-to-end test for no-Playwright URL -> HTTP Crawl -> Embed -> Store -> Retrieve workflow."""

from __future__ import annotations

import socket
from uuid import uuid4

import httpx
import pytest

from app.core import config
from app.services.documents import local_storage
from tests.conftest import FakeRedisClient, build_test_app
from web_crawl import HttpFallbackCrawler

STOREFRONT_HTML = """<!doctype html>
<html lang="en">
  <head>
    <title>FitLab Gear & Policies</title>
    <meta name="description" content="Running shoes, fitness gear, and store return policy." />
    <script type="application/ld+json">
      [
        {
          "@context": "https://schema.org",
          "@type": "Product",
          "name": "TrailMax Running Shoes",
          "url": "https://fitlab.example.com/products/trailmax",
          "description": "Cushioned trail and road running shoes for daily training.",
          "category": "Footwear",
          "offers": {"@type": "Offer", "price": "89.00", "priceCurrency": "USD"}
        },
        {
          "@context": "https://schema.org",
          "@type": "Product",
          "name": "AeroLite Carbon Marathon Shoes",
          "url": "https://fitlab.example.com/products/aerolite",
          "description": "Elite carbon-plated racing shoes for marathon competition.",
          "category": "Footwear",
          "offers": {"@type": "Offer", "price": "240.00", "priceCurrency": "USD"}
        }
      ]
    </script>
  </head>
  <body>
    <main>
      <h1>FitLab Store & Return Policy</h1>
      <p>All unworn shoes and apparel may be returned within 30 calendar days for a full refund to your original card.</p>
      <p>Free return shipping is provided for defective items or size exchanges.</p>
    </main>
  </body>
</html>
"""


@pytest.mark.asyncio
async def test_no_playwright_url_crawl_embed_and_retrieve_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_getaddrinfo(host, port, type=0):  # noqa: A002
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    monkeypatch.setattr(config, "LOCAL_STORAGE_ENABLED", True)
    captured_policy_docs: list[dict] = []

    async def fake_upload_and_index(**kwargs):
        captured_policy_docs.append(kwargs)
        return {
            "document_id": kwargs["document_id"],
            "organization_id": kwargs["organization_id"],
            "title": kwargs["file_name"],
            "file_name": kwargs["file_name"],
            "content_type": kwargs["uploaded_content_type"],
            "size_bytes": len(kwargs["data"]),
            "chunks": 2,
            "storage": "local_pgvector",
        }

    monkeypatch.setattr(local_storage, "upload_and_index", fake_upload_and_index)

    def _mock_site(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nAllow: /\n")
        if request.url.path == "/store":
            return httpx.Response(
                200,
                text=STOREFRONT_HTML,
                headers={"Content-Type": "text/html; charset=utf-8"},
            )
        return httpx.Response(404, text="<html><head><title>404</title></head><body>404</body></html>")

    http_crawler = HttpFallbackCrawler(
        transport=httpx.MockTransport(_mock_site),
        allow_private_networks=False,
    )
    await http_crawler.start()

    fake_redis = FakeRedisClient()
    app, container = build_test_app(
        crawl_pipeline_factory=None,
        fake_redis=fake_redis,
        allow_private_networks=False,
    )
    # Inject the real HttpFallbackCrawler (no Playwright) with MockTransport
    container.crawl_service._shared_crawler = http_crawler
    container.crawl_service._crawler_engine = "httpx"
    container.crawl_service._crawler_available = True

    org_id = str(uuid4())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        ready = await client.get("/health/ready")
        assert ready.status_code == 200
        assert ready.json()["components"]["web_crawler"]["status"] == "ok"
        assert ready.json()["components"]["web_crawler"]["details"]["engine"] == "httpx"

        # 1. Pass URL -> Crawl (no Playwright) -> Embed -> Store products + local policy chunks
        ingest_resp = await client.post(
            "/api/v1/crawl/ingest",
            json={
                "url": "https://fitlab.example.com/store",
                "website_id": "fitlab",
                "organizationId": org_id,
                "index_products": True,
                "index_policy": True,
                "options": {"respect_robots_txt": False},
            },
        )
        assert ingest_resp.status_code == 200
        ingest_body = ingest_resp.json()
        assert ingest_body["success"] is True
        assert ingest_body["products_indexed"]["entities_ingested"] == 2
        assert ingest_body["policy_indexed"]["indexed"] is True
        assert ingest_body["policy_indexed"]["chunks"] == 2
        assert len(captured_policy_docs) == 1
        assert b"30 calendar days" in captured_policy_docs[0]["data"]

        # 2. Query recommendation -> Intent -> retrieves embedded TrailMax Running Shoes under $150!
        rec_resp = await client.post(
            "/api/v1/ai/process",
            json={
                "message": "Can you recommend running shoes under $150?",
                "website_id": "fitlab",
            },
        )
        assert rec_resp.status_code == 200
        rec_body = rec_resp.json()
        assert rec_body["status"] == "completed"
        assert rec_body["intent"]["canonical_intent"] == "recommendation"
        recs = rec_body["pipeline"]["data"]["recommendations"]
        assert len(recs) == 1
        assert recs[0]["name"] == "TrailMax Running Shoes"
        assert recs[0]["price"]["amount"] == 89.0

        # 3. Agentic query -> still explicitly not_implemented
        agent_resp = await client.post(
            "/api/v1/ai/process",
            json={"message": "Please cancel order #55123 right away"},
        )
        assert agent_resp.status_code == 200
        assert agent_resp.json()["status"] == "not_implemented"
        assert agent_resp.json()["pipeline"]["implemented"] is False

    await http_crawler.close()
