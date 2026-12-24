"""Unit tests for FastAPI v1 endpoints, health/readiness probes, validation, and error envelopes."""

from __future__ import annotations

import socket

import httpx
import pytest

from tests.conftest import FakeRedisClient, StubIntentModel, StubLLMFallback, StubSemanticMatcher, build_test_app
from tests.unit.test_crawl_service import FakeCrawlerPipeline
from intent_classification import IntentClassifierConfig, IntentClassifierPipeline


@pytest.mark.asyncio
async def test_intent_endpoint_valid_and_invalid_requests() -> None:
    fake_redis = FakeRedisClient()
    app, _ = build_test_app(
        crawl_pipeline_factory=lambda cfg: FakeCrawlerPipeline(),
        fake_redis=fake_redis,
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Valid classification
        resp = await client.post(
            "/api/v1/intent/classify",
            json={"text": "Can you recommend affordable running shoes?", "context": None},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["intent"] == "recommendation system"
        assert body["canonical_intent"] == "recommendation"
        assert body["model_version"] == "intent-v1"
        assert body["fallback_used"] is False
        assert body["cached"] is False

        # Second identical call hits Redis cache
        resp2 = await client.post(
            "/api/v1/intent/classify",
            json={"text": "Can you recommend affordable running shoes?", "context": None},
        )
        assert resp2.status_code == 200
        assert resp2.json()["cached"] is True

        # Empty / whitespace text -> 422
        bad_empty = await client.post("/api/v1/intent/classify", json={"text": "   "})
        assert bad_empty.status_code == 422
        assert bad_empty.json()["error"]["code"] == "validation_error"

        # Invalid context type -> 422
        bad_ctx = await client.post("/api/v1/intent/classify", json={"text": "hello", "context": "invalid"})
        assert bad_ctx.status_code == 422


@pytest.mark.asyncio
async def test_crawl_endpoint_success_and_ssrf_block(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_getaddrinfo(host, port, type=0):  # noqa: A002
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)

    fake_redis = FakeRedisClient()
    app, _ = build_test_app(
        crawl_pipeline_factory=lambda cfg: FakeCrawlerPipeline(),
        fake_redis=fake_redis,
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/crawl",
            json={
                "url": "https://example.com/products",
                "options": {
                    "capture_network_requests": True,
                    "scan_full_page": True,
                    "force_refresh": False,
                },
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["success"] is True
        assert data["status_code"] == 200
        assert data["metadata"]["cached"] is False
        assert len(data["data"]["extracted_entities"]) == 1

        # Blocked SSRF URL -> 403
        ssrf = await client.post("/api/v1/crawl", json={"url": "http://169.254.169.254/latest/meta-data/"})
        assert ssrf.status_code == 403
        assert ssrf.json()["error"]["code"] == "blocked_url"


@pytest.mark.asyncio
async def test_ai_process_endpoint_and_health_readiness_with_redis_down() -> None:
    fake_redis = FakeRedisClient(fail_all=True)
    app, container = build_test_app(
        crawl_pipeline_factory=lambda cfg: FakeCrawlerPipeline(),
        fake_redis=fake_redis,
    )
    await container.crawl_service.startup()

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Liveness always 200
        live = await client.get("/health/live")
        assert live.status_code == 200
        assert live.json()["status"] == "alive"

        # Readiness stays 200 (status=degraded) even when optional Redis is unreachable!
        ready = await client.get("/health/ready")
        assert ready.status_code == 200
        ready_body = ready.json()
        assert ready_body["ready"] is True
        assert ready_body["status"] == "degraded"
        assert ready_body["components"]["redis_cache"]["status"] == "degraded"
        assert ready_body["components"]["intent_model"]["status"] == "ok"
        assert ready_body["components"]["web_crawler"]["status"] == "ok"

        # Ingest products and verify unified recommendation + agentic not_implemented flow
        ingest_resp = await client.post(
            "/api/v1/recommendations/ingest",
            json={
                "website_id": "fitlab",
                "data": [
                    {
                        "entity_type": "course",
                        "name": "Beginner Fitness Foundations",
                        "description": "Starter strength and cardio course for beginners.",
                        "category": "Fitness",
                        "level": "Beginner",
                        "price": {"amount": 49, "currency": "USD"},
                    }
                ],
            },
        )
        assert ingest_resp.status_code == 200
        assert ingest_resp.json()["entities_ingested"] == 1

        # Unified orchestration routes recommendation -> RecommendationService (even while Redis is down)
        ai_resp = await client.post(
            "/api/v1/ai/process",
            json={
                "message": "Can you recommend a beginner fitness course?",
                "website_id": "fitlab",
                "website_url": None,
                "context": None,
            },
        )
        assert ai_resp.status_code == 200
        ai_body = ai_resp.json()
        assert ai_body["status"] == "completed"
        assert ai_body["intent"]["intent"] == "recommendation system"
        assert ai_body["pipeline"]["implemented"] is True
        assert ai_body["pipeline"]["pipeline"] == "recommendation_pipeline"
        assert ai_body["pipeline"]["data"]["recommendations"][0]["name"] == "Beginner Fitness Foundations"

        # Agentic remains explicitly not_implemented
        agent_resp = await client.post(
            "/api/v1/ai/process",
            json={"message": "Please cancel order #99123 right away"},
        )
        assert agent_resp.status_code == 200
        agent_body = agent_resp.json()
        assert agent_body["status"] == "not_implemented"
        assert agent_body["pipeline"]["implemented"] is False
        assert agent_body["pipeline"]["pipeline"] == "agentic_pipeline"


@pytest.mark.asyncio
async def test_readiness_returns_503_when_intent_model_unavailable() -> None:
    model = StubIntentModel(fail_on_load=True)
    sem = StubSemanticMatcher()
    llm = StubLLMFallback(configured=False)
    pipeline = IntentClassifierPipeline(IntentClassifierConfig(), model=model, semantic_matcher=sem, llm_fallback=llm)
    app, container = build_test_app(
        intent_pipeline=pipeline,
        crawl_pipeline_factory=lambda cfg: FakeCrawlerPipeline(),
        preload_intent=False,
    )
    await container.crawl_service.startup()

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        ready = await client.get("/health/ready")
        assert ready.status_code == 503
        body = ready.json()
        assert body["ready"] is False
        assert body["components"]["intent_model"]["status"] == "unavailable"
        assert body["components"]["llm_fallback"]["status"] == "unconfigured"
