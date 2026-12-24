"""Integration tests for FastAPI lifespan startup, shutdown, and optional real TensorFlow inference."""

from __future__ import annotations

import importlib.util

import httpx
import pytest

from app.core import config
from app.lifespan import lifespan
from intent_classification import IntentClassifierConfig, IntentClassifierPipeline
from tests.conftest import FakeRedisClient, StubIntentModel, StubLLMFallback, StubSemanticMatcher, build_test_app
from tests.unit.test_crawl_service import FakeCrawlerPipeline


@pytest.mark.asyncio
async def test_fastapi_lifespan_initializes_and_releases_resources(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "INGESTION_WORKER", "off")
    monkeypatch.setattr(config, "INTENT_INIT_ON_STARTUP", True)

    model = StubIntentModel()
    sem = StubSemanticMatcher()
    llm = StubLLMFallback()
    pipeline = IntentClassifierPipeline(IntentClassifierConfig(), model=model, semantic_matcher=sem, llm_fallback=llm)
    fake_redis = FakeRedisClient()

    app, container = build_test_app(
        intent_pipeline=pipeline,
        crawl_pipeline_factory=lambda cfg: FakeCrawlerPipeline(),
        fake_redis=fake_redis,
        preload_intent=False,
    )

    assert model.is_loaded is False

    async with lifespan(app):
        assert model.is_loaded is True
        assert model.load_calls == 1
        assert container.cache.is_connected is True

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            ready = await client.get("/health/ready")
            assert ready.status_code == 200
            assert ready.json()["ready"] is True

            # Calling classify multiple times never reloads the model
            for _ in range(3):
                r = await client.post("/api/v1/intent/classify", json={"text": "refund policy?"})
                assert r.status_code == 200
            assert model.load_calls == 1

    # Shutdown cleanly unloads model & closes Redis
    assert model.unloaded is True
    assert sem.closed is True
    assert fake_redis.closed is True


@pytest.mark.skipif(
    importlib.util.find_spec("tensorflow") is None,
    reason="TensorFlow is not installed in the current virtual environment",
)
@pytest.mark.asyncio
async def test_real_trained_keras_model_inference() -> None:
    """Runs actual inference against Intent_classifier/intent_classifier.keras when TensorFlow is installed."""
    cfg = IntentClassifierConfig(
        device="cpu",
        voyage_api_key=None,  # Uses local penultimate dense fallback so test stays offline & deterministic
        llm_fallback_enabled=False,
    )
    pipeline = IntentClassifierPipeline(cfg)
    pipeline.load()
    try:
        assert pipeline.labels == ["policy questions", "recommendation system", "agent"]

        rec = pipeline.classify("Can you recommend noise-canceling headphones under $150?")
        assert rec["intent"] == "recommendation system"
        assert rec["confidence"] >= 0.85

        pol = pipeline.classify("What is your return policy for opened electronics?")
        assert pol["intent"] == "policy questions"

        act = pipeline.classify("Please cancel order #48219 immediately")
        assert act["intent"] == "agent"
    finally:
        pipeline.close()
