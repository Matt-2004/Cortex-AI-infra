"""Unit tests for unified AIService orchestration:
  - Intent classification always runs first
  - Policy question -> PolicyRAGPipelineHandler
  - Recommendation -> RecommendationPipelineHandler (retrieves relevant products)
  - Agentic -> UnsupportedPipelineHandler (`not_implemented`)
  - Web crawling only executes when explicitly requested (`crawl=True`)
"""

from __future__ import annotations

import json
import socket
from uuid import uuid4

import pytest

from app.repositories.cache import build_cache_service
from app.schemas.ai import AIProcessRequest
from app.services.ai_service import (
    AIService,
    PolicyRAGPipelineHandler,
    RecommendationPipelineHandler,
    UnsupportedPipelineHandler,
)
from app.services.crawl_service import CrawlService
from app.services.intent_service import IntentService
from app.services.recommendation_service import RecommendationService
from intent_classification import IntentClassifierConfig, IntentClassifierPipeline
from tests.conftest import FakeRedisClient, StubIntentModel, StubLLMFallback, StubSemanticMatcher
from tests.unit.test_crawl_service import FakeCrawlerPipeline
from web_crawl.recommendation.config import EmbeddingConfig, RecommendationConfig, RerankerConfig
from web_crawl.recommendation.pipeline import RecommendationPipeline

SAMPLE_PRODUCTS = [
    {
        "entity_type": "product",
        "name": "TrailMax Running Shoes",
        "description": "Lightweight cushioned running shoes built for daily road and trail training.",
        "category": "Footwear",
        "price": {"amount": 89, "currency": "USD"},
        "rating": 4.8,
        "review_count": 210,
    },
    {
        "entity_type": "product",
        "name": "Pro Carbon Racing Shoes",
        "description": "Competition marathon running shoes with carbon plate.",
        "category": "Footwear",
        "price": {"amount": 240, "currency": "USD"},
        "rating": 4.9,
        "review_count": 95,
    },
    {
        "entity_type": "course",
        "name": "Beginner Bodyweight Fitness Course",
        "description": "8-week beginner strength and mobility program for home workouts.",
        "category": "Fitness",
        "level": "Beginner",
        "price": {"amount": 49, "currency": "USD"},
        "rating": 4.7,
    },
]


def _make_rec_service(cache=None) -> RecommendationService:
    rec_cfg = RecommendationConfig(
        embedding=EmbeddingConfig(backend="hash", cache_path=None),
        reranker=RerankerConfig(backend="lexical"),
    )
    return RecommendationService(
        pipeline=RecommendationPipeline(rec_cfg),
        rec_config=rec_cfg,
        cache=cache,
        bootstrap_data_path=None,
    )


@pytest.mark.asyncio
async def test_ai_service_routes_policy_recommendation_and_leaves_agentic_not_implemented() -> None:
    crawl_counter = {"calls": 0}
    fake_redis = FakeRedisClient()
    cache = build_cache_service(redis_client=fake_redis, environment="test", jitter_ratio=0.0)

    model = StubIntentModel()
    sem = StubSemanticMatcher()
    llm = StubLLMFallback()
    pipeline = IntentClassifierPipeline(IntentClassifierConfig(), model=model, semantic_matcher=sem, llm_fallback=llm)
    pipeline.load()

    intent_service = IntentService(pipeline=pipeline, cache=cache)
    crawl_service = CrawlService(
        cache=cache,
        pipeline_factory=lambda cfg: FakeCrawlerPipeline(counter=crawl_counter),
        shared_crawler=object(),
    )
    rec_service = _make_rec_service(cache=cache)
    await rec_service.ingest(SAMPLE_PRODUCTS, website_id="fitlab")

    async def fake_answer_stream(org_id, question, top_k, history, session_id=None):
        yield f"event: sources\ndata: {json.dumps([{'n': 1, 'title': 'Return Policy'}])}\n\n"
        yield f"event: token\ndata: {json.dumps({'text': 'You can return items within 30 days.'})}\n\n"
        yield "event: done\ndata: {}\n\n"

    ai_service = AIService(
        intent_service=intent_service,
        crawl_service=crawl_service,
        recommendation_service=rec_service,
        handlers={
            "policy": PolicyRAGPipelineHandler(stream_fn=fake_answer_stream),
            "recommendation": RecommendationPipelineHandler(rec_service),
            "agentic": UnsupportedPipelineHandler(name="agentic_pipeline", canonical_intent="agentic"),
        },
    )

    # 1. Policy question WITH organization_id -> real Policy RAG handler
    org_id = uuid4()
    res_policy = await ai_service.process(
        AIProcessRequest(
            message="What is your return policy?",
            organization_id=org_id,
            website_id="fitlab",
        )
    )
    assert res_policy["status"] == "completed"
    assert res_policy["intent"]["intent"] == "policy questions"
    assert res_policy["pipeline"]["pipeline"] == "policy_rag_pipeline"
    assert res_policy["pipeline"]["data"]["answer"] == "You can return items within 30 days."
    assert res_policy["crawl"] is None
    assert crawl_counter["calls"] == 0

    # 2. Policy question WITHOUT organization_id -> context_required
    res_no_org = await ai_service.process(AIProcessRequest(message="What is your return policy?"))
    assert res_no_org["status"] == "context_required"
    assert res_no_org["pipeline"]["data"] is None

    # 3. Recommendation question -> retrieves relevant products from RecommendationService!
    res_rec = await ai_service.process(
        AIProcessRequest(
            message="Can you recommend running shoes under $150?",
            website_id="fitlab",
            website_url="https://example.com/products",
        )
    )
    assert res_rec["status"] == "completed"
    assert res_rec["intent"]["intent"] == "recommendation system"
    assert res_rec["pipeline"]["implemented"] is True
    assert res_rec["pipeline"]["pipeline"] == "recommendation_pipeline"
    recs = res_rec["pipeline"]["data"]["recommendations"]
    assert len(recs) >= 1
    assert recs[0]["name"] == "TrailMax Running Shoes"
    assert res_rec["pipeline"]["data"]["cached"] is False
    assert res_rec["crawl"] is None
    assert crawl_counter["calls"] == 0  # MUST NOT auto-crawl on user chat messages!

    # Repeated recommendation query hits Redis cache
    res_rec2 = await ai_service.process(
        AIProcessRequest(
            message="Can you recommend running shoes under $150?",
            website_id="fitlab",
        )
    )
    assert res_rec2["pipeline"]["data"]["cached"] is True

    # 4. Agentic -> explicitly not_implemented
    res_agent = await ai_service.process(
        AIProcessRequest(message="Please cancel order #12345 right away")
    )
    assert res_agent["status"] == "not_implemented"
    assert res_agent["intent"]["intent"] == "agent"
    assert res_agent["pipeline"]["implemented"] is False
    assert res_agent["pipeline"]["pipeline"] == "agentic_pipeline"


@pytest.mark.asyncio
async def test_ai_service_explicit_crawl_indexes_products_for_recommendation(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_getaddrinfo(host, port, type=0):  # noqa: A002
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)

    crawl_counter = {"calls": 0}
    model = StubIntentModel()
    sem = StubSemanticMatcher()
    pipeline = IntentClassifierPipeline(IntentClassifierConfig(), model=model, semantic_matcher=sem)
    pipeline.load()

    rec_service = _make_rec_service()
    ai_service = AIService(
        intent_service=IntentService(pipeline=pipeline),
        crawl_service=CrawlService(
            pipeline_factory=lambda cfg: FakeCrawlerPipeline(counter=crawl_counter),
            shared_crawler=object(),
        ),
        recommendation_service=rec_service,
    )

    res = await ai_service.process(
        AIProcessRequest(
            message="Can you recommend trail runner shoes?",
            website_id="fitlab",
            website_url="https://example.com/products",
            crawl=True,
        )
    )
    assert crawl_counter["calls"] == 1
    assert res["crawl"] is not None and res["crawl"]["success"] is True
    assert res["status"] == "completed"
    # The crawled entity ("Trail Runner") was ingested and immediately recommended!
    recs = res["pipeline"]["data"]["recommendations"]
    assert any(r["name"] == "Trail Runner" for r in recs)
