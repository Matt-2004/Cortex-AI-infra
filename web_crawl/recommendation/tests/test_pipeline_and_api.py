"""Integration tests for RecommendationPipeline, tenant isolation, intent routing, and FastAPI endpoints."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from web_crawl.recommendation.api import create_app
from web_crawl.recommendation.config import EmbeddingConfig, RecommendationConfig, RerankerConfig
from web_crawl.recommendation.intent_integration import IntentDispatcher, classify_intent
from web_crawl.recommendation.pipeline import RecommendationPipeline
from web_crawl.recommendation.schemas.query import IntentType


def _make_test_pipeline(tmp_path: Path) -> RecommendationPipeline:
    cfg = RecommendationConfig(
        embedding=EmbeddingConfig(backend="hash", cache_path=tmp_path / "api_emb.sqlite"),
        reranker=RerankerConfig(backend="lexical"),
    )
    return RecommendationPipeline(config=cfg)


@pytest.mark.asyncio
async def test_strict_tenant_isolation_and_empty_constraint_relaxation(tmp_path: Path) -> None:
    pipeline = _make_test_pipeline(tmp_path)
    pipeline.ingest(
        {
            "courses": [
                {
                    "id": "f1",
                    "title": "Barbell Strength Blueprint",
                    "description": "Beginner barbell strength training.",
                    "price": 75,
                    "currency": "USD",
                    "level": "Beginner",
                }
            ]
        },
        website_id="fitlab",
    )
    pipeline.ingest(
        {
            "courses": [
                {
                    "id": "o1",
                    "title": "Budget Strength Course",
                    "description": "Cheap beginner strength training.",
                    "price": 10,
                    "currency": "USD",
                    "level": "Beginner",
                }
            ]
        },
        website_id="other_site",
    )

    # Strict budget $20 on fitlab MUST return empty (never leak other_site, never silently relax $75!)
    resp = await pipeline.recommend("Recommend a beginner strength course under $20", website_id="fitlab")
    assert resp.recommendations == []
    assert resp.constraints_relaxed is False
    assert resp.total_after_hard_filters == 0
    assert len(resp.suggested_relaxations) >= 1

    # Same query on other_site returns Budget Strength Course
    resp_other = await pipeline.recommend("Recommend a beginner strength course under $20", website_id="other_site")
    assert len(resp_other.recommendations) == 1
    assert resp_other.recommendations[0].website_id == "other_site"


@pytest.mark.asyncio
async def test_three_intent_dispatcher_preserves_policy_and_agentic_pipelines(tmp_path: Path) -> None:
    pipeline = _make_test_pipeline(tmp_path)
    pipeline.ingest(
        {
            "courses": [
                {
                    "id": "c1",
                    "title": "Morning Yoga Flow",
                    "description": "Gentle beginner yoga practice.",
                    "price": 49,
                    "currency": "USD",
                }
            ]
        },
        website_id="fitlab",
    )

    policy_calls: list[str] = []
    agentic_calls: list[str] = []

    def policy_handler(query: str, ctx: dict) -> dict:
        policy_calls.append(query)
        return {"answer": "30-day refund policy applies."}

    async def agentic_handler(query: str, ctx: dict) -> dict:
        agentic_calls.append(query)
        return {"action": "booking_started"}

    dispatcher = IntentDispatcher(
        pipeline,
        policy_handler=policy_handler,
        agentic_handler=agentic_handler,
    )

    assert classify_intent("What is your refund policy?") == IntentType.POLICY
    assert classify_intent("Recommend a yoga course under $60") == IntentType.RECOMMENDATION
    assert classify_intent("Book a hotel room for tomorrow") == IntentType.AGENTIC

    r_pol = await dispatcher.route("What is your refund policy?", website_id="fitlab")
    assert r_pol.pipeline_used == "policy"
    assert policy_calls == ["What is your refund policy?"]

    r_act = await dispatcher.route("Enroll me in the yoga course", website_id="fitlab")
    assert r_act.pipeline_used == "agentic"
    assert len(agentic_calls) == 1

    r_rec = await dispatcher.route("Recommend a yoga course under $60", website_id="fitlab")
    assert r_rec.pipeline_used == "recommendation"
    assert len(r_rec.payload["recommendations"]) == 1
    assert r_rec.payload["recommendations"][0]["name"] == "Morning Yoga Flow"


def test_fastapi_endpoints_end_to_end(tmp_path: Path) -> None:
    pipeline = _make_test_pipeline(tmp_path)
    app = create_app(pipeline=pipeline)
    client = TestClient(app)

    assert client.get("/health").status_code == 200

    ingest_resp = client.post(
        "/recommendations/ingest",
        json={
            "website_id": "demo_shop",
            "source_url": "https://demo-shop.example.com/products",
            "data": {
                "products": [
                    {
                        "id": "p1",
                        "name": "Noise Cancelling Headphones",
                        "description": "Wireless over-ear headphones with 40h battery life.",
                        "price": 199,
                        "currency": "USD",
                        "category": "Audio",
                        "rating": 4.7,
                        "in_stock": True,
                    },
                    {
                        "id": "p2",
                        "name": "USB-C Braided Cable",
                        "description": "Durable 2m fast charging cable.",
                        "price": 15,
                        "currency": "USD",
                        "category": "Accessories",
                        "rating": 4.4,
                        "in_stock": True,
                    },
                ]
            },
        },
    )
    assert ingest_resp.status_code == 200
    assert ingest_resp.json()["entities_ingested"] == 2

    rec_resp = client.post(
        "/recommendations/query",
        json={
            "query": "Recommend wireless headphones under $250",
            "website_id": "demo_shop",
            "top_k": 3,
        },
    )
    assert rec_resp.status_code == 200
    rec_body = rec_resp.json()
    assert len(rec_body["recommendations"]) >= 1
    assert rec_body["recommendations"][0]["name"] == "Noise Cancelling Headphones"

    entity_id = rec_body["recommendations"][0]["entity_id"]
    fb_resp = client.post(
        "/recommendations/feedback",
        json={
            "website_id": "demo_shop",
            "query": "Recommend wireless headphones under $250",
            "entity_id": entity_id,
            "feedback_type": "thumbs_up",
            "rank_position": 1,
        },
    )
    assert fb_resp.status_code == 200
    assert fb_resp.json()["event_id"].startswith("fb_")

    schemas_resp = client.get("/recommendations/schemas")
    assert schemas_resp.status_code == 200
    assert "product" in schemas_resp.json()["entity_types"]

    reindex_resp = client.post("/recommendations/index/reindex", json={"website_id": "demo_shop"})
    assert reindex_resp.status_code == 200
    assert reindex_resp.json()["entities"] == 2

    del_resp = client.delete(f"/recommendations/entities/{entity_id}", params={"website_id": "demo_shop"})
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] is True
