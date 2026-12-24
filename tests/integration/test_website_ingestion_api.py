"""Integration tests for Universal Website Ingestion FastAPI endpoints,
intent-routed retrieval, incremental refresh, cancellation, SSRF protection,
strict tenant isolation, and worker restart recovery.
"""

from __future__ import annotations

import asyncio

import httpx
import pytest

from intent_classification import IntentClassifierConfig, IntentClassifierPipeline
from tests.conftest import (
    FakeRedisClient,
    StubIntentModel,
    StubLLMFallback,
    StubSemanticMatcher,
    build_test_app,
)
from tests.fixtures.websites import build_ecommerce_fixture
from web_crawl.crawler import HttpFallbackCrawler
from website_ingestion import IngestionJobRecord, IngestionOptions, JobStatus


def _build_routing_intent_pipeline() -> IntentClassifierPipeline:
    probs = {
        "return": [0.95, 0.03, 0.02],
        "refund": [0.95, 0.03, 0.02],
        "shipping": [0.94, 0.03, 0.03],
        "recommend": [0.02, 0.96, 0.02],
        "shoes": [0.02, 0.96, 0.02],
        "cancel": [0.02, 0.02, 0.96],
    }
    pipe = IntentClassifierPipeline(
        IntentClassifierConfig(confidence_threshold=0.80, model_version="intent-v1"),
        model=StubIntentModel(probs_by_substring=probs),
        semantic_matcher=StubSemanticMatcher(probs_by_substring=probs),
        llm_fallback=StubLLMFallback(),
    )
    pipe.load()
    return pipe


@pytest.mark.asyncio
async def test_universal_website_ingest_api_and_intent_routed_retrieval() -> None:
    fx = build_ecommerce_fixture()
    crawler = HttpFallbackCrawler(
        allow_private_networks=False,
        resolve_dns=False,
        transport=fx.build_transport(),
    )
    await crawler.start()
    fake_redis = FakeRedisClient()

    app, container = build_test_app(
        intent_pipeline=_build_routing_intent_pipeline(),
        website_crawler=crawler,
        fake_redis=fake_redis,
        allow_private_networks=False,
        resolve_dns=False,
    )

    transport = httpx.ASGITransport(app=app)
    headers_a = {"X-Tenant-Id": "tenant-alpha"}
    headers_b = {"X-Tenant-Id": "tenant-beta"}

    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. URL-only website onboarding -> HTTP 202
            ingest_resp = await client.post(
                "/api/v1/websites/ingest",
                json={"url": "https://gearpeak.demo.test", "options": {"rate_limit_delay_s": 0.0}},
                headers=headers_a,
            )
            assert ingest_resp.status_code == 202, ingest_resp.text
            accepted = ingest_resp.json()
            website_id = accepted["website_id"]
            job_id = accepted["job_id"]
            assert website_id.startswith("gearpeak-demo-test-")
            assert accepted["status"] == "pending"

            # Wait for background job completion
            done_job = await container.website_ingestion_service.wait_for_job(job_id, timeout_s=15.0)
            assert done_job is not None
            assert done_job.status == JobStatus.READY

            # 2. Check job endpoint
            job_resp = await client.get(f"/api/v1/jobs/{job_id}", headers=headers_a)
            assert job_resp.status_code == 200
            job_body = job_resp.json()
            assert job_body["status"] == "ready"
            assert job_body["statistics"]["pages_crawled"] >= 6
            assert job_body["statistics"]["entities_indexed"] >= 3
            assert job_body["statistics"]["chunks_indexed"] >= 2

            # 3. Check website status & capability readiness
            status_resp = await client.get(f"/api/v1/websites/{website_id}/status", headers=headers_a)
            assert status_resp.status_code == 200
            status_body = status_resp.json()
            assert status_body["status"] == "ready"
            assert status_body["capabilities"]["recommendation"]["ready"] is True
            assert status_body["capabilities"]["policy_question"]["ready"] is True
            assert status_body["capabilities"]["agentic"]["ready"] is False

            # 4. Inspect full website record, entities, and documents+chunks
            site_resp = await client.get(f"/api/v1/websites/{website_id}", headers=headers_a)
            assert site_resp.status_code == 200
            assert site_resp.json()["domain"] == "gearpeak.demo.test"

            ent_resp = await client.get(f"/api/v1/websites/{website_id}/entities", headers=headers_a)
            assert ent_resp.status_code == 200
            ent_names = {e["name"] for e in ent_resp.json()["entities"]}
            assert "TrailMax Running Shoes" in ent_names
            assert "SummitPack 35L Hiking Backpack" in ent_names

            doc_resp = await client.get(
                f"/api/v1/websites/{website_id}/documents?include_chunks=true",
                headers=headers_a,
            )
            assert doc_resp.status_code == 200
            doc_body = doc_resp.json()
            assert doc_body["count"] >= 2
            assert doc_body["chunks_count"] >= 2

            # 5. Intent-routed AI orchestration: Policy Question -> Website RAG
            policy_resp = await client.post(
                "/api/v1/ai/process",
                json={"message": "What is your return and refund window?", "website_id": website_id},
                headers=headers_a,
            )
            assert policy_resp.status_code == 200, policy_resp.text
            policy_body = policy_resp.json()
            assert policy_body["intent"]["canonical_intent"] == "policy"
            assert policy_body["status"] == "completed"
            assert policy_body["pipeline"]["pipeline"] == "policy_rag_pipeline"
            assert "30 days" in policy_body["pipeline"]["data"]["answer"]
            source_urls = {s["source_url"] for s in policy_body["pipeline"]["data"]["sources"]}
            assert "https://gearpeak.demo.test/policies/returns" in source_urls

            # 6. Intent-routed AI orchestration: Recommendation -> Entity Index
            rec_resp = await client.post(
                "/api/v1/ai/process",
                json={"message": "Recommend trail running shoes under $150", "website_id": website_id},
                headers=headers_a,
            )
            assert rec_resp.status_code == 200, rec_resp.text
            rec_body = rec_resp.json()
            assert rec_body["intent"]["canonical_intent"] == "recommendation"
            assert rec_body["status"] == "completed"
            assert rec_body["pipeline"]["pipeline"] == "recommendation_pipeline"
            returned_names = [r["name"] for r in rec_body["pipeline"]["data"]["recommendations"]]
            assert "TrailMax Running Shoes" in returned_names

            # 7. Intent-routed AI orchestration: Agentic -> Explicitly not_implemented
            ag_resp = await client.post(
                "/api/v1/ai/process",
                json={"message": "Cancel order #999 right now", "website_id": website_id},
                headers=headers_a,
            )
            assert ag_resp.status_code == 200
            ag_body = ag_resp.json()
            assert ag_body["intent"]["canonical_intent"] == "agentic"
            assert ag_body["status"] == "not_implemented"
            assert ag_body["pipeline"]["implemented"] is False

            # 8. Incremental refresh endpoint -> HTTP 202
            refresh_resp = await client.post(
                f"/api/v1/websites/{website_id}/refresh",
                json={"force_refresh": False, "options": {"rate_limit_delay_s": 0.0}},
                headers=headers_a,
            )
            assert refresh_resp.status_code == 202
            refresh_job_id = refresh_resp.json()["job_id"]
            done_refresh = await container.website_ingestion_service.wait_for_job(refresh_job_id, timeout_s=15.0)
            assert done_refresh is not None
            assert done_refresh.status == JobStatus.READY
            assert done_refresh.statistics.pages_unchanged >= 6

            # 9. Strict Tenant Isolation: tenant-beta CANNOT access tenant-alpha's website or job
            for path in (
                f"/api/v1/websites/{website_id}",
                f"/api/v1/websites/{website_id}/status",
                f"/api/v1/websites/{website_id}/entities",
                f"/api/v1/websites/{website_id}/documents",
                f"/api/v1/jobs/{job_id}",
            ):
                r_iso = await client.get(path, headers=headers_b)
                assert r_iso.status_code == 404, f"Expected 404 for cross-tenant GET {path}, got {r_iso.status_code}"

            r_iso_refresh = await client.post(
                f"/api/v1/websites/{website_id}/refresh",
                json={},
                headers=headers_b,
            )
            assert r_iso_refresh.status_code == 404

            r_iso_cancel = await client.post(f"/api/v1/jobs/{job_id}/cancel", headers=headers_b)
            assert r_iso_cancel.status_code == 404

            # 10. SSRF protection at API boundary
            ssrf_resp = await client.post(
                "/api/v1/websites/ingest",
                json={"url": "http://169.254.169.254/latest/meta-data/"},
                headers=headers_a,
            )
            assert ssrf_resp.status_code == 403
            assert ssrf_resp.json()["error"]["code"] == "blocked_url"
    finally:
        await crawler.close()


@pytest.mark.asyncio
async def test_job_cancellation_and_worker_restart_recovery() -> None:
    fx = build_ecommerce_fixture()

    class _SlowCrawler(HttpFallbackCrawler):
        async def arun(self, url: str, config=None, *, etag=None, last_modified=None):
            await asyncio.sleep(0.25)
            return await super().arun(url, config, etag=etag, last_modified=last_modified)

    crawler = _SlowCrawler(
        allow_private_networks=False,
        resolve_dns=False,
        transport=fx.build_transport(),
    )
    await crawler.start()
    app, container = build_test_app(website_crawler=crawler, resolve_dns=False)
    transport = httpx.ASGITransport(app=app)
    headers = {"X-Tenant-Id": "tenant-cancel"}

    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/api/v1/websites/ingest",
                json={"url": "https://gearpeak.demo.test", "options": {"rate_limit_delay_s": 0.0}},
                headers=headers,
            )
            assert resp.status_code == 202
            job_id = resp.json()["job_id"]

            # Immediately cancel in-flight job
            cancel_resp = await client.post(f"/api/v1/jobs/{job_id}/cancel", headers=headers)
            assert cancel_resp.status_code == 200
            assert cancel_resp.json()["status"] == "cancelled"

            final_job = await container.website_ingestion_service.wait_for_job(job_id, timeout_s=10.0)
            assert final_job is not None
            assert final_job.status == JobStatus.CANCELLED

        # Worker restart recovery: seed a stale in-progress job and run startup()
        stale = IngestionJobRecord(
            job_id="job_stale_restart",
            website_id="site_stale",
            tenant_id="tenant-cancel",
            url="https://gearpeak.demo.test/",
            status=JobStatus.CRAWLING,
            options=IngestionOptions(),
        )
        container.website_ingestion_service.store.upsert_job(stale)
        await container.website_ingestion_service.startup()
        recovered = container.website_ingestion_service.store.get_job("job_stale_restart")
        assert recovered is not None
        assert recovered.status == JobStatus.FAILED
        assert any("restart" in e.lower() for e in recovered.errors)
    finally:
        await container.website_ingestion_service.shutdown()
        await crawler.close()
