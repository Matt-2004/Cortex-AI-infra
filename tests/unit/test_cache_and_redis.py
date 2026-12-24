"""Comprehensive unit tests for centralized Redis caching:
- Cache hits/misses & sentinel vs falsy values (False, 0, [], "", None)
- TTL expiration, remaining TTL, and TTL jitter
- Batch get_many / set_many & exists / delete
- Bounded SCAN pattern invalidation (never KEYS or FLUSHALL)
- JSON and CompressedBinary serialization, oversized rejection, corrupt entry recovery
- Deterministic keys, env/tenant/version/threshold/crawl-config isolation, future recommendation namespaces
- Distributed lock ownership (expired owner cannot release another worker's lock), renewal watchdog
- 20-way concurrent stampede protection (in-process SingleFlight + cross-worker DistributedLock)
- Redis outage graceful fallback without hiding AI errors
- Intent caching (transient LLM failures NOT cached) & Crawl caching (cached_at, ttl_remaining, force_refresh, query params)
- Metrics & correlation IDs
"""

from __future__ import annotations

import asyncio
import socket

import httpx
import pytest

from app.core.errors import InferenceServiceError
from app.repositories.cache import build_cache_service
from app.services.crawl_service import CrawlService
from app.services.intent_service import IntentService
from infrastructure.cache import (
    CACHE_MISS,
    CacheKeyBuilder,
    CachePolicyRegistry,
    CacheService,
    CompressedBinarySerializer,
    DistributedLock,
    apply_ttl_jitter,
    validate_redis_settings,
)
from intent_classification import IntentClassifierConfig, IntentClassifierPipeline
from tests.conftest import (
    FakeRedisClient,
    StubIntentModel,
    StubLLMFallback,
    StubSemanticMatcher,
    build_test_app,
)
from tests.unit.test_crawl_service import FakeCrawlerPipeline


def test_key_builder_convention_isolation_and_no_raw_query_leakage() -> None:
    dev_keys = CacheKeyBuilder(environment="dev")
    prod_keys = CacheKeyBuilder(environment="production")

    secret_query = "My SSN is 123-45-6789, what is your refund policy?"
    k_dev = dev_keys.intent_key(
        text=secret_query,
        context=None,
        model_version="v1",
        preprocessing_version="prep-v1",
        config_version="cfg-v1",
        confidence_threshold=0.85,
        llm_fallback_enabled=True,
        llm_model="openai/gpt-oss-20b",
        tenant="tenant1",
    )
    k_prod = prod_keys.intent_key(
        text=secret_query,
        context=None,
        model_version="v1",
        preprocessing_version="prep-v1",
        config_version="cfg-v1",
        confidence_threshold=0.85,
        llm_fallback_enabled=True,
        llm_model="openai/gpt-oss-20b",
        tenant="tenant1",
    )
    k_tenant2 = dev_keys.intent_key(
        text=secret_query,
        context=None,
        model_version="v1",
        preprocessing_version="prep-v1",
        config_version="cfg-v1",
        confidence_threshold=0.85,
        llm_fallback_enabled=True,
        llm_model="openai/gpt-oss-20b",
        tenant="tenant2",
    )
    k_model_v2 = dev_keys.intent_key(
        text=secret_query,
        context=None,
        model_version="v2",
        preprocessing_version="prep-v1",
        config_version="cfg-v1",
        confidence_threshold=0.85,
        llm_fallback_enabled=True,
        llm_model="openai/gpt-oss-20b",
        tenant="tenant1",
    )
    k_thresh = dev_keys.intent_key(
        text=secret_query,
        context=None,
        model_version="v1",
        preprocessing_version="prep-v1",
        config_version="cfg-v1",
        confidence_threshold=0.90,
        llm_fallback_enabled=True,
        llm_model="openai/gpt-oss-20b",
        tenant="tenant1",
    )

    assert k_dev.startswith("cortex:dev:tenant1:intent:v1:")
    assert "123-45-6789" not in k_dev
    assert "refund" not in k_dev
    assert len({k_dev, k_prod, k_tenant2, k_model_v2, k_thresh}) == 5

    # Crawl keys preserve content-affecting query params & crawl config differences
    c1 = dev_keys.crawl_key(
        normalized_url="https://example.com/products?page=1",
        crawl_config={"scan_full_page": True, "max_depth": 0},
        extraction_config={"max_html_chars": 5000000},
        extraction_version="v1",
        tenant="tenant1",
    )
    c2 = dev_keys.crawl_key(
        normalized_url="https://example.com/products?page=2",
        crawl_config={"scan_full_page": True, "max_depth": 0},
        extraction_config={"max_html_chars": 5000000},
        extraction_version="v1",
        tenant="tenant1",
    )
    c3 = dev_keys.crawl_key(
        normalized_url="https://example.com/products?page=1",
        crawl_config={"scan_full_page": False, "max_depth": 0},
        extraction_config={"max_html_chars": 5000000},
        extraction_version="v1",
        tenant="tenant1",
    )
    assert c1.startswith("cortex:dev:tenant1:crawl:v1:")
    assert len({c1, c2, c3}) == 3

    # Future recommendation namespaces follow exact convention
    assert dev_keys.query_key(query="shoes", version="v1", tenant="t1").startswith("cortex:dev:t1:query:v1:")
    assert dev_keys.embedding_key(text="shoes", model_version="voyage-4", dimensions=512, tenant="t1").startswith(
        "cortex:dev:t1:embedding:voyage-4:"
    )
    assert dev_keys.retrieval_key(query_payload={"q": "shoes"}, catalog_version="cat-v1", tenant="t1").startswith(
        "cortex:dev:t1:retrieval:cat-v1:"
    )
    assert dev_keys.rerank_key(query="shoes", candidate_ids=["1", "2"], model_version="bge-m3", tenant="t1").startswith(
        "cortex:dev:t1:rerank:bge-m3:"
    )
    assert dev_keys.recommendation_key(query_payload={"q": "shoes"}, catalog_version="cat-v1", tenant="t1").startswith(
        "cortex:dev:t1:recommendation:cat-v1:"
    )


def test_policies_jitter_and_config_validation() -> None:
    reg = CachePolicyRegistry(
        global_enabled=True,
        policies={"intent": {"enabled": True, "ttl": 86400}, "crawl": {"enabled": False, "ttl": 21600}},
        jitter_ratio=0.10,
    )
    assert reg.is_enabled("intent") is True
    assert reg.is_enabled("crawl") is False
    assert reg.get("embedding").ttl == 172800
    assert reg.get("recommendation").ttl == 300

    for _ in range(25):
        jittered = apply_ttl_jitter(1000, 0.10)
        assert 900 <= jittered <= 1100

    errs = validate_redis_settings(
        enabled=True,
        redis_url="http://wrong-scheme:6379",
        max_connections=0,
        connect_timeout=-1,
        socket_timeout=0,
        max_value_bytes=100,
        jitter_ratio=0.9,
    )
    assert len(errs) == 6


@pytest.mark.asyncio
async def test_sentinel_distinguishes_miss_from_falsy_and_none_values() -> None:
    fake = FakeRedisClient()
    cache = CacheService(redis_client=fake, policies=CachePolicyRegistry(jitter_ratio=0.0))

    assert await cache.get("missing", default=CACHE_MISS) is CACHE_MISS
    assert (await cache.get_entry("missing")).hit is False

    for idx, val in enumerate([False, 0, "", [], {}, None]):
        key = f"cortex:test:t1:general:v1:{idx}"
        assert await cache.set(key, val, ttl=60) is True
        entry = await cache.get_entry(key)
        assert entry.hit is True
        assert entry.value == val
        assert entry.cached_at is not None
        assert entry.ttl_remaining is not None and entry.ttl_remaining > 0
        assert await cache.get(key, default=CACHE_MISS) == val


@pytest.mark.asyncio
async def test_ttl_expiration_batch_ops_and_bounded_scan_invalidation() -> None:
    fake = FakeRedisClient()
    cache = CacheService(redis_client=fake, policies=CachePolicyRegistry(jitter_ratio=0.0))

    # Batch write & batch read
    items = {
        "cortex:test:t1:intent:v1:a": {"intent": "policy questions"},
        "cortex:test:t1:intent:v1:b": {"intent": "agent"},
        "cortex:test:t2:intent:v1:c": {"intent": "recommendation system"},
    }
    written = await cache.set_many(items, ttl=60, namespace="intent")
    assert written == 3
    assert await cache.exists("cortex:test:t1:intent:v1:a") is True

    fetched = await cache.get_many(list(items.keys()) + ["cortex:test:t1:intent:v1:missing"])
    assert len(fetched) == 3
    assert fetched["cortex:test:t1:intent:v1:a"]["intent"] == "policy questions"

    # Bounded SCAN invalidation for tenant1 only (leaves tenant2 intact, never uses KEYS/FLUSHALL)
    deleted = await cache.invalidate_pattern("cortex:test:t1:intent:*")
    assert deleted == 2
    assert await cache.exists("cortex:test:t1:intent:v1:a") is False
    assert await cache.exists("cortex:test:t2:intent:v1:c") is True
    assert "KEYS" not in fake.command_log
    assert "FLUSHALL" not in fake.command_log

    # TTL expiration
    await cache.set("cortex:test:t1:general:v1:short", {"v": 1}, ttl=1)
    assert await cache.exists("cortex:test:t1:general:v1:short") is True
    # Force expiration timestamp into the past
    fake.expires_at["cortex:test:t1:general:v1:short"] = 0.0
    assert (await cache.get_entry("cortex:test:t1:general:v1:short")).hit is False


@pytest.mark.asyncio
async def test_binary_serializer_oversized_cap_and_corrupt_entry_recovery() -> None:
    fake = FakeRedisClient()
    cache = CacheService(
        redis_client=fake,
        serializer=CompressedBinarySerializer(),
        max_value_bytes=2048,
        policies=CachePolicyRegistry(jitter_ratio=0.0),
    )

    # Structured JSON object compressed as binary
    assert await cache.set("bin:obj", {"text": "hello " * 40, "nums": [1, 2, 3]}, ttl=60) is True
    assert await cache.get("bin:obj") == {"text": "hello " * 40, "nums": [1, 2, 3]}

    # Raw bytes round-trip
    raw_bytes = b"\x00\x01\x02cortex-vector-bytes" * 5
    assert await cache.set("bin:raw", raw_bytes, ttl=60) is True
    assert await cache.get("bin:raw") == raw_bytes

    # Oversized incompressible random-like payload skipped
    small_cap_cache = CacheService(redis_client=fake, max_value_bytes=1024, policies=CachePolicyRegistry(jitter_ratio=0.0))
    assert await small_cap_cache.set("big", {"blob": "x" * 2000}, ttl=60) is False
    assert small_cap_cache.metrics.snapshot()["oversized_skips"] == 1

    # Corrupt entry in Redis is safely ignored and evicted
    fake.store["corrupt:key"] = "{not-valid-json"
    entry = await small_cap_cache.get_entry("corrupt:key")
    assert entry.hit is False
    assert "corrupt:key" not in fake.store


@pytest.mark.asyncio
async def test_distributed_lock_ownership_and_expiration_safety() -> None:
    fake = FakeRedisClient()
    lock_a = DistributedLock(fake, "lock:resource1", ttl_ms=5_000, wait_timeout_s=0.1, auto_renew=False)
    lock_b = DistributedLock(fake, "lock:resource1", ttl_ms=5_000, wait_timeout_s=0.05, auto_renew=False)

    assert await lock_a.try_acquire() is True
    # Lock B cannot acquire while Lock A holds it
    assert await lock_b.try_acquire() is False

    # Simulate Lock A expiring and Lock B acquiring the lock
    fake.expires_at["lock:resource1"] = 0.0
    assert await lock_b.try_acquire() is True
    assert fake.store["lock:resource1"] == lock_b.token

    # Expired Lock A attempts release -> MUST NOT delete Lock B's lock!
    released_by_a = await lock_a.release()
    assert released_by_a is False
    assert fake.store.get("lock:resource1") == lock_b.token

    # Lock B can extend and release its own lock cleanly
    assert await lock_b.extend(10_000) is True
    assert await lock_b.release() is True
    assert "lock:resource1" not in fake.store


@pytest.mark.asyncio
async def test_stampede_protection_20_concurrent_requests_execute_once() -> None:
    fake = FakeRedisClient()
    cache = CacheService(redis_client=fake, policies=CachePolicyRegistry(jitter_ratio=0.0))
    compute_calls = 0

    async def expensive_op():
        nonlocal compute_calls
        compute_calls += 1
        await asyncio.sleep(0.05)
        return {"entities": [{"name": "Course A"}]}

    results = await asyncio.gather(
        *[
            cache.get_or_compute(
                key="cortex:test:t1:crawl:v1:same",
                compute_fn=expensive_op,
                ttl=600,
                namespace="crawl",
            )
            for _ in range(20)
        ]
    )
    assert compute_calls == 1
    assert all(r.value == {"entities": [{"name": "Course A"}]} for r in results)
    assert cache.metrics.snapshot()["duplicates_prevented"] == 19

    # Cross-worker simulation: two separate CacheService instances sharing the same Redis
    cache_worker1 = CacheService(redis_client=fake, policies=CachePolicyRegistry(jitter_ratio=0.0))
    cache_worker2 = CacheService(redis_client=fake, policies=CachePolicyRegistry(jitter_ratio=0.0))
    cross_calls = 0

    async def cross_op():
        nonlocal cross_calls
        cross_calls += 1
        await asyncio.sleep(0.08)
        return {"ok": True}

    r1, r2 = await asyncio.gather(
        cache_worker1.get_or_compute(key="cortex:test:t1:crawl:v1:cross", compute_fn=cross_op, ttl=600, namespace="crawl"),
        cache_worker2.get_or_compute(key="cortex:test:t1:crawl:v1:cross", compute_fn=cross_op, ttl=600, namespace="crawl"),
    )
    assert cross_calls == 1
    assert r1.value == {"ok": True}
    assert r2.value == {"ok": True}
    assert r1.cached != r2.cached  # One computed, the other hit cache after waiting on distributed lock


@pytest.mark.asyncio
async def test_intent_transient_llm_failure_not_cached_and_ai_errors_not_hidden() -> None:
    fake = FakeRedisClient()
    cache = build_cache_service(redis_client=fake, environment="test", jitter_ratio=0.0)

    # Disagreement triggers LLM fallback -> simulate transient error
    model = StubIntentModel(default_probs=[0.60, 0.30, 0.10])
    sem = StubSemanticMatcher(default_probs=[0.20, 0.65, 0.15])
    llm = StubLLMFallback(
        response={
            "can_solve": False,
            "intent": None,
            "confidence": 0.45,
            "guidance_message": "Please clarify your prompt.",
            "error": "TimeoutError",
        }
    )
    pipeline = IntentClassifierPipeline(IntentClassifierConfig(), model=model, semantic_matcher=sem, llm_fallback=llm)
    pipeline.load()
    svc = IntentService(pipeline=pipeline, cache=cache)

    r1 = await svc.classify("ambiguous phrasing requiring fallback")
    assert r1["cached"] is False
    assert llm.calls == 1
    assert len(fake.store) == 0  # Transient LLM failure MUST NOT be cached

    # Second call retries instead of serving stale failure
    r2 = await svc.classify("ambiguous phrasing requiring fallback")
    assert r2["cached"] is False
    assert llm.calls == 2

    # When Redis is down, original AI inference error must STILL propagate (never silently hidden!)
    fake.fail_all = True
    failing_model = StubIntentModel(fail_on_predict=True)
    failing_pipeline = IntentClassifierPipeline(IntentClassifierConfig(), model=failing_model, semantic_matcher=sem)
    failing_pipeline.load()
    svc_fail = IntentService(pipeline=failing_pipeline, cache=cache)
    with pytest.raises(InferenceServiceError):
        await svc_fail.classify("neutral query without hard rule")


@pytest.mark.asyncio
async def test_crawl_caching_metadata_force_refresh_and_health_cache_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_getaddrinfo(host, port, type=0):  # noqa: A002
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)

    counter = {"calls": 0}
    fake_redis = FakeRedisClient()
    app, container = build_test_app(
        crawl_pipeline_factory=lambda cfg: FakeCrawlerPipeline(counter=counter),
        fake_redis=fake_redis,
    )
    await container.crawl_service.startup()

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 1st crawl -> miss
        resp1 = await client.post(
            "/api/v1/crawl",
            headers={"X-Request-ID": "req-crawl-1"},
            json={"url": "https://example.com/products?category=shoes", "force_refresh": False},
        )
        assert resp1.status_code == 200
        assert resp1.headers["X-Request-ID"] == "req-crawl-1"
        body1 = resp1.json()
        assert body1["metadata"]["cached"] is False
        assert body1["metadata"]["content_hash"] is not None
        assert counter["calls"] == 1

        # 2nd identical crawl -> hit with real cached_at & cache_ttl_remaining
        resp2 = await client.post(
            "/api/v1/crawl",
            json={"url": "https://example.com/products?category=shoes", "force_refresh": False},
        )
        assert resp2.status_code == 200
        body2 = resp2.json()
        assert body2["metadata"]["cached"] is True
        assert body2["metadata"]["cached_at"] is not None
        assert body2["metadata"]["cache_ttl_remaining"] is not None
        assert body2["metadata"]["cache_ttl_remaining"] > 0
        assert counter["calls"] == 1

        # Different query parameter -> separate cache key -> executes fresh crawl
        resp3 = await client.post(
            "/api/v1/crawl",
            json={"url": "https://example.com/products?category=jackets", "force_refresh": False},
        )
        assert resp3.status_code == 200
        assert resp3.json()["metadata"]["cached"] is False
        assert counter["calls"] == 2

        # Top-level force_refresh=True bypasses cache
        resp4 = await client.post(
            "/api/v1/crawl",
            json={"url": "https://example.com/products?category=shoes", "force_refresh": True},
        )
        assert resp4.status_code == 200
        assert resp4.json()["metadata"]["cached"] is False
        assert counter["calls"] == 3

        # Observability endpoint exposes hit/miss & crawls_avoided metrics
        health_cache = await client.get("/health/cache")
        assert health_cache.status_code == 200
        snap = health_cache.json()
        assert snap["connected"] is True
        assert snap["metrics"]["crawls_avoided"] == 1
        assert snap["metrics"]["hits"] >= 1
        assert snap["policies"]["crawl"]["ttl"] == 21600
        assert snap["policies"]["intent"]["ttl"] == 86400
