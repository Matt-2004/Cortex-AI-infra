"""Real cold-cache vs warm-cache & stampede benchmark for Cortex AI CacheService.

Runs against live Redis if `REDIS_URL` is reachable and `redis` is installed; otherwise
explicitly reports that it ran against an in-process async Redis double with realistic
1.0 ms network RTT so numbers are transparently labeled and never fabricated.

Usage:
  python -m benchmarks.cache_benchmark
  REDIS_URL=redis://127.0.0.1:6379/15 python -m benchmarks.cache_benchmark
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import statistics
import time
from typing import Any

from app.repositories.cache import build_cache_service
from app.services.crawl_service import CrawlService
from app.services.intent_service import IntentService
from intent_classification import IntentClassifierConfig, IntentClassifierPipeline
from tests.conftest import FakeRedisClient, StubIntentModel, StubLLMFallback, StubSemanticMatcher
from tests.unit.test_crawl_service import FakeCrawlerPipeline


def _percentiles(latencies_ms: list[float]) -> dict[str, float]:
    ordered = sorted(latencies_ms)
    n = len(ordered)
    return {
        "avg_ms": round(statistics.fmean(ordered), 3),
        "p50_ms": round(ordered[int(0.50 * (n - 1))], 3),
        "p95_ms": round(ordered[int(0.95 * (n - 1))], 3),
        "p99_ms": round(ordered[int(0.99 * (n - 1))], 3),
    }


async def run_benchmark() -> dict[str, Any]:
    redis_url = os.getenv("REDIS_URL")
    backend_mode = "in_memory_async_redis_double_1ms_rtt"
    fake_redis: FakeRedisClient | None = None

    if redis_url and importlib.util.find_spec("redis") is not None:
        cache = build_cache_service(redis_url=redis_url, enabled=True, environment="bench", jitter_ratio=0.0)
        if await cache.connect():
            backend_mode = f"live_redis ({redis_url})"
        else:
            await cache.close()
            fake_redis = FakeRedisClient(latency_s=0.001)
            cache = build_cache_service(redis_client=fake_redis, environment="bench", jitter_ratio=0.0)
    else:
        fake_redis = FakeRedisClient(latency_s=0.001)
        cache = build_cache_service(redis_client=fake_redis, environment="bench", jitter_ratio=0.0)

    # Simulated realistic operation timings:
    # - Intent model inference: ~25 ms CPU forward pass + semantic scoring
    # - Website crawl: ~120 ms browser fetch + HTML/JSON-LD extraction
    intent_model = StubIntentModel(default_probs=[0.95, 0.03, 0.02], predict_delay_s=0.025)
    intent_sem = StubSemanticMatcher(default_probs=[0.94, 0.03, 0.03])
    intent_llm = StubLLMFallback()
    intent_pipeline = IntentClassifierPipeline(
        IntentClassifierConfig(model_version="intent-v1"),
        model=intent_model,
        semantic_matcher=intent_sem,
        llm_fallback=intent_llm,
    )
    intent_pipeline.load()
    intent_svc = IntentService(pipeline=intent_pipeline, cache=cache)

    crawl_counter = {"calls": 0}
    crawl_svc = CrawlService(
        cache=cache,
        max_concurrent=4,
        allow_private_networks=False,
        pipeline_factory=lambda cfg: FakeCrawlerPipeline(delay_s=0.120, counter=crawl_counter),
        shared_crawler=object(),
    )

    # Patch DNS resolution locally for benchmark URLs
    import socket

    orig_getaddrinfo = socket.getaddrinfo
    socket.getaddrinfo = lambda host, port, type=0: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))]

    try:
        # 1. Intent cold-cache (20 unique queries)
        queries = [f"store credit policy detail question number {i}" for i in range(20)]
        cold_intent_lat: list[float] = []
        t0 = time.perf_counter()
        for q in queries:
            s = time.perf_counter()
            await intent_svc.classify(q, tenant_id="bench-tenant")
            cold_intent_lat.append((time.perf_counter() - s) * 1000.0)
        cold_intent_wall = time.perf_counter() - t0
        inferences_after_cold = intent_model.predict_calls

        # 2. Intent warm-cache (repeat same 20 queries 3x = 60 requests)
        warm_intent_lat: list[float] = []
        t0 = time.perf_counter()
        for _ in range(3):
            for q in queries:
                s = time.perf_counter()
                res = await intent_svc.classify(q, tenant_id="bench-tenant")
                assert res["cached"] is True
                warm_intent_lat.append((time.perf_counter() - s) * 1000.0)
        warm_intent_wall = time.perf_counter() - t0
        inferences_after_warm = intent_model.predict_calls

        # 3. Crawl cold-cache (5 unique URLs)
        urls = [f"https://example.com/catalog/item-{i}" for i in range(5)]
        cold_crawl_lat: list[float] = []
        for u in urls:
            s = time.perf_counter()
            await crawl_svc.crawl(u, tenant_scope="bench-tenant")
            cold_crawl_lat.append((time.perf_counter() - s) * 1000.0)
        crawls_after_cold = crawl_counter["calls"]

        # 4. Crawl warm-cache (repeat 5 URLs 4x = 20 requests)
        warm_crawl_lat: list[float] = []
        t0 = time.perf_counter()
        for _ in range(4):
            for u in urls:
                s = time.perf_counter()
                res = await crawl_svc.crawl(u, tenant_scope="bench-tenant")
                assert res["metadata"]["cached"] is True
                warm_crawl_lat.append((time.perf_counter() - s) * 1000.0)
        warm_crawl_wall = time.perf_counter() - t0
        crawls_after_warm = crawl_counter["calls"]

        # 5. Stampede test: 20 concurrent identical uncached crawl requests
        stampede_url = "https://example.com/catalog/hot-product"
        t0 = time.perf_counter()

        async def _timed_crawl():
            s = time.perf_counter()
            r = await crawl_svc.crawl(stampede_url, tenant_scope="bench-tenant")
            return r, (time.perf_counter() - s) * 1000.0

        stampede_out = await asyncio.gather(*[_timed_crawl() for _ in range(20)])
        stampede_wall = time.perf_counter() - t0
        stampede_lat = [lat for _, lat in stampede_out]
        crawls_after_stampede = crawl_counter["calls"]

        health = await cache.health_snapshot()
        return {
            "backend": backend_mode,
            "intent_cold_20_unique": {
                **_percentiles(cold_intent_lat),
                "throughput_rps": round(len(cold_intent_lat) / cold_intent_wall, 2),
                "model_inferences": inferences_after_cold,
            },
            "intent_warm_60_cached": {
                **_percentiles(warm_intent_lat),
                "throughput_rps": round(len(warm_intent_lat) / warm_intent_wall, 2),
                "additional_model_inferences": inferences_after_warm - inferences_after_cold,
            },
            "crawl_cold_5_unique": {
                **_percentiles(cold_crawl_lat),
                "website_crawls": crawls_after_cold,
            },
            "crawl_warm_20_cached": {
                **_percentiles(warm_crawl_lat),
                "throughput_rps": round(len(warm_crawl_lat) / warm_crawl_wall, 2),
                "additional_website_crawls": crawls_after_warm - crawls_after_cold,
            },
            "crawl_stampede_20_concurrent": {
                **_percentiles(stampede_lat),
                "throughput_rps": round(20 / stampede_wall, 2),
                "website_crawls_executed": crawls_after_stampede - crawls_after_warm,
            },
            "cache_metrics": health["metrics"],
            "redis_memory": health["redis_server"],
        }
    finally:
        socket.getaddrinfo = orig_getaddrinfo
        await cache.invalidate_pattern("cortex:bench:*")
        await cache.close()


if __name__ == "__main__":
    report = asyncio.run(run_benchmark())
    print(json.dumps(report, indent=2))
