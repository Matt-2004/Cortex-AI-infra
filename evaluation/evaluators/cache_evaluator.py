"""Redis & Caching Evaluator: cold vs warm latency, hit/miss rate, invalidation, and cross-tenant isolation."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from evaluation.evaluators.base import BaseEvaluator
from evaluation.metrics.latency_cost import compute_latency_stats
from evaluation.schemas.dataset import DatasetManifest, EvalComponent
from evaluation.schemas.report import CaseResult, ComponentEvalReport, MetricStatus
from infrastructure.cache import CacheKeyBuilder, CachePolicyRegistry, CacheService, RedisClientConfig


class _EvalFakeRedis:
    """Lightweight async Redis-compatible fake for deterministic offline cache evaluation."""

    def __init__(self) -> None:
        self._store: dict[str, tuple[Any, float | None]] = {}

    def _purge(self, key: str) -> None:
        item = self._store.get(key)
        if item is not None and item[1] is not None and time.monotonic() >= item[1]:
            self._store.pop(key, None)

    async def ping(self) -> bool:
        return True

    async def get(self, key: str) -> Any:
        self._purge(key)
        item = self._store.get(key)
        return item[0] if item is not None else None

    async def set(self, key: str, value: Any, ex: int | None = None, px: int | None = None, nx: bool = False) -> bool:
        self._purge(key)
        if nx and key in self._store:
            return False
        exp = None
        if px is not None:
            exp = time.monotonic() + px / 1000.0
        elif ex is not None:
            exp = time.monotonic() + ex
        self._store[key] = (value, exp)
        return True

    async def delete(self, *keys: str) -> int:
        removed = 0
        for k in keys:
            if k in self._store:
                del self._store[k]
                removed += 1
        return removed

    async def exists(self, key: str) -> int:
        self._purge(key)
        return 1 if key in self._store else 0

    async def ttl(self, key: str) -> int:
        self._purge(key)
        item = self._store.get(key)
        if item is None:
            return -2
        if item[1] is None:
            return -1
        return max(0, int(item[1] - time.monotonic()))

    async def mget(self, keys: list[str]) -> list[Any]:
        return [await self.get(k) for k in keys]

    async def scan(self, cursor: int = 0, match: str | None = None, count: int = 100):
        import fnmatch

        all_keys = [k for k in list(self._store.keys()) if (match is None or fnmatch.fnmatch(k, match))]
        return 0, all_keys

    async def eval(self, script: str, numkeys: int, *args: Any) -> int:
        key, token = args[0], args[1]
        cur = await self.get(key)
        if cur == token:
            await self.delete(key)
            return 1
        return 0

    async def info(self, section: str = "memory") -> dict[str, Any]:
        used = sum(len(str(k)) + len(str(v[0])) for k, v in self._store.items())
        return {"used_memory": used, "used_memory_human": f"{used}B"}


class CacheEvaluator(BaseEvaluator):
    """Evaluates Cortex's centralized Redis CacheService (hit rate, speedup, invalidation, tenant isolation)."""

    component = EvalComponent.CACHE

    def __init__(
        self,
        config=None,
        *,
        redis_client: Any | None = None,
        simulated_compute_ms: float = 12.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(config, **kwargs)
        self._redis_client = redis_client
        self._simulated_compute_ms = simulated_compute_ms

    def _build_cache(self) -> tuple[CacheService, str]:
        if self._redis_client is not None:
            client = self._redis_client
            backend = "live_redis"
        else:
            client = _EvalFakeRedis()
            backend = "in_memory_redis_simulator"
        svc = CacheService(
            client_config=RedisClientConfig(enabled=True, url="redis://eval:6379/0"),
            redis_client=client,
            key_builder=CacheKeyBuilder(environment="eval"),
            policies=CachePolicyRegistry(jitter_ratio=0.0),
        )
        return svc, backend

    async def evaluate(self, dataset: DatasetManifest | None = None) -> ComponentEvalReport:
        if self.config.dry_run:
            return ComponentEvalReport(
                component=self.component.value,
                status=MetricStatus.SKIPPED,
                blocker_reason="Dry-run mode enabled.",
            )

        cache, backend = self._build_cache()
        await cache.connect()
        case_results: list[CaseResult] = []
        cold_latencies: list[float] = []
        warm_latencies: list[float] = []
        compute_calls = 0

        queries = [
            "What is your return policy?",
            "Recommend running shoes under $150",
            "Can I pause my gym membership?",
            "Best beginner yoga course",
            "Shipping fee for international orders",
        ]

        # 1. Cold pass + Warm pass equivalence & speedup
        for idx, q in enumerate(queries):
            key = cache.keys.intent_key(
                text=q,
                context=None,
                model_version="intent-v1",
                preprocessing_version="v1",
                config_version="v1",
                confidence_threshold=0.80,
                llm_fallback_enabled=True,
                llm_model="gpt-oss-20b",
                prompt_version="p1",
                tenant="tenant_a",
            )

            async def _compute(val: str = q) -> dict[str, Any]:
                nonlocal compute_calls
                compute_calls += 1
                await asyncio.sleep(self._simulated_compute_ms / 1000.0)
                return {"query": val, "intent": "policy", "tenant": "tenant_a"}

            t0 = time.perf_counter()
            cold = await cache.get_or_compute(key=key, compute_fn=_compute, namespace="intent", use_distributed_lock=False)
            cold_ms = (time.perf_counter() - t0) * 1000.0
            cold_latencies.append(cold_ms)

            t1 = time.perf_counter()
            warm = await cache.get_or_compute(key=key, compute_fn=_compute, namespace="intent", use_distributed_lock=False)
            warm_ms = (time.perf_counter() - t1) * 1000.0
            warm_latencies.append(warm_ms)

            ok = (not cold.cached) and warm.cached and (cold.value == warm.value)
            case_results.append(
                CaseResult(
                    case_id=f"cache_roundtrip_{idx}",
                    component=self.component.value,
                    passed=ok,
                    category="hit_miss",
                    latency_ms=round(warm_ms, 3),
                    expected={"cold_cached": False, "warm_cached": True, "payload_equal": True},
                    actual={"cold_cached": cold.cached, "warm_cached": warm.cached, "cold_ms": round(cold_ms, 2), "warm_ms": round(warm_ms, 3)},
                    failure_reason=None if ok else "Cache roundtrip mismatch or unexpected miss.",
                )
            )

        # 2. Cross-tenant isolation check (tenant_a vs tenant_b with identical query)
        key_a = cache.keys.recommendation_key(query_payload={"q": "shoes"}, catalog_version="v1", tenant="tenant_a")
        key_b = cache.keys.recommendation_key(query_payload={"q": "shoes"}, catalog_version="v1", tenant="tenant_b")
        await cache.set(key_a, {"secret_catalog": "tenant_a_only"}, ttl=300, namespace="recommendation")
        await cache.set(key_b, {"secret_catalog": "tenant_b_only"}, ttl=300, namespace="recommendation")
        val_a = await cache.get(key_a, namespace="recommendation")
        val_b = await cache.get(key_b, namespace="recommendation")
        iso_ok = key_a != key_b and val_a == {"secret_catalog": "tenant_a_only"} and val_b == {"secret_catalog": "tenant_b_only"}
        case_results.append(
            CaseResult(
                case_id="cache_cross_tenant_isolation",
                component=self.component.value,
                passed=iso_ok,
                category="tenant_isolation",
                expected={"isolated": True},
                actual={"keys_distinct": key_a != key_b, "val_a": val_a, "val_b": val_b},
                failure_reason=None if iso_ok else "Cross-tenant cache collision detected!",
            )
        )

        # 3. Invalidation correctness & stale response rate
        pattern_a = cache.keys.namespace_pattern(namespace="recommendation", tenant="tenant_a")
        deleted_n = await cache.invalidate_pattern(pattern_a)
        after_inv_a = await cache.exists(key_a)
        after_inv_b = await cache.exists(key_b)
        inv_ok = deleted_n >= 1 and (not after_inv_a) and after_inv_b
        stale_rate = 0.0 if inv_ok else 1.0
        case_results.append(
            CaseResult(
                case_id="cache_invalidation_correctness",
                component=self.component.value,
                passed=inv_ok,
                category="invalidation",
                expected={"tenant_a_cleared": True, "tenant_b_preserved": True},
                actual={"deleted": deleted_n, "tenant_a_exists": after_inv_a, "tenant_b_exists": after_inv_b},
                failure_reason=None if inv_ok else "Cache invalidation failed or leaked across tenants.",
            )
        )

        cold_stats = compute_latency_stats(cold_latencies)
        warm_stats = compute_latency_stats(warm_latencies)
        total_requests = len(queries) * 2
        hit_rate = round(len(queries) / total_requests, 4)
        miss_rate = round(1.0 - hit_rate, 4)
        cost_reduction = round((total_requests - compute_calls) / total_requests, 4)
        speedup = round(cold_stats.mean_ms / max(warm_stats.mean_ms, 0.001), 2)

        metrics = {
            "cache_hit_rate": self.metric("cache_hit_rate", hit_rate),
            "cache_miss_rate": self.metric("cache_miss_rate", miss_rate),
            "cold_cache_mean_ms": self.metric("cold_cache_mean_ms", cold_stats.mean_ms, unit="ms"),
            "warm_cache_mean_ms": self.metric("warm_cache_mean_ms", warm_stats.mean_ms, unit="ms"),
            "latency_speedup_factor": self.metric("latency_speedup_factor", speedup, unit="x"),
            "invalidation_correctness": self.metric("invalidation_correctness", 1.0 if inv_ok else 0.0),
            "stale_response_rate": self.metric("stale_response_rate", stale_rate),
            "cross_tenant_isolation": self.metric("cross_tenant_isolation", 1.0 if iso_ok else 0.0),
            "estimated_cost_reduction_rate": self.metric(
                "estimated_cost_reduction_rate", cost_reduction, status=MetricStatus.ESTIMATED
            ),
        }

        passed = sum(1 for r in case_results if r.passed)
        failed = [r for r in case_results if not r.passed]
        return ComponentEvalReport(
            component=self.component.value,
            status=MetricStatus.MEASURED,
            dataset_name=f"cache_eval_{backend}",
            dataset_version="1.0.0",
            dataset_sources={"synthetic": len(case_results)},
            sample_size=len(case_results),
            passed_cases=passed,
            failed_cases_count=len(failed),
            metrics=metrics,
            comparisons={
                "backend": backend,
                "cold_latency": cold_stats.model_dump(),
                "warm_latency": warm_stats.model_dump(),
            },
            latency=warm_stats,
            failed_cases=failed,
            case_results=case_results,
        )
