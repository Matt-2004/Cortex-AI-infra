"""Operational Performance Evaluator: concurrent throughput, P50/P95/P99 latency, timeout rate, and memory delta."""

from __future__ import annotations

import asyncio
import time
import tracemalloc
from typing import Any, Callable, Coroutine

from evaluation.evaluators.base import BaseEvaluator
from evaluation.metrics.latency_cost import compute_latency_stats
from evaluation.schemas.dataset import DatasetManifest, EvalComponent
from evaluation.schemas.report import ComponentEvalReport, MetricStatus
from web_crawl.recommendation.config import EmbeddingConfig, RecommendationConfig, RerankerConfig, StorageConfig
from web_crawl.recommendation.pipeline import RecommendationPipeline


class PerformanceEvaluator(BaseEvaluator):
    """Benchmarks concurrent throughput, latency percentiles, timeout rate, and memory usage."""

    component = EvalComponent.PERFORMANCE

    def __init__(
        self,
        config=None,
        *,
        workload_fn: Callable[[int], Coroutine[Any, Any, Any]] | None = None,
        total_requests: int = 40,
        concurrency: int = 8,
        request_timeout_s: float = 5.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(config, **kwargs)
        self._workload_fn = workload_fn
        self._total_requests = max(1, int(total_requests))
        self._concurrency = max(1, int(concurrency))
        self._request_timeout_s = request_timeout_s

    def _build_default_workload(self) -> Callable[[int], Coroutine[Any, Any, Any]]:
        pipe = RecommendationPipeline(
            RecommendationConfig(
                embedding=EmbeddingConfig(backend="hash", output_dimension=512, cache_path=None),
                reranker=RerankerConfig(enabled=True, backend="lexical"),
                storage=StorageConfig(backend="memory", embedding_dim=512),
            )
        )
        pipe.ingest(
            [
                {
                    "entity_type": "course",
                    "name": f"Fitness Program {i}",
                    "description": "Beginner strength and mobility training program for daily workouts.",
                    "category": "Strength Training" if i % 2 == 0 else "Yoga",
                    "price": {"amount": 29 + i * 10, "currency": "USD"},
                    "rating": 4.5,
                }
                for i in range(15)
            ],
            website_id="perf_site",
        )
        queries = [
            "beginner strength course under $100",
            "yoga training program",
            "affordable fitness workout",
            "daily mobility training under $80",
        ]

        async def _fn(idx: int) -> Any:
            return await pipe.recommend(queries[idx % len(queries)], website_id="perf_site", top_k=3)

        return _fn

    async def evaluate(self, dataset: DatasetManifest | None = None) -> ComponentEvalReport:
        if self.config.dry_run:
            return ComponentEvalReport(
                component=self.component.value,
                status=MetricStatus.SKIPPED,
                blocker_reason="Dry-run mode enabled.",
            )

        workload = self._workload_fn or self._build_default_workload()
        sem = asyncio.Semaphore(self._concurrency)
        latencies: list[float] = []
        successes = 0
        timeouts = 0
        errors = 0

        async def _one(i: int) -> None:
            nonlocal successes, timeouts, errors
            async with sem:
                t0 = time.perf_counter()
                try:
                    await asyncio.wait_for(workload(i), timeout=self._request_timeout_s)
                    successes += 1
                except asyncio.TimeoutError:
                    timeouts += 1
                except Exception:
                    errors += 1
                finally:
                    latencies.append((time.perf_counter() - t0) * 1000.0)

        tracemalloc.start()
        mem_before = tracemalloc.get_traced_memory()[0]
        wall_start = time.perf_counter()
        try:
            await asyncio.gather(*(_one(i) for i in range(self._total_requests)))
        finally:
            wall_s = max(time.perf_counter() - wall_start, 1e-6)
            _, mem_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()

        lat_stats = compute_latency_stats(latencies)
        rps = round(self._total_requests / wall_s, 2)
        success_rate = round(successes / self._total_requests, 4)
        timeout_rate = round(timeouts / self._total_requests, 4)
        mem_delta_mb = round(max(0, mem_peak - mem_before) / (1024 * 1024), 3)

        metrics = {
            "p50_latency_ms": self.metric("p50_latency_ms", lat_stats.p50_ms, unit="ms"),
            "p95_latency_ms": self.metric("p95_latency_ms", lat_stats.p95_ms, unit="ms"),
            "p99_latency_ms": self.metric("p99_latency_ms", lat_stats.p99_ms, unit="ms"),
            "throughput_rps": self.metric("throughput_rps", rps, unit="req/s"),
            "api_success_rate": self.metric("api_success_rate", success_rate),
            "timeout_rate": self.metric("timeout_rate", timeout_rate),
            "peak_memory_delta_mb": self.metric("peak_memory_delta_mb", mem_delta_mb, unit="MB"),
        }

        return ComponentEvalReport(
            component=self.component.value,
            status=MetricStatus.MEASURED,
            dataset_name="synthetic_concurrency_load",
            dataset_version="1.0.0",
            dataset_sources={"synthetic": self._total_requests},
            sample_size=self._total_requests,
            passed_cases=successes,
            failed_cases_count=timeouts + errors,
            metrics=metrics,
            comparisons={"concurrency": self._concurrency, "wall_seconds": round(wall_s, 3)},
            latency=lat_stats,
        )
