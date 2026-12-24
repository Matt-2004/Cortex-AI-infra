"""Structured logging, request correlation IDs, and cache observability metrics."""

from __future__ import annotations

import contextvars
import json
import logging
import threading
from collections import deque
from typing import Any

log = logging.getLogger("cortex.cache")

# Correlation ID propagated from HTTP middleware into all cache log events
request_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "cortex_request_id", default=None
)


def set_request_id(request_id: str | None) -> contextvars.Token[str | None]:
    return request_id_var.set(request_id)


def reset_request_id(token: contextvars.Token[str | None]) -> None:
    request_id_var.reset(token)


def get_request_id() -> str | None:
    return request_id_var.get()


def log_cache_event(
    level: int,
    event: str,
    *,
    namespace: str | None = None,
    key_prefix: str | None = None,
    latency_ms: float | None = None,
    **extra: Any,
) -> None:
    """Emit structured JSON-formatted cache log without raw queries or full payloads."""
    record: dict[str, Any] = {
        "event": event,
        "request_id": get_request_id(),
    }
    if namespace:
        record["namespace"] = namespace
    if key_prefix:
        record["key_prefix"] = key_prefix
    if latency_ms is not None:
        record["latency_ms"] = round(latency_ms, 3)
    for k, v in extra.items():
        if v is not None:
            record[k] = v
    log.log(level, json.dumps(record, ensure_ascii=False, separators=(",", ":")))


class CacheMetrics:
    """Thread-safe in-process metrics collector for cache observability."""

    def __init__(self, *, latency_window: int = 1000) -> None:
        self._lock = threading.Lock()
        self._hits: int = 0
        self._misses: int = 0
        self._hits_by_namespace: dict[str, int] = {}
        self._misses_by_namespace: dict[str, int] = {}
        self._write_successes: int = 0
        self._write_failures: int = 0
        self._read_failures: int = 0
        self._oversized_skips: int = 0
        self._invalidations: int = 0
        self._evictions_reported: int = 0
        self._lock_acquisitions: int = 0
        self._lock_contentions: int = 0
        self._lock_timeouts: int = 0
        self._duplicates_prevented: int = 0
        self._model_inferences_avoided: int = 0
        self._crawls_avoided: int = 0
        self._latencies_ms: deque[float] = deque(maxlen=max(50, latency_window))

    def record_hit(self, namespace: str | None = None, latency_ms: float | None = None) -> None:
        with self._lock:
            self._hits += 1
            ns = namespace or "default"
            self._hits_by_namespace[ns] = self._hits_by_namespace.get(ns, 0) + 1
            if latency_ms is not None:
                self._latencies_ms.append(latency_ms)

    def record_miss(self, namespace: str | None = None, latency_ms: float | None = None) -> None:
        with self._lock:
            self._misses += 1
            ns = namespace or "default"
            self._misses_by_namespace[ns] = self._misses_by_namespace.get(ns, 0) + 1
            if latency_ms is not None:
                self._latencies_ms.append(latency_ms)

    def record_latency(self, latency_ms: float) -> None:
        with self._lock:
            self._latencies_ms.append(latency_ms)

    def record_write_success(self, latency_ms: float | None = None) -> None:
        with self._lock:
            self._write_successes += 1
            if latency_ms is not None:
                self._latencies_ms.append(latency_ms)

    def record_write_failure(self) -> None:
        with self._lock:
            self._write_failures += 1

    def record_read_failure(self) -> None:
        with self._lock:
            self._read_failures += 1

    def record_oversized_skip(self) -> None:
        with self._lock:
            self._oversized_skips += 1

    def record_invalidation(self, count: int = 1) -> None:
        with self._lock:
            self._invalidations += max(0, count)

    def record_evictions(self, evicted_keys: int) -> None:
        with self._lock:
            self._evictions_reported = max(0, int(evicted_keys))

    def record_lock_acquired(self) -> None:
        with self._lock:
            self._lock_acquisitions += 1

    def record_lock_contention(self) -> None:
        with self._lock:
            self._lock_contentions += 1

    def record_lock_timeout(self) -> None:
        with self._lock:
            self._lock_timeouts += 1

    def record_duplicate_prevented(self) -> None:
        with self._lock:
            self._duplicates_prevented += 1

    def record_model_inference_avoided(self) -> None:
        with self._lock:
            self._model_inferences_avoided += 1

    def record_crawl_avoided(self) -> None:
        with self._lock:
            self._crawls_avoided += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            total = self._hits + self._misses
            hit_ratio = round(self._hits / total, 4) if total > 0 else 0.0
            samples = sorted(self._latencies_ms)
            if samples:
                avg_ms = round(sum(samples) / len(samples), 3)
                p50_ms = round(samples[int(0.50 * (len(samples) - 1))], 3)
                p95_ms = round(samples[int(0.95 * (len(samples) - 1))], 3)
                p99_ms = round(samples[int(0.99 * (len(samples) - 1))], 3)
            else:
                avg_ms = p50_ms = p95_ms = p99_ms = 0.0

            return {
                "hits": self._hits,
                "misses": self._misses,
                "hit_ratio": hit_ratio,
                "hits_by_namespace": dict(self._hits_by_namespace),
                "misses_by_namespace": dict(self._misses_by_namespace),
                "write_successes": self._write_successes,
                "write_failures": self._write_failures,
                "read_failures": self._read_failures,
                "oversized_skips": self._oversized_skips,
                "invalidations": self._invalidations,
                "evictions_reported": self._evictions_reported,
                "lock_acquisitions": self._lock_acquisitions,
                "lock_contentions": self._lock_contentions,
                "lock_timeouts": self._lock_timeouts,
                "duplicates_prevented": self._duplicates_prevented,
                "model_inferences_avoided": self._model_inferences_avoided,
                "crawls_avoided": self._crawls_avoided,
                "redis_latency_ms": {
                    "avg": avg_ms,
                    "p50": p50_ms,
                    "p95": p95_ms,
                    "p99": p99_ms,
                    "samples": len(samples),
                },
            }

    def reset(self) -> None:
        with self._lock:
            self._hits = 0
            self._misses = 0
            self._hits_by_namespace.clear()
            self._misses_by_namespace.clear()
            self._write_successes = 0
            self._write_failures = 0
            self._read_failures = 0
            self._oversized_skips = 0
            self._invalidations = 0
            self._evictions_reported = 0
            self._lock_acquisitions = 0
            self._lock_contentions = 0
            self._lock_timeouts = 0
            self._duplicates_prevented = 0
            self._model_inferences_avoided = 0
            self._crawls_avoided = 0
            self._latencies_ms.clear()
