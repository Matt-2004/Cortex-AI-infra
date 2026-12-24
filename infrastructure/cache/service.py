"""Centralized asynchronous Redis CacheService implementing cache-aside, stampede protection,
batch operations, bounded SCAN invalidation, and graceful degradation.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Iterable, TypeVar

from .client import RedisClientConfig, RedisConnectionManager
from .keys import CacheKeyBuilder
from .locks import DistributedLock, SingleFlight
from .metrics import CacheMetrics, log_cache_event
from .policies import CachePolicyRegistry
from .serializers import (
    CACHE_MISS,
    CacheSerializer,
    JsonEnvelopeSerializer,
    PayloadTooLargeError,
    SerializationError,
    encoded_byte_size,
)

T = TypeVar("T")


@dataclass(slots=True)
class CacheEntry:
    """Result of a cache lookup distinguishing miss vs valid falsy/None cached values."""

    hit: bool
    value: Any = CACHE_MISS
    cached_at: str | None = None
    ttl_remaining: int | None = None


@dataclass(slots=True)
class ComputeResult:
    """Result of `CacheService.get_or_compute` including live cache metadata."""

    value: Any
    cached: bool
    cached_at: str | None = None
    ttl_remaining: int | None = None
    deduplicated: bool = False


class CacheService:
    """Reusable, AI-agnostic asynchronous Redis cache service."""

    def __init__(
        self,
        *,
        connection_manager: RedisConnectionManager | None = None,
        client_config: RedisClientConfig | None = None,
        redis_client: Any | None = None,
        key_builder: CacheKeyBuilder | None = None,
        policies: CachePolicyRegistry | None = None,
        serializer: CacheSerializer | None = None,
        metrics: CacheMetrics | None = None,
        max_value_bytes: int = 524_288,  # 512 KB default cap
        max_fallback_concurrency: int = 8,
        lock_ttl_ms: int = 30_000,
        lock_wait_timeout_s: float = 10.0,
    ) -> None:
        self.connection = connection_manager or RedisConnectionManager(
            config=client_config,
            injected_client=redis_client,
        )
        self.keys = key_builder or CacheKeyBuilder()
        self.policies = policies or CachePolicyRegistry()
        self.serializer: CacheSerializer = serializer or JsonEnvelopeSerializer()
        self.metrics = metrics or CacheMetrics()
        self.max_value_bytes = max(1024, int(max_value_bytes))
        self.lock_ttl_ms = max(1_000, int(lock_ttl_ms))
        self.lock_wait_timeout_s = max(0.0, float(lock_wait_timeout_s))

        self._single_flight = SingleFlight(metrics=self.metrics)
        self._fallback_semaphore = asyncio.Semaphore(max(1, int(max_fallback_concurrency)))

    @property
    def enabled(self) -> bool:
        return self.policies.global_enabled and self.connection.enabled

    @property
    def is_connected(self) -> bool:
        return self.connection.is_connected

    @property
    def last_error(self) -> str | None:
        return self.connection.last_error

    async def connect(self) -> bool:
        if not self.enabled:
            return False
        return await self.connection.connect()

    async def ping(self) -> bool:
        if not self.enabled:
            return False
        return await self.connection.ping()

    async def close(self) -> None:
        await self.connection.close()

    def _active_client(self, namespace: str | None = None) -> Any | None:
        if not self.policies.is_enabled(namespace):
            return None
        return self.connection.client

    def _key_prefix(self, key: str) -> str:
        parts = key.split(":")
        return ":".join(parts[:5]) if len(parts) >= 5 else key[:40]

    # ── Core Cache Operations ───────────────────────────────────────────────

    async def get_entry(
        self,
        key: str,
        *,
        namespace: str | None = None,
        record_miss: bool = True,
    ) -> CacheEntry:
        """Fetch value, cached_at timestamp, and remaining TTL in one pipeline when available."""
        client = self._active_client(namespace)
        if client is None:
            return CacheEntry(hit=False, value=CACHE_MISS)

        started = time.perf_counter()
        try:
            raw: Any
            ttl_remaining: int | None = None

            pipe_fn = getattr(client, "pipeline", None)
            if pipe_fn is not None:
                async with pipe_fn(transaction=False) as pipe:
                    pipe.get(key)
                    pipe.ttl(key)
                    raw, raw_ttl = await pipe.execute()
                if isinstance(raw_ttl, int) and raw_ttl >= 0:
                    ttl_remaining = raw_ttl
            else:
                raw = await client.get(key)
                ttl_fn = getattr(client, "ttl", None)
                if raw is not None and ttl_fn is not None:
                    raw_ttl = await ttl_fn(key)
                    if isinstance(raw_ttl, int) and raw_ttl >= 0:
                        ttl_remaining = raw_ttl

            latency_ms = (time.perf_counter() - started) * 1000.0
            self.connection.mark_healthy()

            if raw is None:
                if record_miss:
                    self.metrics.record_miss(namespace, latency_ms)
                log_cache_event(
                    logging.DEBUG,
                    "cache_miss",
                    namespace=namespace,
                    key_prefix=self._key_prefix(key),
                    latency_ms=latency_ms,
                )
                return CacheEntry(hit=False, value=CACHE_MISS)

            envelope = self.serializer.loads(raw)
            self.metrics.record_hit(namespace, latency_ms)
            log_cache_event(
                logging.DEBUG,
                "cache_hit",
                namespace=namespace,
                key_prefix=self._key_prefix(key),
                latency_ms=latency_ms,
                ttl_remaining=ttl_remaining,
            )
            return CacheEntry(
                hit=True,
                value=envelope.value,
                cached_at=envelope.cached_at,
                ttl_remaining=ttl_remaining,
            )
        except SerializationError as exc:
            self.metrics.record_read_failure()
            log_cache_event(
                logging.WARNING,
                "cache_corrupt_entry",
                namespace=namespace,
                key_prefix=self._key_prefix(key),
                error=str(exc),
            )
            # Evict unreadable entry best-effort so future reads recover
            try:
                await client.delete(key)
            except Exception:
                pass
            return CacheEntry(hit=False, value=CACHE_MISS)
        except Exception as exc:
            self.connection.mark_failure(exc)
            self.metrics.record_read_failure()
            log_cache_event(
                logging.WARNING,
                "cache_get_failed",
                namespace=namespace,
                key_prefix=self._key_prefix(key),
                error=type(exc).__name__,
            )
            return CacheEntry(hit=False, value=CACHE_MISS)

    async def get(
        self,
        key: str,
        default: Any = None,
        *,
        namespace: str | None = None,
    ) -> Any:
        """Return cached value or `default` on miss (pass `default=CACHE_MISS` to detect cached None)."""
        entry = await self.get_entry(key, namespace=namespace)
        return entry.value if entry.hit else default

    async def set(
        self,
        key: str,
        value: Any,
        ttl: int | None = None,
        *,
        namespace: str | None = None,
        apply_jitter: bool = True,
    ) -> bool:
        """Serialize and store a value in Redis with TTL and payload-size enforcement."""
        client = self._active_client(namespace)
        if client is None:
            return False

        resolved_ttl = self.policies.resolve_ttl(
            namespace=namespace,
            override_ttl=ttl,
            apply_jitter=apply_jitter,
        )
        if resolved_ttl <= 0:
            return False

        started = time.perf_counter()
        try:
            cached_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
            encoded = self.serializer.dumps(value, cached_at=cached_at)
            size_bytes = encoded_byte_size(encoded)
            if size_bytes > self.max_value_bytes:
                self.metrics.record_oversized_skip()
                log_cache_event(
                    logging.INFO,
                    "cache_write_skipped_oversized",
                    namespace=namespace,
                    key_prefix=self._key_prefix(key),
                    size_bytes=size_bytes,
                    max_bytes=self.max_value_bytes,
                )
                return False

            await client.set(key, encoded, ex=resolved_ttl)
            latency_ms = (time.perf_counter() - started) * 1000.0
            self.connection.mark_healthy()
            self.metrics.record_write_success(latency_ms)
            log_cache_event(
                logging.DEBUG,
                "cache_set",
                namespace=namespace,
                key_prefix=self._key_prefix(key),
                latency_ms=latency_ms,
                ttl=resolved_ttl,
                size_bytes=size_bytes,
            )
            return True
        except (SerializationError, PayloadTooLargeError) as exc:
            self.metrics.record_write_failure()
            log_cache_event(
                logging.WARNING,
                "cache_serialize_failed",
                namespace=namespace,
                key_prefix=self._key_prefix(key),
                error=str(exc),
            )
            return False
        except Exception as exc:
            self.connection.mark_failure(exc)
            self.metrics.record_write_failure()
            log_cache_event(
                logging.WARNING,
                "cache_set_failed",
                namespace=namespace,
                key_prefix=self._key_prefix(key),
                error=type(exc).__name__,
            )
            return False

    async def delete(self, *keys: str) -> int:
        if not keys:
            return 0
        client = self.connection.client
        if client is None:
            return 0
        try:
            removed = int(await client.delete(*keys))
            self.connection.mark_healthy()
            self.metrics.record_invalidation(removed)
            return removed
        except Exception as exc:
            self.connection.mark_failure(exc)
            log_cache_event(logging.WARNING, "cache_delete_failed", error=type(exc).__name__)
            return 0

    async def exists(self, key: str, *, namespace: str | None = None) -> bool:
        client = self._active_client(namespace)
        if client is None:
            return False
        try:
            res = await client.exists(key)
            self.connection.mark_healthy()
            return bool(res)
        except Exception as exc:
            self.connection.mark_failure(exc)
            return False

    async def ttl(self, key: str, *, namespace: str | None = None) -> int | None:
        client = self._active_client(namespace)
        if client is None:
            return None
        try:
            ttl_fn = getattr(client, "ttl", None)
            if ttl_fn is None:
                return None
            raw = await ttl_fn(key)
            self.connection.mark_healthy()
            return int(raw) if isinstance(raw, int) and raw >= 0 else None
        except Exception as exc:
            self.connection.mark_failure(exc)
            return None

    async def get_many(
        self,
        keys: Iterable[str],
        *,
        namespace: str | None = None,
    ) -> dict[str, Any]:
        """Batch-fetch multiple keys via MGET, returning only valid hits (preserving falsy values)."""
        key_list = list(keys)
        if not key_list:
            return {}
        client = self._active_client(namespace)
        if client is None:
            return {}

        started = time.perf_counter()
        try:
            mget_fn = getattr(client, "mget", None)
            if mget_fn is not None:
                raw_values = await mget_fn(key_list)
            else:
                raw_values = [await client.get(k) for k in key_list]

            latency_ms = (time.perf_counter() - started) * 1000.0
            self.connection.mark_healthy()

            results: dict[str, Any] = {}
            for k, raw in zip(key_list, raw_values):
                if raw is None:
                    self.metrics.record_miss(namespace)
                    continue
                try:
                    env = self.serializer.loads(raw)
                    results[k] = env.value
                    self.metrics.record_hit(namespace)
                except SerializationError:
                    self.metrics.record_read_failure()
            self.metrics.record_latency(latency_ms)
            return results
        except Exception as exc:
            self.connection.mark_failure(exc)
            self.metrics.record_read_failure()
            log_cache_event(logging.WARNING, "cache_mget_failed", namespace=namespace, error=type(exc).__name__)
            return {}

    async def set_many(
        self,
        items: dict[str, Any],
        ttl: int | None = None,
        *,
        namespace: str | None = None,
        apply_jitter: bool = True,
    ) -> int:
        """Batch-write multiple key/value pairs using a Redis pipeline when available."""
        if not items:
            return 0
        client = self._active_client(namespace)
        if client is None:
            return 0

        cached_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        prepared: list[tuple[str, bytes | str, int]] = []
        for k, v in items.items():
            resolved_ttl = self.policies.resolve_ttl(
                namespace=namespace,
                override_ttl=ttl,
                apply_jitter=apply_jitter,
            )
            if resolved_ttl <= 0:
                continue
            try:
                encoded = self.serializer.dumps(v, cached_at=cached_at)
                if encoded_byte_size(encoded) > self.max_value_bytes:
                    self.metrics.record_oversized_skip()
                    continue
                prepared.append((k, encoded, resolved_ttl))
            except SerializationError:
                self.metrics.record_write_failure()

        if not prepared:
            return 0

        started = time.perf_counter()
        try:
            pipe_fn = getattr(client, "pipeline", None)
            if pipe_fn is not None:
                async with pipe_fn(transaction=False) as pipe:
                    for k, encoded, item_ttl in prepared:
                        pipe.set(k, encoded, ex=item_ttl)
                    await pipe.execute()
            else:
                for k, encoded, item_ttl in prepared:
                    await client.set(k, encoded, ex=item_ttl)
            latency_ms = (time.perf_counter() - started) * 1000.0
            self.connection.mark_healthy()
            for _ in prepared:
                self.metrics.record_write_success()
            self.metrics.record_latency(latency_ms)
            return len(prepared)
        except Exception as exc:
            self.connection.mark_failure(exc)
            self.metrics.record_write_failure()
            log_cache_event(logging.WARNING, "cache_set_many_failed", namespace=namespace, error=type(exc).__name__)
            return 0

    async def invalidate_pattern(
        self,
        pattern: str,
        *,
        scan_count: int = 100,
        max_keys: int = 1000,
    ) -> int:
        """Delete keys matching `pattern` using bounded SCAN + UNLINK/DELETE (never KEYS or FLUSHALL)."""
        client = self.connection.client
        if client is None:
            return 0

        deleted_total = 0
        scanned_matches: list[str] = []
        try:
            scan_iter = getattr(client, "scan_iter", None)
            if scan_iter is not None:
                async for matched_key in scan_iter(match=pattern, count=scan_count):
                    key_str = (
                        matched_key.decode("utf-8", errors="ignore")
                        if isinstance(matched_key, (bytes, bytearray))
                        else str(matched_key)
                    )
                    scanned_matches.append(key_str)
                    if len(scanned_matches) >= max_keys:
                        break
            else:
                scan_fn = getattr(client, "scan", None)
                if scan_fn is None:
                    return 0
                cursor = 0
                while True:
                    cursor, batch = await scan_fn(cursor=cursor, match=pattern, count=scan_count)
                    for matched_key in batch:
                        key_str = (
                            matched_key.decode("utf-8", errors="ignore")
                            if isinstance(matched_key, (bytes, bytearray))
                            else str(matched_key)
                        )
                        scanned_matches.append(key_str)
                        if len(scanned_matches) >= max_keys:
                            break
                    if cursor == 0 or len(scanned_matches) >= max_keys:
                        break

            # Delete in bounded chunks using UNLINK if available, else DELETE
            delete_fn = getattr(client, "unlink", None) or client.delete
            for start in range(0, len(scanned_matches), 100):
                chunk = scanned_matches[start : start + 100]
                if chunk:
                    deleted_total += int(await delete_fn(*chunk))

            self.connection.mark_healthy()
            self.metrics.record_invalidation(deleted_total)
            log_cache_event(
                logging.INFO,
                "cache_pattern_invalidated",
                key_prefix=pattern[:64],
                deleted=deleted_total,
            )
            return deleted_total
        except Exception as exc:
            self.connection.mark_failure(exc)
            log_cache_event(logging.WARNING, "cache_invalidate_pattern_failed", error=type(exc).__name__)
            return deleted_total

    # ── Cache-Aside + Stampede Protection ───────────────────────────────────

    async def get_or_compute(
        self,
        *,
        key: str,
        compute_fn: Callable[[], Awaitable[T]],
        ttl: int | None = None,
        namespace: str | None = None,
        force_refresh: bool = False,
        should_cache: Callable[[T], bool] | None = None,
        use_distributed_lock: bool = True,
        lock_ttl_ms: int | None = None,
        lock_wait_timeout_s: float | None = None,
        apply_jitter: bool = True,
        limit_fallback_concurrency: bool = True,
    ) -> ComputeResult:
        """Execute cache-aside with in-process SingleFlight + optional Redis DistributedLock."""
        cache_active = self.policies.is_enabled(namespace)

        # 1. Fast-path cache lookup
        if cache_active and not force_refresh:
            entry = await self.get_entry(key, namespace=namespace)
            if entry.hit:
                return ComputeResult(
                    value=entry.value,
                    cached=True,
                    cached_at=entry.cached_at,
                    ttl_remaining=entry.ttl_remaining,
                    deduplicated=False,
                )

        async def _compute_under_protection() -> ComputeResult:
            client = self._active_client(namespace) if cache_active else None
            lock: DistributedLock | None = None

            # 2. Cross-worker distributed lock when Redis is connected
            if use_distributed_lock and client is not None:
                lock = DistributedLock(
                    client,
                    f"lock:{key}",
                    ttl_ms=lock_ttl_ms or self.lock_ttl_ms,
                    wait_timeout_s=(
                        lock_wait_timeout_s
                        if lock_wait_timeout_s is not None
                        else self.lock_wait_timeout_s
                    ),
                    auto_renew=True,
                    metrics=self.metrics,
                )
                try:
                    acquired = await lock.acquire()
                    # Recheck cache after acquiring/waiting for lock (another worker may have populated it)
                    if not force_refresh:
                        recheck = await self.get_entry(key, namespace=namespace, record_miss=False)
                        if recheck.hit:
                            self.metrics.record_duplicate_prevented()
                            if acquired:
                                await lock.release()
                            return ComputeResult(
                                value=recheck.value,
                                cached=True,
                                cached_at=recheck.cached_at,
                                ttl_remaining=recheck.ttl_remaining,
                                deduplicated=True,
                            )
                except Exception as exc:
                    self.connection.mark_failure(exc)
                    lock = None

            try:
                # 3. Bound expensive fallback concurrency when Redis is unavailable
                if limit_fallback_concurrency and client is None:
                    async with self._fallback_semaphore:
                        computed = await compute_fn()
                else:
                    computed = await compute_fn()

                # 4. Validate and store only valid successful results
                allow_store = True if should_cache is None else bool(should_cache(computed))
                if cache_active and allow_store:
                    await self.set(
                        key,
                        computed,
                        ttl=ttl,
                        namespace=namespace,
                        apply_jitter=apply_jitter,
                    )

                return ComputeResult(
                    value=computed,
                    cached=False,
                    cached_at=None,
                    ttl_remaining=None,
                    deduplicated=False,
                )
            finally:
                if lock is not None and lock.acquired:
                    await lock.release()

        sf_key = f"{key}:refresh" if force_refresh else key
        result, deduplicated = await self._single_flight.run(sf_key, _compute_under_protection)
        if deduplicated:
            return ComputeResult(
                value=result.value,
                cached=result.cached,
                cached_at=result.cached_at,
                ttl_remaining=result.ttl_remaining,
                deduplicated=True,
            )
        return result

    async def health_snapshot(self) -> dict[str, Any]:
        """Return live connectivity, Redis memory/eviction stats, policies, and metrics."""
        server_stats = await self.connection.server_stats() if self.is_connected else {}
        if server_stats.get("evicted_keys") is not None:
            self.metrics.record_evictions(int(server_stats["evicted_keys"]))
        return {
            "enabled": self.enabled,
            "connected": self.is_connected,
            "error": self.last_error,
            "policies": self.policies.as_dict(),
            "metrics": self.metrics.snapshot(),
            "redis_server": server_stats,
        }
