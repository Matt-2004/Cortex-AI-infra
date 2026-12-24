"""Real Redis integration tests (executed when `redis` package + live Redis server are available).

Run against local Docker Redis:
  docker compose -f docker-compose.yaml -f docker-compose.local.yaml up -d redis
  REDIS_TEST_URL=redis://127.0.0.1:6379/15 pytest tests/integration/test_redis_integration.py -v
"""

from __future__ import annotations

import asyncio
import importlib.util
import os

import pytest

from infrastructure.cache import (
    CACHE_MISS,
    CacheKeyBuilder,
    CachePolicyRegistry,
    CacheService,
    DistributedLock,
    RedisClientConfig,
)

REDIS_TEST_URL = os.getenv("REDIS_TEST_URL") or os.getenv("REDIS_URL")


def _can_run_live_redis() -> bool:
    return bool(REDIS_TEST_URL and importlib.util.find_spec("redis") is not None)


@pytest.mark.skipif(
    not _can_run_live_redis(),
    reason="Requires `redis` package installed and REDIS_TEST_URL / REDIS_URL pointing to a running Redis server.",
)
@pytest.mark.asyncio
async def test_live_redis_cache_lifecycle_ttl_locks_and_scan_invalidation() -> None:
    cache = CacheService(
        client_config=RedisClientConfig(enabled=True, url=REDIS_TEST_URL, max_connections=10),
        key_builder=CacheKeyBuilder(environment="test"),
        policies=CachePolicyRegistry(global_enabled=True, jitter_ratio=0.0),
    )
    connected = await cache.connect()
    if not connected:
        pytest.skip(f"Live Redis server unreachable at {REDIS_TEST_URL}: {cache.last_error}")

    prefix = "cortex:test:it-tenant:intent:v1"
    try:
        # 1. Basic set/get/TTL + sentinel vs None/False
        k1 = f"{prefix}:basic"
        assert await cache.set(k1, {"intent": "policy questions", "confidence": 0.96}, ttl=30) is True
        entry = await cache.get_entry(k1)
        assert entry.hit is True
        assert entry.value["intent"] == "policy questions"
        assert entry.cached_at is not None
        assert entry.ttl_remaining is not None and 1 <= entry.ttl_remaining <= 30

        k_false = f"{prefix}:false"
        assert await cache.set(k_false, False, ttl=30) is True
        assert await cache.get(k_false, default=CACHE_MISS) is False

        # 2. Batch set_many / get_many
        batch = {f"{prefix}:b1": 1, f"{prefix}:b2": 2}
        assert await cache.set_many(batch, ttl=30) == 2
        fetched = await cache.get_many(list(batch.keys()))
        assert fetched == batch

        # 3. TTL expiration
        k_exp = f"{prefix}:exp"
        assert await cache.set(k_exp, {"short": True}, ttl=1) is True
        await asyncio.sleep(1.2)
        assert (await cache.get_entry(k_exp)).hit is False

        # 4. Real Lua atomic distributed lock ownership
        lock_key = f"lock:{prefix}:dist"
        l1 = DistributedLock(cache.connection.client, lock_key, ttl_ms=2000, wait_timeout_s=0.1, auto_renew=False)
        l2 = DistributedLock(cache.connection.client, lock_key, ttl_ms=2000, wait_timeout_s=0.05, auto_renew=False)
        assert await l1.try_acquire() is True
        assert await l2.try_acquire() is False
        assert await l1.release() is True
        assert await l2.try_acquire() is True
        assert await l2.release() is True

        # 5. Bounded SCAN invalidation cleans up all test keys
        deleted = await cache.invalidate_pattern(f"{prefix}:*")
        assert deleted >= 4
        assert await cache.exists(k1) is False
    finally:
        await cache.invalidate_pattern(f"{prefix}:*")
        await cache.close()
