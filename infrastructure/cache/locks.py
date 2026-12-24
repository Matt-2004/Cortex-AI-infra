"""Stampede protection: in-process SingleFlight deduplication and atomic Redis DistributedLock."""

from __future__ import annotations

import asyncio
import logging
import random
import time
import uuid
from contextlib import suppress
from typing import Any, Awaitable, Callable, TypeVar

from .metrics import CacheMetrics, log_cache_event

T = TypeVar("T")

# Atomic ownership-checked lock release: only deletes if the stored token matches ARGV[1]
_LUA_RELEASE_LOCK = """
if redis.call("GET", KEYS[1]) == ARGV[1] then
    return redis.call("DEL", KEYS[1])
else
    return 0
end
"""

# Atomic ownership-checked lock extension: only refreshes TTL if caller still owns the lock
_LUA_EXTEND_LOCK = """
if redis.call("GET", KEYS[1]) == ARGV[1] then
    return redis.call("PEXPIRE", KEYS[1], ARGV[2])
else
    return 0
end
"""


class SingleFlight:
    """Coalesces concurrent identical async operations inside a single worker process."""

    def __init__(self, *, metrics: CacheMetrics | None = None) -> None:
        self._inflight: dict[str, asyncio.Future[Any]] = {}
        self._metrics = metrics

    async def run(self, key: str, coro_factory: Callable[[], Awaitable[T]]) -> tuple[T, bool]:
        existing = self._inflight.get(key)
        if existing is not None:
            if self._metrics is not None:
                self._metrics.record_duplicate_prevented()
            return await asyncio.shield(existing), True

        loop = asyncio.get_running_loop()
        future: asyncio.Future[Any] = loop.create_future()
        self._inflight[key] = future
        try:
            result = await coro_factory()
            if not future.done():
                future.set_result(result)
            return result, False
        except BaseException as exc:
            if not future.done():
                future.set_exception(exc)
                # Prevent "Future exception was never retrieved" when no other waiter exists
                future.exception()
            raise
        finally:
            self._inflight.pop(key, None)


class DistributedLock:
    """Atomic Redis distributed lock with unique owner token, Lua release, and renewal watchdog."""

    def __init__(
        self,
        redis_client: Any,
        lock_key: str,
        *,
        ttl_ms: int = 30_000,
        wait_timeout_s: float = 10.0,
        poll_interval_s: float = 0.05,
        auto_renew: bool = True,
        metrics: CacheMetrics | None = None,
    ) -> None:
        self._client = redis_client
        self.lock_key = lock_key
        self.ttl_ms = max(1_000, int(ttl_ms))
        self.wait_timeout_s = max(0.0, float(wait_timeout_s))
        self.poll_interval_s = max(0.01, float(poll_interval_s))
        self.auto_renew = auto_renew
        self._metrics = metrics

        self.token: str = uuid.uuid4().hex
        self._acquired: bool = False
        self._watchdog_task: asyncio.Task[None] | None = None

    @property
    def acquired(self) -> bool:
        return self._acquired

    async def try_acquire(self) -> bool:
        """Attempt a single non-blocking atomic lock acquisition (`SET key token NX PX ttl_ms`)."""
        ok = await self._client.set(self.lock_key, self.token, nx=True, px=self.ttl_ms)
        if ok:
            self._acquired = True
            if self._metrics is not None:
                self._metrics.record_lock_acquired()
            if self.auto_renew:
                self._start_watchdog()
            return True
        return False

    async def acquire(self) -> bool:
        """Acquire the distributed lock within `wait_timeout_s` using bounded jittered polling."""
        deadline = time.monotonic() + self.wait_timeout_s
        contended = False
        while True:
            if await self.try_acquire():
                return True
            if not contended:
                contended = True
                if self._metrics is not None:
                    self._metrics.record_lock_contention()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if self._metrics is not None:
                    self._metrics.record_lock_timeout()
                log_cache_event(
                    logging.WARNING,
                    "lock_timeout",
                    key_prefix=self.lock_key[:48],
                    wait_timeout_s=self.wait_timeout_s,
                )
                return False
            sleep_s = min(remaining, self.poll_interval_s * random.uniform(0.75, 1.35))
            await asyncio.sleep(sleep_s)

    async def extend(self, ttl_ms: int | None = None) -> bool:
        """Atomically extend lock TTL only if this instance still owns `self.token`."""
        if not self._acquired:
            return False
        new_ttl = max(1_000, int(ttl_ms or self.ttl_ms))
        eval_fn = getattr(self._client, "eval", None)
        if eval_fn is not None:
            res = await eval_fn(_LUA_EXTEND_LOCK, 1, self.lock_key, self.token, new_ttl)
            still_owned = bool(res)
            if not still_owned:
                self._acquired = False
            return still_owned

        # Fallback for simple test doubles without Lua `eval`
        current = await self._client.get(self.lock_key)
        if _decode_token(current) != self.token:
            self._acquired = False
            return False
        pexpire = getattr(self._client, "pexpire", None)
        if pexpire is not None:
            await pexpire(self.lock_key, new_ttl)
        return True

    async def release(self) -> bool:
        """Atomically release lock ONLY if our unique owner token still matches."""
        await self._stop_watchdog()
        if not self._acquired:
            return False
        self._acquired = False

        try:
            eval_fn = getattr(self._client, "eval", None)
            if eval_fn is not None:
                res = await eval_fn(_LUA_RELEASE_LOCK, 1, self.lock_key, self.token)
                return bool(res)

            # Fallback for test doubles implementing get/delete without Lua `eval`
            current = await self._client.get(self.lock_key)
            if _decode_token(current) == self.token:
                await self._client.delete(self.lock_key)
                return True
            return False
        except Exception as exc:
            log_cache_event(
                logging.WARNING,
                "lock_release_failed",
                key_prefix=self.lock_key[:48],
                error=type(exc).__name__,
            )
            return False

    def _start_watchdog(self) -> None:
        if self._watchdog_task is not None:
            return
        interval_s = max(0.5, (self.ttl_ms / 1000.0) / 3.0)

        async def _renew_loop() -> None:
            while self._acquired:
                await asyncio.sleep(interval_s)
                if not self._acquired:
                    break
                try:
                    ok = await self.extend(self.ttl_ms)
                    if not ok:
                        break
                except Exception:
                    break

        self._watchdog_task = asyncio.create_task(_renew_loop())

    async def _stop_watchdog(self) -> None:
        task = self._watchdog_task
        self._watchdog_task = None
        if task is not None:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    async def __aenter__(self) -> DistributedLock:
        await self.acquire()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.release()


def _decode_token(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, (bytes, bytearray)):
        return val.decode("utf-8", errors="ignore")
    return str(val)
