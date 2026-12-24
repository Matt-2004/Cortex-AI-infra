"""Shared asynchronous Redis connection pool manager (`redis.asyncio`)."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

from .metrics import log_cache_event


@dataclass(slots=True)
class RedisClientConfig:
    enabled: bool = True
    url: str | None = None
    max_connections: int = 50
    connect_timeout: float = 2.0
    socket_timeout: float = 2.0
    health_check_interval: int = 30
    retry_on_timeout: bool = True
    decode_responses: bool = False  # False supports both UTF-8 JSON and binary serializers seamlessly
    ssl_cert_reqs: str | None = None  # e.g. "required" for remote TLS rediss://
    failure_cooldown_s: float = 5.0


class RedisConnectionManager:
    """Manages one shared `redis.asyncio.ConnectionPool` + client per application process."""

    def __init__(
        self,
        config: RedisClientConfig | None = None,
        *,
        injected_client: Any | None = None,
    ) -> None:
        self.config = config or RedisClientConfig()
        self._pool: Any | None = None
        self._client: Any | None = injected_client
        self._injected: bool = injected_client is not None
        self._connected: bool = injected_client is not None
        self._last_error: str | None = None
        self._cooldown_until: float = 0.0

    @property
    def enabled(self) -> bool:
        return bool(self.config.enabled and (self.config.url or self._injected))

    @property
    def is_connected(self) -> bool:
        return self._connected and self._client is not None

    @property
    def last_error(self) -> str | None:
        return self._last_error

    @property
    def client(self) -> Any | None:
        if not self.enabled:
            return None
        if self._client is None:
            return None
        if not self._injected and time.monotonic() < self._cooldown_until:
            return None
        return self._client

    def mark_failure(self, exc: Exception) -> None:
        self._connected = False
        self._last_error = f"{type(exc).__name__}: {exc}"
        if not self._injected and self.config.failure_cooldown_s > 0:
            self._cooldown_until = time.monotonic() + self.config.failure_cooldown_s

    def mark_healthy(self) -> None:
        self._connected = True
        self._last_error = None
        self._cooldown_until = 0.0

    async def connect(self) -> bool:
        """Create the shared connection pool and verify connectivity via PING."""
        if not self.enabled:
            self._connected = False
            self._last_error = None
            return False

        if self._client is not None:
            return await self.ping()

        try:
            import redis.asyncio as aioredis
        except ImportError:
            self._connected = False
            self._last_error = "redis package is not installed"
            log_cache_event(logging.WARNING, "redis_package_missing", error=self._last_error)
            return False

        try:
            url = self.config.url or ""
            pool_kwargs: dict[str, Any] = {
                "max_connections": self.config.max_connections,
                "socket_connect_timeout": self.config.connect_timeout,
                "socket_timeout": self.config.socket_timeout,
                "health_check_interval": self.config.health_check_interval,
                "retry_on_timeout": self.config.retry_on_timeout,
                "decode_responses": self.config.decode_responses,
            }
            parsed = urlparse(url)
            if parsed.scheme == "rediss" and self.config.ssl_cert_reqs:
                pool_kwargs["ssl_cert_reqs"] = self.config.ssl_cert_reqs

            self._pool = aioredis.ConnectionPool.from_url(url, **pool_kwargs)
            self._client = aioredis.Redis(connection_pool=self._pool)
            ok = await self.ping()
            if ok:
                log_cache_event(
                    logging.INFO,
                    "redis_connected",
                    max_connections=self.config.max_connections,
                    tls=(parsed.scheme == "rediss"),
                )
            return ok
        except Exception as exc:
            self.mark_failure(exc)
            log_cache_event(logging.WARNING, "redis_connect_failed", error=type(exc).__name__)
            return False

    async def ping(self) -> bool:
        if self._client is None:
            return False
        try:
            started = time.perf_counter()
            await self._client.ping()
            self.mark_healthy()
            log_cache_event(
                logging.DEBUG,
                "redis_ping_ok",
                latency_ms=(time.perf_counter() - started) * 1000.0,
            )
            return True
        except Exception as exc:
            self.mark_failure(exc)
            log_cache_event(logging.WARNING, "redis_ping_failed", error=type(exc).__name__)
            return False

    async def server_stats(self) -> dict[str, Any]:
        """Query Redis INFO memory/stats safely for observability (returns empty dict on error)."""
        if self._client is None:
            return {}
        info_fn = getattr(self._client, "info", None)
        if info_fn is None:
            return {}
        try:
            mem = await info_fn("memory")
            stats = await info_fn("stats")
            return {
                "used_memory_bytes": mem.get("used_memory"),
                "used_memory_human": mem.get("used_memory_human"),
                "maxmemory_bytes": mem.get("maxmemory"),
                "evicted_keys": stats.get("evicted_keys", 0),
                "keyspace_hits": stats.get("keyspace_hits", 0),
                "keyspace_misses": stats.get("keyspace_misses", 0),
            }
        except Exception:
            return {}

    async def close(self) -> None:
        """Close Redis client and disconnect the shared connection pool cleanly."""
        client = self._client
        pool = self._pool
        self._client = None
        self._pool = None
        self._connected = False

        if client is not None:
            try:
                close_fn = getattr(client, "aclose", None) or getattr(client, "close", None)
                if close_fn is not None:
                    res = close_fn()
                    if hasattr(res, "__await__"):
                        await res
            except Exception as exc:
                log_cache_event(logging.WARNING, "redis_close_failed", error=type(exc).__name__)

        if pool is not None:
            try:
                disc = getattr(pool, "disconnect", None)
                if disc is not None:
                    res = disc()
                    if hasattr(res, "__await__"):
                        await res
            except Exception as exc:
                log_cache_event(logging.WARNING, "redis_pool_disconnect_failed", error=type(exc).__name__)
