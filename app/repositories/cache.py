"""
cache.py: configuration-wired factory for the centralized `infrastructure.cache.CacheService`.

Avoids duplicating caching logic; all Redis pooling, serialization, key building, locking,
and metrics live in `infrastructure/cache/`.
"""

from __future__ import annotations

from typing import Any

from app.core import config
from app.core.logs import log
from infrastructure.cache import (
    CACHE_MISS,
    CacheKeyBuilder,
    CachePolicyRegistry,
    CacheService,
    RedisClientConfig,
    validate_redis_settings,
)


def build_cache_service(
    *,
    redis_client: Any | None = None,
    redis_url: str | None = None,
    enabled: bool | None = None,
    policies_override: dict[str, dict[str, Any]] | None = None,
    environment: str | None = None,
    jitter_ratio: float | None = None,
    max_value_bytes: int | None = None,
) -> CacheService:
    """Construct the process-shared CacheService from centralized environment settings."""
    effective_url = config.REDIS_URL if redis_url is None else redis_url
    effective_enabled = (
        (config.REDIS_ENABLED if enabled is None else enabled)
        if redis_client is None
        else (True if enabled is None else enabled)
    )
    effective_jitter = config.CACHE_TTL_JITTER_RATIO if jitter_ratio is None else jitter_ratio
    effective_max_bytes = config.CACHE_MAX_VALUE_BYTES if max_value_bytes is None else max_value_bytes

    validation_errors = validate_redis_settings(
        enabled=effective_enabled,
        redis_url=effective_url,
        max_connections=config.REDIS_MAX_CONNECTIONS,
        connect_timeout=config.REDIS_CONNECT_TIMEOUT,
        socket_timeout=config.REDIS_SOCKET_TIMEOUT,
        max_value_bytes=effective_max_bytes,
        jitter_ratio=effective_jitter,
    )
    for err in validation_errors:
        log.warning("Invalid Redis/cache configuration: %s", err)

    client_cfg = RedisClientConfig(
        enabled=effective_enabled and not validation_errors,
        url=effective_url,
        max_connections=config.REDIS_MAX_CONNECTIONS,
        connect_timeout=config.REDIS_CONNECT_TIMEOUT,
        socket_timeout=config.REDIS_SOCKET_TIMEOUT,
        ssl_cert_reqs=config.REDIS_SSL_CERT_REQS,
        failure_cooldown_s=config.REDIS_FAILURE_COOLDOWN_SECONDS,
    )
    merged_policies = {k: dict(v) for k, v in config.CACHE_POLICIES.items()}
    if policies_override:
        for ns, cfg in policies_override.items():
            merged_policies.setdefault(ns, {}).update(cfg)

    policy_registry = CachePolicyRegistry(
        global_enabled=effective_enabled and not validation_errors,
        policies=merged_policies,
        jitter_ratio=effective_jitter,
    )
    key_builder = CacheKeyBuilder(environment=environment or config.APP_ENV)

    return CacheService(
        client_config=client_cfg,
        redis_client=redis_client,
        key_builder=key_builder,
        policies=policy_registry,
        max_value_bytes=effective_max_bytes,
        max_fallback_concurrency=config.CACHE_MAX_FALLBACK_CONCURRENCY,
        lock_ttl_ms=config.CACHE_LOCK_TTL_MS,
        lock_wait_timeout_s=config.CACHE_LOCK_WAIT_TIMEOUT_SECONDS,
    )


__all__ = [
    "CACHE_MISS",
    "CacheService",
    "build_cache_service",
]
