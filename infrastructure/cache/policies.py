"""Centralized cache policy configuration with global/per-module switches and TTL jitter."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

DEFAULT_CACHE_POLICIES: dict[str, dict[str, Any]] = {
    "intent": {"enabled": True, "ttl": 86400},
    "crawl": {"enabled": True, "ttl": 21600},
    "entity": {"enabled": True, "ttl": 86400},
    "embedding": {"enabled": True, "ttl": 172800},
    "rerank": {"enabled": True, "ttl": 86400},
    "recommendation": {"enabled": True, "ttl": 300},
    "query": {"enabled": True, "ttl": 3600},
    "retrieval": {"enabled": True, "ttl": 600},
}


@dataclass(slots=True)
class CachePolicy:
    namespace: str
    enabled: bool
    ttl: int


class CachePolicyRegistry:
    """Manages global and per-module cache enablement, TTLs, and anti-stampede TTL jitter."""

    def __init__(
        self,
        *,
        global_enabled: bool = True,
        policies: dict[str, dict[str, Any]] | None = None,
        jitter_ratio: float = 0.05,
        default_ttl: int = 3600,
    ) -> None:
        self.global_enabled = bool(global_enabled)
        self.jitter_ratio = max(0.0, min(0.5, float(jitter_ratio)))
        self.default_ttl = max(1, int(default_ttl))
        self._policies: dict[str, CachePolicy] = {}

        merged = {k: dict(v) for k, v in DEFAULT_CACHE_POLICIES.items()}
        if policies:
            for name, cfg in policies.items():
                entry = merged.setdefault(name, {"enabled": True, "ttl": self.default_ttl})
                entry.update(cfg)

        for name, cfg in merged.items():
            self._policies[name] = CachePolicy(
                namespace=name,
                enabled=bool(cfg.get("enabled", True)),
                ttl=max(0, int(cfg.get("ttl", self.default_ttl))),
            )

    def get(self, namespace: str) -> CachePolicy:
        policy = self._policies.get(namespace)
        if policy is None:
            return CachePolicy(
                namespace=namespace,
                enabled=self.global_enabled,
                ttl=self.default_ttl,
            )
        return CachePolicy(
            namespace=policy.namespace,
            enabled=self.global_enabled and policy.enabled and policy.ttl > 0,
            ttl=policy.ttl,
        )

    def is_enabled(self, namespace: str | None = None) -> bool:
        if not self.global_enabled:
            return False
        if namespace is None:
            return True
        return self.get(namespace).enabled

    def resolve_ttl(
        self,
        *,
        namespace: str | None = None,
        override_ttl: int | None = None,
        apply_jitter: bool = True,
    ) -> int:
        if override_ttl is not None:
            base = max(0, int(override_ttl))
        elif namespace is not None:
            base = self.get(namespace).ttl
        else:
            base = self.default_ttl

        if base <= 0:
            return 0
        if not apply_jitter or self.jitter_ratio <= 0.0:
            return base
        return apply_ttl_jitter(base, self.jitter_ratio)

    def as_dict(self) -> dict[str, dict[str, Any]]:
        return {
            name: {
                "enabled": self.global_enabled and pol.enabled,
                "ttl": pol.ttl,
            }
            for name, pol in self._policies.items()
        }


def apply_ttl_jitter(ttl_seconds: int, jitter_ratio: float = 0.05) -> int:
    """Apply symmetric bounded jitter to TTL to spread out expirations."""
    if ttl_seconds <= 1 or jitter_ratio <= 0.0:
        return max(1, int(ttl_seconds))
    delta = int(round(ttl_seconds * min(0.5, max(0.0, jitter_ratio))))
    if delta <= 0:
        return ttl_seconds
    return max(1, ttl_seconds + random.randint(-delta, delta))


def validate_redis_settings(
    *,
    enabled: bool,
    redis_url: str | None,
    max_connections: int,
    connect_timeout: float,
    socket_timeout: float,
    max_value_bytes: int,
    jitter_ratio: float,
) -> list[str]:
    """Validate cache & Redis settings at startup; returns list of configuration errors."""
    errors: list[str] = []
    if max_connections < 1:
        errors.append("REDIS_MAX_CONNECTIONS must be >= 1.")
    if connect_timeout <= 0:
        errors.append("REDIS_CONNECT_TIMEOUT must be > 0.")
    if socket_timeout <= 0:
        errors.append("REDIS_SOCKET_TIMEOUT must be > 0.")
    if max_value_bytes < 1024:
        errors.append("CACHE_MAX_VALUE_BYTES must be >= 1024.")
    if not (0.0 <= jitter_ratio <= 0.5):
        errors.append("CACHE_TTL_JITTER_RATIO must be between 0.0 and 0.5.")
    if enabled and redis_url:
        parsed = urlparse(redis_url)
        if parsed.scheme not in ("redis", "rediss", "unix"):
            errors.append(
                f"REDIS_URL has unsupported scheme '{parsed.scheme}'; expected redis://, rediss://, or unix://."
            )
    return errors
