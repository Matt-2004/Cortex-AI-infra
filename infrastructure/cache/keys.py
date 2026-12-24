"""Centralized deterministic cache key builder following:
`cortex:{environment}:{tenant}:{namespace}:{version}:{fingerprint}`
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

_SAFE_SEGMENT_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def _sanitize_segment(value: str | None, *, default: str) -> str:
    raw = (value or "").strip()
    if not raw:
        return default
    cleaned = _SAFE_SEGMENT_RE.sub("_", raw).strip("._-")
    return (cleaned or default)[:64].lower()


def compute_fingerprint(payload: Any, *, length: int = 32) -> str:
    """Compute a deterministic SHA-256 hex digest over arbitrary JSON-compatible inputs."""
    canonical = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:length]


class CacheKeyBuilder:
    """Generates environment- and tenant-isolated deterministic cache keys across all AI modules."""

    PREFIX = "cortex"

    def __init__(self, *, environment: str = "production") -> None:
        self.environment = _sanitize_segment(environment, default="production")

    def build(
        self,
        *,
        namespace: str,
        version: str,
        payload: Any,
        tenant: str | None = None,
        fingerprint_length: int = 32,
    ) -> str:
        """Build `cortex:{env}:{tenant}:{namespace}:{version}:{sha256}` without leaking raw inputs."""
        env_seg = self.environment
        tenant_seg = _sanitize_segment(tenant, default="default")
        ns_seg = _sanitize_segment(namespace, default="general")
        ver_seg = _sanitize_segment(version, default="v1")
        digest = compute_fingerprint(payload, length=fingerprint_length)
        return f"{self.PREFIX}:{env_seg}:{tenant_seg}:{ns_seg}:{ver_seg}:{digest}"

    def namespace_pattern(
        self,
        *,
        namespace: str,
        tenant: str | None = None,
        version: str | None = None,
    ) -> str:
        """Build a bounded SCAN match pattern for targeted namespace invalidation."""
        env_seg = self.environment
        tenant_seg = _sanitize_segment(tenant, default="*") if tenant != "*" else "*"
        ns_seg = _sanitize_segment(namespace, default="*") if namespace != "*" else "*"
        ver_seg = _sanitize_segment(version, default="*") if version and version != "*" else "*"
        return f"{self.PREFIX}:{env_seg}:{tenant_seg}:{ns_seg}:{ver_seg}:*"

    # ── Existing AI Modules ─────────────────────────────────────────────────

    def intent_key(
        self,
        *,
        text: str,
        context: dict[str, Any] | None,
        model_version: str,
        preprocessing_version: str,
        config_version: str,
        confidence_threshold: float,
        llm_fallback_enabled: bool,
        llm_model: str,
        prompt_version: str = "prompt-v1",
        tenant: str | None = None,
    ) -> str:
        """Exact-match multilingual intent key; never exposes raw user query in Redis key."""
        relevant_ctx: dict[str, Any] = {}
        if isinstance(context, dict):
            for field in (
                "turns",
                "history",
                "previous_query",
                "last_query",
                "previous_intent",
                "last_intent",
                "language",
            ):
                if field in context and context[field] is not None:
                    relevant_ctx[field] = context[field]

        # Preserve exact input text (trimmed edges only) so semantically distinct queries stay separate
        payload = {
            "text": (text or "").strip(),
            "context": relevant_ctx,
            "model_version": model_version,
            "preprocessing_version": preprocessing_version,
            "config_version": config_version,
            "confidence_threshold": round(float(confidence_threshold), 6),
            "llm_fallback_enabled": bool(llm_fallback_enabled),
            "llm_model": llm_model if llm_fallback_enabled else "",
            "prompt_version": prompt_version,
        }
        return self.build(
            namespace="intent",
            version=model_version,
            payload=payload,
            tenant=tenant,
        )

    def crawl_key(
        self,
        *,
        normalized_url: str,
        crawl_config: dict[str, Any],
        extraction_config: dict[str, Any],
        extraction_version: str,
        tenant: str | None = None,
    ) -> str:
        """Web crawl key incorporating normalized URL (with query params), crawl & extraction configs."""
        payload = {
            "url": normalized_url,
            "crawl_config": crawl_config,
            "extraction_config": extraction_config,
            "extraction_version": extraction_version,
        }
        return self.build(
            namespace="crawl",
            version=extraction_version,
            payload=payload,
            tenant=tenant or "public",
        )

    # ── Future Recommendation / Retrieval / Entity Namespaces ───────────────

    def query_key(
        self,
        *,
        query: str,
        version: str,
        tenant: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> str:
        return self.build(
            namespace="query",
            version=version,
            payload={"query": query.strip(), "extra": extra or {}},
            tenant=tenant,
        )

    def embedding_key(
        self,
        *,
        text: str,
        model_version: str,
        dimensions: int,
        tenant: str | None = None,
        input_type: str = "query",
    ) -> str:
        return self.build(
            namespace="embedding",
            version=model_version,
            payload={"text": text.strip(), "dimensions": dimensions, "input_type": input_type},
            tenant=tenant,
        )

    def retrieval_key(
        self,
        *,
        query_payload: dict[str, Any],
        catalog_version: str,
        tenant: str | None = None,
    ) -> str:
        return self.build(
            namespace="retrieval",
            version=catalog_version,
            payload=query_payload,
            tenant=tenant,
        )

    def rerank_key(
        self,
        *,
        query: str,
        candidate_ids: list[str],
        model_version: str,
        tenant: str | None = None,
    ) -> str:
        return self.build(
            namespace="rerank",
            version=model_version,
            payload={"query": query.strip(), "candidates": candidate_ids},
            tenant=tenant,
        )

    def recommendation_key(
        self,
        *,
        query_payload: dict[str, Any],
        catalog_version: str,
        tenant: str | None = None,
    ) -> str:
        return self.build(
            namespace="recommendation",
            version=catalog_version,
            payload=query_payload,
            tenant=tenant,
        )

    def entity_key(
        self,
        *,
        entity_id: str,
        schema_version: str,
        tenant: str | None = None,
    ) -> str:
        return self.build(
            namespace="entity",
            version=schema_version,
            payload={"entity_id": entity_id},
            tenant=tenant,
        )
