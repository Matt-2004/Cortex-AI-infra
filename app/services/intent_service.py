"""
intent_service.py: application service wrapping the 5-stage multilingual intent classifier
with centralized Redis cache-aside, stampede protection, and versioned keys.
"""

from __future__ import annotations

import asyncio
import inspect
from typing import Any

from app.core import config
from app.core.errors import InferenceServiceError, ModelUnavailableError, ValidationServiceError
from app.core.logs import log
from infrastructure.cache import CacheKeyBuilder, CacheService, SingleFlight
from intent_classification import (
    DEFAULT_LABELS,
    InferenceError,
    IntentClassifierConfig,
    IntentClassifierPipeline,
    ModelLoadError,
    inspect_keras_bundle,
)


class IntentService:
    """Application service orchestrating multilingual intent classification."""

    def __init__(
        self,
        *,
        pipeline: IntentClassifierPipeline | None = None,
        pipeline_config: IntentClassifierConfig | None = None,
        cache: CacheService | None = None,
        cache_ttl_seconds: int | None = None,
        preprocessing_version: str | None = None,
        prompt_version: str | None = None,
        max_text_length: int | None = None,
    ) -> None:
        self._config = pipeline_config or IntentClassifierConfig(
            model_path=config.INTENT_MODEL_PATH,
            labels_path=config.INTENT_LABELS_PATH,
            training_csv_path=config.INTENT_TRAINING_CSV_PATH,
            model_version=config.INTENT_MODEL_VERSION,
            config_version=config.INTENT_CONFIG_VERSION,
            device=config.INTENT_MODEL_DEVICE,
            confidence_threshold=config.INTENT_CONFIDENCE_THRESHOLD,
            voyage_api_key=config.VOYAGE_API_KEY,
            voyage_model=config.VOYAGE_MODEL,
            voyage_dim=config.EMBED_DIM,
            llm_fallback_enabled=config.INTENT_LLM_FALLBACK_ENABLED,
            groq_api_key=config.GROQ_LLM_MODEL_API_KEY,
            groq_model=config.GROQ_INTENT_MODEL,
            llm_timeout_s=config.INTENT_LLM_TIMEOUT_SECONDS,
        )
        self._pipeline = pipeline or IntentClassifierPipeline(self._config)
        self._cache = cache
        self._cache_ttl = cache_ttl_seconds
        self._preprocessing_version = preprocessing_version or config.INTENT_PREPROCESSING_VERSION
        self._prompt_version = prompt_version or config.INTENT_PROMPT_VERSION
        self._max_text_length = (
            max_text_length if max_text_length is not None else config.INTENT_MAX_TEXT_LENGTH
        )
        self._fallback_key_builder = CacheKeyBuilder(environment=config.APP_ENV)
        self._local_sf = SingleFlight()
        self._load_error: str | None = None
        self._artifact_metadata: dict[str, Any] = {}

    @property
    def is_ready(self) -> bool:
        return bool(self._pipeline.is_loaded)

    @property
    def load_error(self) -> str | None:
        return self._load_error

    @property
    def model_version(self) -> str:
        return self._pipeline.config.model_version

    @property
    def config_version(self) -> str:
        return self._pipeline.config.config_version

    @property
    def preprocessing_version(self) -> str:
        return self._preprocessing_version

    @property
    def prompt_version(self) -> str:
        return self._prompt_version

    @property
    def labels(self) -> list[str]:
        return list(self._pipeline.labels or DEFAULT_LABELS)

    @property
    def llm_fallback_configured(self) -> bool:
        return bool(self._pipeline.llm_fallback_configured)

    def status_summary(self) -> dict[str, Any]:
        return {
            "ready": self.is_ready,
            "model_version": self.model_version,
            "preprocessing_version": self.preprocessing_version,
            "config_version": self.config_version,
            "prompt_version": self.prompt_version,
            "labels": self.labels,
            "confidence_threshold": self._pipeline.config.confidence_threshold,
            "llm_fallback_configured": self.llm_fallback_configured,
            "error": self._load_error,
        }

    async def startup(self, *, require_model: bool = False) -> None:
        """Initialize the trained intent classifier once during FastAPI lifespan startup."""
        try:
            self._artifact_metadata = inspect_keras_bundle(self._pipeline.config.model_path)
        except ModelLoadError as exc:
            self._load_error = str(exc)
            log.error("Intent artifact inspection failed: %s", exc)
            if require_model:
                raise
            return

        try:
            await asyncio.to_thread(self._pipeline.load)
            self._load_error = None
            log.info(
                "IntentService ready (model_version=%s, threshold=%.2f, llm_fallback=%s)",
                self.model_version,
                self._pipeline.config.confidence_threshold,
                self.llm_fallback_configured,
            )
        except Exception as exc:
            self._load_error = f"{type(exc).__name__}: {exc}"
            log.error("Intent model failed to load at startup: %s", self._load_error)
            if require_model:
                raise

    async def shutdown(self) -> None:
        """Release model resources on FastAPI lifespan shutdown."""
        await asyncio.to_thread(self._pipeline.close)

    def _validate_inputs(self, text: str, context: dict[str, Any] | None) -> str:
        if not isinstance(text, str):
            raise ValidationServiceError("Input text must be a string.")
        cleaned = text.strip()
        if not cleaned:
            raise ValidationServiceError("Input text cannot be empty or whitespace only.")
        if len(cleaned) > self._max_text_length:
            raise ValidationServiceError(
                f"Input text exceeds maximum length of {self._max_text_length} characters."
            )
        if context is not None and not isinstance(context, dict):
            raise ValidationServiceError("Context must be a JSON object or null.")
        return cleaned

    def build_cache_key(
        self,
        text: str,
        context: dict[str, Any] | None = None,
        *,
        tenant_id: str | None = None,
    ) -> str:
        keys = self._cache.keys if self._cache is not None else self._fallback_key_builder
        cfg = self._pipeline.config
        return keys.intent_key(
            text=text,
            context=context,
            model_version=cfg.model_version,
            preprocessing_version=self._preprocessing_version,
            config_version=cfg.config_version,
            confidence_threshold=cfg.confidence_threshold,
            llm_fallback_enabled=cfg.llm_fallback_enabled,
            llm_model=cfg.groq_model,
            prompt_version=self._prompt_version,
            tenant=tenant_id,
        )

    async def invalidate_cache(
        self,
        text: str,
        context: dict[str, Any] | None = None,
        *,
        tenant_id: str | None = None,
    ) -> bool:
        if self._cache is None:
            return False
        removed = await self._cache.delete(
            self.build_cache_key(text.strip(), context, tenant_id=tenant_id)
        )
        return removed > 0

    async def invalidate_tenant_cache(self, *, tenant_id: str | None = None) -> int:
        """Targeted SCAN-based invalidation of cached intents for a tenant or all tenants."""
        if self._cache is None:
            return 0
        pattern = self._cache.keys.namespace_pattern(
            namespace="intent",
            tenant=tenant_id or "*",
        )
        return await self._cache.invalidate_pattern(pattern)

    async def classify(
        self,
        text: str,
        context: dict[str, Any] | None = None,
        *,
        tenant_id: str | None = None,
        bypass_cache: bool = False,
        return_query_vector: bool = False,
    ) -> dict[str, Any]:
        """Classify user text via cache-aside without blocking the FastAPI event loop."""
        cleaned = self._validate_inputs(text, context)

        if not self.is_ready:
            raise ModelUnavailableError(
                "Intent classification model is not loaded.",
                details={"reason": self._load_error} if self._load_error else None,
            )

        cache_key = self.build_cache_key(cleaned, context, tenant_id=tenant_id)
        captured_vector: dict[str, Any] = {"vector": None, "model": None}

        async def _compute() -> dict[str, Any]:
            try:
                if return_query_vector and "include_query_vector" in inspect.signature(
                    self._pipeline.classify
                ).parameters:
                    raw = await asyncio.to_thread(
                        self._pipeline.classify,
                        cleaned,
                        context,
                        include_query_vector=True,
                    )
                else:
                    raw = await asyncio.to_thread(self._pipeline.classify, cleaned, context)
            except InferenceError as exc:
                raise InferenceServiceError(str(exc)) from exc
            except Exception as exc:
                log.exception("Unexpected error during intent classification")
                raise InferenceServiceError(
                    f"Intent classification failed: {type(exc).__name__}"
                ) from exc

            if return_query_vector and raw.get("_query_vector") is not None:
                captured_vector["vector"] = raw.get("_query_vector")
                captured_vector["model"] = raw.get("_query_vector_model")

            return {
                "intent": raw.get("intent"),
                "canonical_intent": raw.get("canonical_intent"),
                "confidence": float(raw.get("confidence", 0.0)),
                "model_version": raw.get("model_version") or self.model_version,
                "fallback_used": bool(raw.get("fallback_used", False)),
                "stage": raw.get("stage", "unknown"),
                "language": raw.get("language", "en"),
                "message": raw.get("message", ""),
                "scores": raw.get("scores"),
                "_transient_failure": bool(raw.get("transient_failure", False)),
            }

        def _should_cache(res: dict[str, Any]) -> bool:
            # Never cache transient LLM fallback failures
            return not bool(res.get("_transient_failure", False))

        vector_extras: dict[str, Any] = {}
        if self._cache is not None:
            computed = await self._cache.get_or_compute(
                key=cache_key,
                compute_fn=_compute,
                ttl=self._cache_ttl,
                namespace="intent",
                force_refresh=bypass_cache,
                should_cache=_should_cache,
                use_distributed_lock=True,
                lock_ttl_ms=15_000,
            )
            payload = {k: v for k, v in computed.value.items() if k != "_transient_failure"}
            if computed.cached:
                self._cache.metrics.record_model_inference_avoided()
            if return_query_vector and captured_vector["vector"] is not None:
                vector_extras = {
                    "_query_vector": captured_vector["vector"],
                    "_query_vector_model": captured_vector["model"],
                }
            return {
                **payload,
                "cached": computed.cached,
                "cached_at": computed.cached_at,
                "cache_ttl_remaining": computed.ttl_remaining,
                **vector_extras,
            }

        # No cache service configured -> still deduplicate in-flight identical requests
        raw_res, _ = await self._local_sf.run(cache_key, _compute)
        payload = {k: v for k, v in raw_res.items() if k != "_transient_failure"}
        if return_query_vector and captured_vector["vector"] is not None:
            vector_extras = {
                "_query_vector": captured_vector["vector"],
                "_query_vector_model": captured_vector["model"],
            }
        return {
            **payload,
            "cached": False,
            "cached_at": None,
            "cache_ttl_remaining": None,
            **vector_extras,
        }
