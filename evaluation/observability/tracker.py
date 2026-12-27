"""Structured observability, PII-scrubbed trace recording, and optional opt-in Langfuse export."""

from __future__ import annotations

import logging
import random
import re
import uuid
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field

from evaluation.config import ObservabilityConfig

logger = logging.getLogger("cortex.evaluation.observability")

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d[\d\s\-().]{7,16}\d)(?!\d)")
_SECRET_RE = re.compile(r"\b(?:sk-[A-Za-z0-9_\-]{12,}|gsk_[A-Za-z0-9_\-]{12,}|pa-[A-Za-z0-9_\-]{12,}|Bearer\s+[A-Za-z0-9._\-]{12,})\b")
_CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,16}\b")


def scrub_sensitive_text(text: str) -> str:
    """Redact emails, phone numbers, API keys/tokens, and card-like numbers before logging/export."""
    cleaned = _SECRET_RE.sub("[REDACTED_SECRET]", text or "")
    cleaned = _EMAIL_RE.sub("[REDACTED_EMAIL]", cleaned)
    cleaned = _CARD_RE.sub("[REDACTED_CARD]", cleaned)
    cleaned = _PHONE_RE.sub("[REDACTED_PHONE]", cleaned)
    return cleaned


class EvalTraceRecord(BaseModel):
    """Structured trace event aligned with production request correlation IDs."""

    trace_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    request_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:16])
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    )
    component: str
    duration_ms: float = 0.0
    model_name: str | None = None
    model_version: str | None = None
    prompt_version: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    retrieval_results_count: int | None = None
    classification_confidence: float | None = None
    fallback_used: bool | None = None
    cache_hit: bool | None = None
    error: str | None = None
    eval_scores: dict[str, float] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvaluationObserver:
    """In-memory structured trace collector with sampling, PII redaction, and opt-in Langfuse export."""

    def __init__(
        self,
        config: ObservabilityConfig | None = None,
        *,
        seed: int = 42,
    ) -> None:
        self.config = config or ObservabilityConfig()
        self._rng = random.Random(seed)
        self._traces: list[EvalTraceRecord] = []
        self._langfuse: Any | None = None

        if (
            self.config.langfuse_enabled
            and self.config.langfuse_public_key
            and self.config.langfuse_secret_key
        ):
            try:
                from langfuse import Langfuse  # type: ignore[import-not-found]

                self._langfuse = Langfuse(
                    public_key=self.config.langfuse_public_key,
                    secret_key=self.config.langfuse_secret_key,
                    host=self.config.langfuse_host,
                )
            except Exception as exc:
                logger.warning("Langfuse opt-in export unavailable (%s); using local structured traces.", exc)

    @property
    def traces(self) -> list[EvalTraceRecord]:
        return list(self._traces)

    @property
    def langfuse_active(self) -> bool:
        return self._langfuse is not None

    def record(self, trace: EvalTraceRecord) -> bool:
        """Record a trace subject to configured sampling and PII scrubbing."""
        if not self.config.enabled:
            return False
        if self.config.sample_rate < 1.0 and self._rng.random() > self.config.sample_rate:
            return False

        clean_trace = trace.model_copy(deep=True)
        if self.config.scrub_pii:
            if clean_trace.error:
                clean_trace.error = scrub_sensitive_text(clean_trace.error)
            clean_trace.metadata = {
                k: (scrub_sensitive_text(v) if isinstance(v, str) else v)
                for k, v in clean_trace.metadata.items()
            }

        self._traces.append(clean_trace)
        if self._langfuse is not None:
            try:
                lf_trace = self._langfuse.trace(
                    id=clean_trace.trace_id,
                    name=f"cortex.eval.{clean_trace.component}",
                    metadata=clean_trace.metadata,
                )
                for score_name, score_val in clean_trace.eval_scores.items():
                    lf_trace.score(name=score_name, value=score_val)
            except Exception as exc:
                logger.warning("Langfuse trace export failed: %s", exc)
        return True

    def summary(self) -> dict[str, Any]:
        return {
            "traces_recorded": len(self._traces),
            "sample_rate": self.config.sample_rate,
            "scrub_pii": self.config.scrub_pii,
            "langfuse_active": self.langfuse_active,
        }

    def flush(self) -> None:
        if self._langfuse is not None and hasattr(self._langfuse, "flush"):
            try:
                self._langfuse.flush()
            except Exception:
                pass
