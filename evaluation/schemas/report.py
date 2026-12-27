"""Machine-readable evaluation report schemas with explicit value provenance."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class MetricStatus(StrEnum):
    """Distinguishes real measurements from estimates, unavailable metrics, and skipped components."""

    MEASURED = "measured"
    ESTIMATED = "estimated"
    UNAVAILABLE = "unavailable"
    SKIPPED = "skipped"


class MetricEntry(BaseModel):
    """Single named metric with explicit measurement provenance."""

    name: str
    value: float | None = None
    status: MetricStatus = MetricStatus.MEASURED
    unit: str | None = None
    reason: str | None = None


class LatencyStats(BaseModel):
    """Summary latency distribution in milliseconds."""

    count: int = 0
    mean_ms: float = 0.0
    p50_ms: float = 0.0
    p95_ms: float = 0.0
    p99_ms: float = 0.0
    max_ms: float = 0.0


class TokenCostStats(BaseModel):
    """Measured or estimated token usage and cost breakdown."""

    input_tokens: int = 0
    output_tokens: int = 0
    embedding_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    status: MetricStatus = MetricStatus.ESTIMATED


class CaseResult(BaseModel):
    """Per-case execution outcome with intermediate trace outputs for failure attribution."""

    case_id: str
    component: str
    passed: bool
    skipped: bool = False
    category: str | None = None
    language: str | None = None
    source: str | None = None
    latency_ms: float = 0.0
    metrics: dict[str, float | None] = Field(default_factory=dict)
    expected: dict[str, Any] = Field(default_factory=dict)
    actual: dict[str, Any] = Field(default_factory=dict)
    intermediate: dict[str, Any] = Field(default_factory=dict)
    failure_reason: str | None = None
    error: str | None = None


class ComponentEvalReport(BaseModel):
    """Evaluation output for a single Cortex AI component."""

    component: str
    status: MetricStatus = MetricStatus.MEASURED
    blocker_reason: str | None = None
    dataset_name: str | None = None
    dataset_version: str | None = None
    dataset_sources: dict[str, int] = Field(default_factory=dict)
    sample_size: int = 0
    passed_cases: int = 0
    failed_cases_count: int = 0
    skipped_cases_count: int = 0
    metrics: dict[str, MetricEntry] = Field(default_factory=dict)
    per_category_metrics: dict[str, dict[str, float]] = Field(default_factory=dict)
    comparisons: dict[str, Any] = Field(default_factory=dict)
    latency: LatencyStats = Field(default_factory=LatencyStats)
    tokens_and_cost: TokenCostStats = Field(default_factory=TokenCostStats)
    failed_cases: list[CaseResult] = Field(default_factory=list)
    case_results: list[CaseResult] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class RegressionCheckResult(BaseModel):
    """Outcome of comparing one metric between baseline and candidate reports."""

    component: str
    metric: str
    baseline_value: float | None = None
    candidate_value: float | None = None
    delta: float | None = None
    passed: bool = True
    critical: bool = True
    reason: str | None = None


class RegressionSummary(BaseModel):
    """Full baseline-vs-candidate comparison summary."""

    baseline_run_id: str
    candidate_run_id: str
    passed: bool = True
    critical_failures: int = 0
    warnings: int = 0
    checks: list[RegressionCheckResult] = Field(default_factory=list)


class EvalReport(BaseModel):
    """Top-level evaluation report serialized to JSON / Markdown / HTML."""

    run_id: str
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    )
    git_commit: str = "unknown"
    model_versions: dict[str, str] = Field(default_factory=dict)
    prompt_versions: dict[str, str] = Field(default_factory=dict)
    dataset_versions: dict[str, str] = Field(default_factory=dict)
    config: dict[str, Any] = Field(default_factory=dict)
    components: dict[str, ComponentEvalReport] = Field(default_factory=dict)
    total_latency: LatencyStats = Field(default_factory=LatencyStats)
    total_tokens_and_cost: TokenCostStats = Field(default_factory=TokenCostStats)
    regression: RegressionSummary | None = None
    warnings: list[str] = Field(default_factory=list)

    def flat_measured_metrics(self) -> dict[str, float]:
        """Return `component.metric -> value` for all measured metrics."""
        out: dict[str, float] = {}
        for comp_name, comp in self.components.items():
            for m_name, entry in comp.metrics.items():
                if entry.status == MetricStatus.MEASURED and entry.value is not None:
                    out[f"{comp_name}.{m_name}"] = float(entry.value)
        return out
