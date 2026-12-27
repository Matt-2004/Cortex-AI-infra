"""Structured configuration for the Cortex AI Evaluation Framework.

All evaluation settings are isolated from production runtime configuration and
read strictly from explicit arguments or environment variables.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

EVAL_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASETS_DIR = EVAL_ROOT / "datasets"
DEFAULT_REPORTS_DIR = EVAL_ROOT / "reports" / "artifacts"


class CostLimits(BaseModel):
    """Hard caps to keep offline/CI evaluation runs predictable and affordable."""

    max_total_tokens: int = Field(default=250_000, ge=1)
    max_estimated_cost_usd: float = Field(default=2.0, ge=0.0)
    # Default USD per 1M tokens (conservative estimates; overridable per model)
    input_cost_per_1m_usd: float = Field(default=0.10, ge=0.0)
    output_cost_per_1m_usd: float = Field(default=0.30, ge=0.0)
    embedding_cost_per_1m_usd: float = Field(default=0.06, ge=0.0)


class JudgeConfig(BaseModel):
    """Configuration for the optional LLM-as-a-Judge service."""

    enabled: bool = False
    provider: Literal["groq", "openai_compatible"] = "groq"
    model: str = Field(default_factory=lambda: os.getenv("EVAL_JUDGE_MODEL", "llama-3.3-70b-versatile"))
    api_key: str | None = Field(
        default_factory=lambda: os.getenv("EVAL_JUDGE_API_KEY") or os.getenv("GROQ_API_KEY")
    )
    base_url: str = Field(
        default_factory=lambda: os.getenv("EVAL_JUDGE_BASE_URL", "https://api.groq.com/openai/v1/chat/completions")
    )
    judge_version: str = "judge-v1.0"
    timeout_s: float = Field(default=20.0, gt=0.0)
    max_retries: int = Field(default=2, ge=0, le=5)
    pass_threshold: float = Field(default=0.70, ge=0.0, le=1.0)


class ObservabilityConfig(BaseModel):
    """Opt-in observability & tracing settings (never sends private data without explicit opt-in)."""

    enabled: bool = True
    sample_rate: float = Field(default=1.0, ge=0.0, le=1.0)
    scrub_pii: bool = True
    # External Langfuse export requires explicit opt-in + credentials
    langfuse_enabled: bool = Field(
        default_factory=lambda: os.getenv("EVAL_LANGFUSE_ENABLED", "false").lower() in ("1", "true", "yes")
    )
    langfuse_public_key: str | None = Field(default_factory=lambda: os.getenv("LANGFUSE_PUBLIC_KEY"))
    langfuse_secret_key: str | None = Field(default_factory=lambda: os.getenv("LANGFUSE_SECRET_KEY"))
    langfuse_host: str | None = Field(default_factory=lambda: os.getenv("LANGFUSE_HOST"))


class RegressionRule(BaseModel):
    """Configurable regression threshold for a single metric."""

    metric: str
    direction: Literal["higher_is_better", "lower_is_better"] = "higher_is_better"
    max_drop: float | None = Field(default=None, ge=0.0)
    max_increase: float | None = Field(default=None, ge=0.0)
    min_value: float | None = None
    max_value: float | None = None
    critical: bool = True


class EvalConfig(BaseModel):
    """Top-level evaluation runner configuration."""

    datasets_dir: Path = DEFAULT_DATASETS_DIR
    reports_dir: Path = DEFAULT_REPORTS_DIR
    seed: int = 42
    max_concurrency: int = Field(default=4, ge=1, le=32)
    max_cases: int | None = Field(default=None, ge=1)
    timeout_per_case_s: float = Field(default=30.0, gt=0.0)
    dry_run: bool = False
    use_live_models: bool = False
    allow_live_crawl: bool = False
    output_format: Literal["json", "markdown", "html", "all"] = "all"
    cost_limits: CostLimits = Field(default_factory=CostLimits)
    judge: JudgeConfig = Field(default_factory=JudgeConfig)
    observability: ObservabilityConfig = Field(default_factory=ObservabilityConfig)
    regression_rules: list[RegressionRule] = Field(default_factory=list)
    # Optional metadata overrides
    model_versions: dict[str, str] = Field(default_factory=dict)
    prompt_versions: dict[str, str] = Field(default_factory=dict)
