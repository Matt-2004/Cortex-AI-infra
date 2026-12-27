"""Latency distribution, token estimation, and cost calculation helpers."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from evaluation.config import CostLimits
from evaluation.schemas.report import LatencyStats


def compute_latency_stats(latencies_ms: Sequence[float]) -> LatencyStats:
    """Compute count, mean, P50, P95, P99, and max latency in milliseconds."""
    if not latencies_ms:
        return LatencyStats()
    arr = np.asarray([float(x) for x in latencies_ms], dtype=np.float64)
    return LatencyStats(
        count=int(arr.size),
        mean_ms=round(float(np.mean(arr)), 2),
        p50_ms=round(float(np.percentile(arr, 50)), 2),
        p95_ms=round(float(np.percentile(arr, 95)), 2),
        p99_ms=round(float(np.percentile(arr, 99)), 2),
        max_ms=round(float(np.max(arr)), 2),
    )


def estimate_tokens(text: str) -> int:
    """Conservative ~4 chars/token estimator when provider usage metadata is unavailable."""
    cleaned = (text or "").strip()
    if not cleaned:
        return 0
    return max(1, (len(cleaned) + 3) // 4)


def estimate_cost_usd(
    *,
    input_tokens: int = 0,
    output_tokens: int = 0,
    embedding_tokens: int = 0,
    limits: CostLimits | None = None,
) -> float:
    """Compute estimated USD cost from token counts using configured unit rates."""
    cfg = limits or CostLimits()
    cost = (
        (input_tokens / 1_000_000.0) * cfg.input_cost_per_1m_usd
        + (output_tokens / 1_000_000.0) * cfg.output_cost_per_1m_usd
        + (embedding_tokens / 1_000_000.0) * cfg.embedding_cost_per_1m_usd
    )
    return round(cost, 6)
