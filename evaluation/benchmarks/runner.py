"""Comparative experiment runner for retrieval, recommendation, crawling, and intent benchmarks."""

from __future__ import annotations

from typing import Any

from evaluation.config import EvalConfig
from evaluation.evaluators import (
    CrawlEvaluator,
    IntentEvaluator,
    RecommendationEvaluator,
    RetrievalEvaluator,
)
from evaluation.schemas.dataset import EvalComponent
from evaluation.schemas.report import ComponentEvalReport


async def run_component_benchmark(
    component: EvalComponent,
    config: EvalConfig | None = None,
) -> dict[str, Any]:
    """Run structured multi-configuration comparison experiments for a component."""
    cfg = config or EvalConfig()
    if component == EvalComponent.RETRIEVAL:
        # Compare K=1, 3, 5 across keyword/dense/hybrid/hybrid_rerank without touching prod config
        experiments: dict[str, Any] = {}
        for top_k in (1, 3, 5):
            ev = RetrievalEvaluator(config=cfg, k=top_k)
            rep = await ev.evaluate()
            experiments[f"top_k={top_k}"] = rep.comparisons.get("modes", {})
        return {"component": "retrieval", "experiments": experiments}

    if component == EvalComponent.RECOMMENDATION:
        ev = RecommendationEvaluator(config=cfg, k=3)
        rep = await ev.evaluate()
        return {
            "component": "recommendation",
            "modes": rep.comparisons.get("modes", {}),
            "reranker_cost_benefit": rep.comparisons.get("reranker_cost_benefit", {}),
        }

    if component == EvalComponent.CRAWLING:
        ev = CrawlEvaluator(config=cfg)
        rep = await ev.evaluate()
        return {
            "component": "crawling",
            "traversal_strategies": rep.comparisons.get("traversal_strategies", {}),
            "metrics": {k: v.value for k, v in rep.metrics.items()},
        }

    if component == EvalComponent.INTENT:
        ev = IntentEvaluator(config=cfg)
        rep: ComponentEvalReport = await ev.evaluate()
        return {
            "component": "intent",
            "status": rep.status.value,
            "blocker_reason": rep.blocker_reason,
            "comparisons": rep.comparisons,
        }

    raise ValueError(f"Benchmarking is supported for intent, crawling, retrieval, recommendation; got '{component.value}'.")
