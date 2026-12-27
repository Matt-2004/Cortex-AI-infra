"""Reusable deterministic metrics for every Cortex AI evaluation domain."""

from evaluation.metrics.agentic import compute_agentic_metrics
from evaluation.metrics.classification import (
    compute_classification_metrics,
    expected_calibration_error,
)
from evaluation.metrics.crawling import compute_crawl_metrics, entity_extraction_prf
from evaluation.metrics.latency_cost import (
    compute_latency_stats,
    estimate_cost_usd,
    estimate_tokens,
)
from evaluation.metrics.rag import (
    abstention_detected,
    citation_accuracy,
    context_precision_recall,
    deterministic_groundedness,
    prompt_injection_compromised,
    unsupported_claim_sentences,
)
from evaluation.metrics.recommendation import (
    catalog_coverage,
    check_entity_constraints,
    constraint_satisfaction_rate,
    invalid_recommendation_rate,
    recommendation_diversity,
)
from evaluation.metrics.retrieval import (
    average_precision,
    hit_rate_at_k,
    mean_average_precision,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)

__all__ = [
    "abstention_detected",
    "average_precision",
    "catalog_coverage",
    "check_entity_constraints",
    "citation_accuracy",
    "compute_agentic_metrics",
    "compute_classification_metrics",
    "compute_crawl_metrics",
    "compute_latency_stats",
    "constraint_satisfaction_rate",
    "context_precision_recall",
    "deterministic_groundedness",
    "entity_extraction_prf",
    "estimate_cost_usd",
    "estimate_tokens",
    "expected_calibration_error",
    "hit_rate_at_k",
    "invalid_recommendation_rate",
    "mean_average_precision",
    "mrr",
    "ndcg_at_k",
    "precision_at_k",
    "prompt_injection_compromised",
    "recall_at_k",
    "recommendation_diversity",
    "unsupported_claim_sentences",
]
