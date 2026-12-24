"""Evaluation metrics and multi-domain holdout benchmarking for the recommendation system."""

from web_crawl.recommendation.evaluation.benchmark import BenchmarkCase, run_benchmark
from web_crawl.recommendation.evaluation.metrics import (
    catalog_coverage,
    constraint_violation_rate,
    hit_rate_at_k,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    summarize_latencies,
)

__all__ = [
    "BenchmarkCase",
    "catalog_coverage",
    "constraint_violation_rate",
    "hit_rate_at_k",
    "mrr",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "run_benchmark",
    "summarize_latencies",
]
