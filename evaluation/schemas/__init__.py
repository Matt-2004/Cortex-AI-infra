"""Typed schemas for versioned evaluation datasets, validation, and reports."""

from evaluation.schemas.dataset import (
    CaseMetadata,
    CaseSource,
    DatasetManifest,
    DatasetValidationResult,
    EvalCase,
    EvalComponent,
    load_dataset,
    validate_dataset,
)
from evaluation.schemas.report import (
    CaseResult,
    ComponentEvalReport,
    EvalReport,
    LatencyStats,
    MetricEntry,
    MetricStatus,
    RegressionCheckResult,
    RegressionSummary,
    TokenCostStats,
)

__all__ = [
    "CaseMetadata",
    "CaseResult",
    "CaseSource",
    "ComponentEvalReport",
    "DatasetManifest",
    "DatasetValidationResult",
    "EvalCase",
    "EvalComponent",
    "EvalReport",
    "LatencyStats",
    "MetricEntry",
    "MetricStatus",
    "RegressionCheckResult",
    "RegressionSummary",
    "TokenCostStats",
    "load_dataset",
    "validate_dataset",
]
