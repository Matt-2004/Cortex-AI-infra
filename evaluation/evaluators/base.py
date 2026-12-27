"""Shared base evaluator interface, concurrency helper, and cost budget tracking."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from typing import Any, Callable, Coroutine, Sequence, TypeVar

from evaluation.config import EvalConfig
from evaluation.judges.base import BaseLLMJudge
from evaluation.metrics.latency_cost import estimate_cost_usd
from evaluation.observability.tracker import EvaluationObserver
from evaluation.schemas.dataset import DatasetManifest, EvalCase, EvalComponent, load_dataset
from evaluation.schemas.report import ComponentEvalReport, MetricEntry, MetricStatus

T = TypeVar("T")


class BudgetExceededError(RuntimeError):
    """Raised when an evaluation run reaches configured token or USD cost limits."""


class CostTracker:
    """Thread/task-safe token & cost budget accumulator."""

    def __init__(self, config: EvalConfig) -> None:
        self._limits = config.cost_limits
        self.input_tokens = 0
        self.output_tokens = 0
        self.embedding_tokens = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens + self.embedding_tokens

    @property
    def estimated_cost_usd(self) -> float:
        return estimate_cost_usd(
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            embedding_tokens=self.embedding_tokens,
            limits=self._limits,
        )

    def add(self, *, input_tokens: int = 0, output_tokens: int = 0, embedding_tokens: int = 0) -> None:
        self.input_tokens += max(0, int(input_tokens))
        self.output_tokens += max(0, int(output_tokens))
        self.embedding_tokens += max(0, int(embedding_tokens))

    def check_budget(self) -> None:
        if self.total_tokens > self._limits.max_total_tokens:
            raise BudgetExceededError(
                f"Evaluation token limit exceeded ({self.total_tokens} > {self._limits.max_total_tokens})."
            )
        if self.estimated_cost_usd > self._limits.max_estimated_cost_usd:
            raise BudgetExceededError(
                f"Evaluation USD cost limit exceeded (${self.estimated_cost_usd:.4f} > ${self._limits.max_estimated_cost_usd:.4f})."
            )


class BaseEvaluator(ABC):
    """Abstract base class for all component-level and end-to-end evaluators."""

    component: EvalComponent

    def __init__(
        self,
        config: EvalConfig | None = None,
        *,
        judge: BaseLLMJudge | None = None,
        observer: EvaluationObserver | None = None,
        cost_tracker: CostTracker | None = None,
    ) -> None:
        self.config = config or EvalConfig()
        self.judge = judge
        self.observer = observer or EvaluationObserver(self.config.observability, seed=self.config.seed)
        self.cost_tracker = cost_tracker or CostTracker(self.config)

    def default_dataset_path(self) -> Any:
        return self.config.datasets_dir / self.component.value / "v1.json"

    def load_cases(self, dataset: DatasetManifest | None = None) -> tuple[DatasetManifest | None, list[EvalCase]]:
        manifest = dataset
        if manifest is None:
            path = self.default_dataset_path()
            if path.is_file():
                manifest = load_dataset(path)
        cases = list(manifest.cases) if manifest is not None else []
        if self.config.max_cases is not None:
            cases = cases[: self.config.max_cases]
        return manifest, cases

    async def run_bounded(
        self,
        items: Sequence[Any],
        fn: Callable[[Any], Coroutine[Any, Any, T]],
    ) -> list[T]:
        sem = asyncio.Semaphore(self.config.max_concurrency)

        async def _wrapped(item: Any) -> T:
            async with sem:
                return await asyncio.wait_for(fn(item), timeout=self.config.timeout_per_case_s)

        return list(await asyncio.gather(*(_wrapped(it) for it in items)))

    @staticmethod
    def metric(
        name: str,
        value: float | None,
        *,
        status: MetricStatus = MetricStatus.MEASURED,
        unit: str | None = None,
        reason: str | None = None,
    ) -> MetricEntry:
        return MetricEntry(name=name, value=value, status=status, unit=unit, reason=reason)

    @abstractmethod
    async def evaluate(self, dataset: DatasetManifest | None = None) -> ComponentEvalReport:
        """Execute evaluation and return a structured `ComponentEvalReport`."""
