"""Evaluation orchestrator running one or all evaluators with reproducible metadata & report capture."""

from __future__ import annotations

import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from app.core import config as app_config
from evaluation.config import EvalConfig
from evaluation.evaluators import (
    AgenticEvaluator,
    BaseEvaluator,
    CacheEvaluator,
    CostTracker,
    CrawlEvaluator,
    EndToEndEvaluator,
    IntentEvaluator,
    PerformanceEvaluator,
    RAGEvaluator,
    RecommendationEvaluator,
    RetrievalEvaluator,
)
from evaluation.judges.llm_judge import OpenAICompatibleLLMJudge
from evaluation.metrics.latency_cost import compute_latency_stats
from evaluation.observability.tracker import EvaluationObserver
from evaluation.reports.formatter import save_report
from evaluation.runners.regression import compare_reports
from evaluation.schemas.dataset import DatasetManifest, EvalComponent, load_dataset
from evaluation.schemas.report import ComponentEvalReport, EvalReport, MetricStatus, TokenCostStats

ALL_COMPONENTS: tuple[EvalComponent, ...] = (
    EvalComponent.INTENT,
    EvalComponent.CRAWLING,
    EvalComponent.RETRIEVAL,
    EvalComponent.RAG,
    EvalComponent.RECOMMENDATION,
    EvalComponent.AGENTIC,
    EvalComponent.END_TO_END,
    EvalComponent.CACHE,
    EvalComponent.PERFORMANCE,
)


def _current_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        )
        return out.strip() or "unknown"
    except Exception:
        return "unknown"


class EvaluationOrchestrator:
    """Central runner coordinating evaluators, cost budgets, tracing, and report generation."""

    def __init__(
        self,
        config: EvalConfig | None = None,
        *,
        evaluators: dict[EvalComponent, BaseEvaluator] | None = None,
    ) -> None:
        self.config = config or EvalConfig()
        self.observer = EvaluationObserver(self.config.observability, seed=self.config.seed)
        self.cost_tracker = CostTracker(self.config)
        self.judge = OpenAICompatibleLLMJudge(self.config.judge) if self.config.judge.enabled else None
        self._custom_evaluators = dict(evaluators or {})

    def _build_evaluator(self, component: EvalComponent) -> BaseEvaluator:
        if component in self._custom_evaluators:
            return self._custom_evaluators[component]
        common: dict[str, Any] = {
            "config": self.config,
            "judge": self.judge,
            "observer": self.observer,
            "cost_tracker": self.cost_tracker,
        }
        registry: dict[EvalComponent, type[BaseEvaluator]] = {
            EvalComponent.INTENT: IntentEvaluator,
            EvalComponent.CRAWLING: CrawlEvaluator,
            EvalComponent.RETRIEVAL: RetrievalEvaluator,
            EvalComponent.RAG: RAGEvaluator,
            EvalComponent.RECOMMENDATION: RecommendationEvaluator,
            EvalComponent.AGENTIC: AgenticEvaluator,
            EvalComponent.END_TO_END: EndToEndEvaluator,
            EvalComponent.CACHE: CacheEvaluator,
            EvalComponent.PERFORMANCE: PerformanceEvaluator,
        }
        return registry[component](**common)

    async def run(
        self,
        components: Sequence[EvalComponent] | None = None,
        *,
        dataset_overrides: dict[EvalComponent, DatasetManifest] | None = None,
        baseline_report: EvalReport | None = None,
        run_id: str | None = None,
        save_artifacts: bool = True,
    ) -> tuple[EvalReport, dict[str, Path]]:
        selected = list(components) if components else list(ALL_COMPONENTS)
        overrides = dataset_overrides or {}

        comp_reports: dict[str, ComponentEvalReport] = {}
        dataset_versions: dict[str, str] = {}
        all_latencies: list[float] = []
        total_in = 0
        total_out = 0
        total_emb = 0
        total_cost = 0.0

        for comp in selected:
            ev = self._build_evaluator(comp)
            rep = await ev.evaluate(dataset=overrides.get(comp))
            comp_reports[comp.value] = rep
            if rep.dataset_version:
                dataset_versions[comp.value] = rep.dataset_version
            for cr in rep.case_results:
                if cr.latency_ms > 0:
                    all_latencies.append(cr.latency_ms)
            total_in += rep.tokens_and_cost.input_tokens
            total_out += rep.tokens_and_cost.output_tokens
            total_emb += rep.tokens_and_cost.embedding_tokens
            total_cost += rep.tokens_and_cost.estimated_cost_usd

        ts_slug = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        final_run_id = run_id or f"eval_{ts_slug}_{uuid.uuid4().hex[:6]}"

        model_versions = {
            "intent_model": app_config.INTENT_MODEL_VERSION,
            "embedding_model": f"{app_config.VOYAGE_MODEL}-d{app_config.EMBED_DIM}",
            "llm_model": app_config.GROQ_LLM_MODEL,
            **self.config.model_versions,
        }
        prompt_versions = {
            "intent_prompt": app_config.INTENT_PROMPT_VERSION,
            "judge_version": self.config.judge.judge_version,
            **self.config.prompt_versions,
        }

        report = EvalReport(
            run_id=final_run_id,
            git_commit=_current_git_commit(),
            model_versions=model_versions,
            prompt_versions=prompt_versions,
            dataset_versions=dataset_versions,
            config={
                "seed": self.config.seed,
                "max_concurrency": self.config.max_concurrency,
                "max_cases": self.config.max_cases,
                "dry_run": self.config.dry_run,
                "use_live_models": self.config.use_live_models,
                "judge_enabled": self.config.judge.enabled,
            },
            components=comp_reports,
            total_latency=compute_latency_stats(all_latencies),
            total_tokens_and_cost=TokenCostStats(
                input_tokens=total_in,
                output_tokens=total_out,
                embedding_tokens=total_emb,
                total_tokens=total_in + total_out + total_emb,
                estimated_cost_usd=round(total_cost, 6),
                status=MetricStatus.ESTIMATED,
            ),
        )

        if baseline_report is not None:
            report.regression = compare_reports(
                baseline_report,
                report,
                rules=self.config.regression_rules,
            )

        written: dict[str, Path] = {}
        if save_artifacts and not self.config.dry_run:
            written = save_report(
                report,
                self.config.reports_dir,
                output_format=self.config.output_format,
            )

        self.observer.flush()
        return report, written


def load_report(path_or_id: str, reports_dir: Path) -> EvalReport:
    """Load a saved EvalReport JSON by explicit path or by run_id inside `reports_dir`."""
    direct = Path(path_or_id)
    if direct.is_file():
        return EvalReport.model_validate_json(direct.read_text(encoding="utf-8"))
    candidate = reports_dir / (path_or_id if path_or_id.endswith(".json") else f"{path_or_id}.json")
    if candidate.is_file():
        return EvalReport.model_validate_json(candidate.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"Evaluation report not found: {path_or_id}")
