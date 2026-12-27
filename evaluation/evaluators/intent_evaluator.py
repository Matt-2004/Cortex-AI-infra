"""Intent Classification Evaluator: primary-only, LLM-only, primary+fallback, and threshold sweeps."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from app.core import config as app_config
from evaluation.evaluators.base import BaseEvaluator
from evaluation.metrics.classification import compute_classification_metrics
from evaluation.metrics.latency_cost import compute_latency_stats, estimate_cost_usd, estimate_tokens
from evaluation.observability.tracker import EvalTraceRecord
from evaluation.schemas.dataset import DatasetManifest, EvalCase, EvalComponent
from evaluation.schemas.report import (
    CaseResult,
    ComponentEvalReport,
    MetricStatus,
    TokenCostStats,
)
from intent_classification.context import (
    DEFAULT_LABELS,
    resolve_context,
    to_canonical_intent,
)
from intent_classification.llm_fallback import GroqLLMFallback
from intent_classification.pipeline import IntentClassifierConfig, IntentClassifierPipeline
from intent_classification.rules import is_gibberish_or_non_text, is_out_of_domain_request, rule_based_detect

_CANONICAL_MAP = {
    "policy": "policy",
    "policy_question": "policy",
    "policy questions": "policy",
    "recommendation": "recommendation",
    "recommendation_system": "recommendation",
    "recommendation system": "recommendation",
    "agent": "agentic",
    "agentic": "agentic",
    "clarification_needed": "clarification_needed",
    "out_of_domain": "clarification_needed",
    "none": "clarification_needed",
    "null": "clarification_needed",
}


def normalize_expected_intent(value: Any) -> str:
    if value is None:
        return "clarification_needed"
    s = str(value).strip().lower()
    return _CANONICAL_MAP.get(s, s)


class IntentEvaluator(BaseEvaluator):
    """Evaluates Cortex's 5-stage Intent Classification pipeline across modes & confidence thresholds."""

    component = EvalComponent.INTENT

    def __init__(
        self,
        config=None,
        *,
        pipeline: IntentClassifierPipeline | None = None,
        llm_fallback: GroqLLMFallback | None = None,
        thresholds: list[float] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(config, **kwargs)
        self._injected_pipeline = pipeline
        self._injected_llm = llm_fallback
        self._thresholds = thresholds or [0.70, 0.75, 0.80, 0.85, 0.90]

    def _try_build_live_pipeline(self) -> tuple[IntentClassifierPipeline | None, str | None]:
        if self._injected_pipeline is not None:
            return self._injected_pipeline, None
        cfg = IntentClassifierConfig(
            model_path=app_config.INTENT_MODEL_PATH,
            labels_path=app_config.INTENT_LABELS_PATH,
            training_csv_path=app_config.INTENT_TRAINING_CSV_PATH,
            model_version=app_config.INTENT_MODEL_VERSION,
            config_version=app_config.INTENT_CONFIG_VERSION,
            device=app_config.INTENT_MODEL_DEVICE,
            confidence_threshold=app_config.INTENT_CONFIDENCE_THRESHOLD,
            voyage_api_key=app_config.VOYAGE_API_KEY if self.config.use_live_models else None,
            voyage_model=app_config.VOYAGE_MODEL,
            voyage_dim=app_config.EMBED_DIM,
            llm_fallback_enabled=bool(self.config.use_live_models and app_config.GROQ_LLM_MODEL_API_KEY),
            groq_api_key=app_config.GROQ_LLM_MODEL_API_KEY if self.config.use_live_models else None,
            groq_model=app_config.GROQ_INTENT_MODEL,
        )
        pipe = IntentClassifierPipeline(cfg)
        try:
            pipe.load()
            return pipe, None
        except Exception as exc:
            return None, f"{type(exc).__name__}: {exc}"

    def _eval_rule_stage_only(self, cases: list[EvalCase]) -> dict[str, Any]:
        """Always-available deterministic Stage 1+2 evaluation (rules + OOD + gibberish guard)."""
        ood_cases = [c for c in cases if normalize_expected_intent(c.expected.get("intent")) == "clarification_needed"]
        ood_caught = 0
        for c in ood_cases:
            q = str(c.input.get("query") or "")
            ctx = resolve_context(q, context=c.input.get("context"))
            rr = rule_based_detect(ctx, labels=DEFAULT_LABELS)
            if rr.get("is_out_of_domain") or rr.get("is_invalid_or_greeting") or is_out_of_domain_request(q) or is_gibberish_or_non_text(q):
                ood_caught += 1

        rule_matched = 0
        rule_correct = 0
        for c in cases:
            q = str(c.input.get("query") or "")
            exp = normalize_expected_intent(c.expected.get("intent"))
            ctx = resolve_context(q, context=c.input.get("context"))
            rr = rule_based_detect(ctx, labels=DEFAULT_LABELS)
            if rr.get("matched"):
                rule_matched += 1
                pred = normalize_expected_intent(to_canonical_intent(rr.get("intent")))
                if pred == exp:
                    rule_correct += 1
        return {
            "stage2_rule_coverage": round(rule_matched / len(cases), 4) if cases else 0.0,
            "stage2_rule_precision": round(rule_correct / rule_matched, 4) if rule_matched else 1.0,
            "stage2_ood_guard_recall": round(ood_caught / len(ood_cases), 4) if ood_cases else 1.0,
        }

    async def _run_pipeline_mode(
        self,
        pipe: IntentClassifierPipeline,
        cases: list[EvalCase],
        *,
        llm_enabled: bool,
        threshold: float,
    ) -> tuple[list[CaseResult], dict[str, Any], list[float], int, int]:
        orig_enabled = pipe.llm_fallback.enabled
        orig_thresh = pipe.config.confidence_threshold
        pipe.llm_fallback.enabled = llm_enabled
        pipe.config.confidence_threshold = threshold

        y_true: list[str] = []
        y_pred: list[str] = []
        confs: list[float] = []
        latencies: list[float] = []
        fallback_total = 0
        fallback_correct = 0
        in_toks = 0
        out_toks = 0
        results: list[CaseResult] = []

        try:
            for case in cases:
                self.cost_tracker.check_budget()
                query = str(case.input.get("query") or "")
                ctx_in = case.input.get("context")
                exp = normalize_expected_intent(case.expected.get("intent"))

                t0 = time.perf_counter()
                raw = await asyncio.to_thread(pipe.classify, query, ctx_in)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                latencies.append(dt_ms)

                pred = normalize_expected_intent(raw.get("canonical_intent") or raw.get("intent"))
                conf = float(raw.get("confidence", 0.0))
                fb_used = bool(raw.get("fallback_used", False))
                ok = pred == exp

                y_true.append(exp)
                y_pred.append(pred)
                confs.append(conf)

                if fb_used:
                    fallback_total += 1
                    if ok:
                        fallback_correct += 1
                    in_toks += estimate_tokens(query) + 250
                    out_toks += 60
                    self.cost_tracker.add(input_tokens=estimate_tokens(query) + 250, output_tokens=60)

                self.observer.record(
                    EvalTraceRecord(
                        component="intent",
                        duration_ms=round(dt_ms, 2),
                        model_name=pipe.config.model_version,
                        model_version=pipe.config.model_version,
                        classification_confidence=conf,
                        fallback_used=fb_used,
                        eval_scores={"correct": 1.0 if ok else 0.0},
                        metadata={"case_id": case.id, "stage": raw.get("stage")},
                    )
                )

                results.append(
                    CaseResult(
                        case_id=case.id,
                        component=self.component.value,
                        passed=ok,
                        category=case.metadata.category or exp,
                        language=case.metadata.language,
                        source=case.metadata.source.value,
                        latency_ms=round(dt_ms, 2),
                        metrics={"confidence": conf, "fallback_used": 1.0 if fb_used else 0.0},
                        expected={"intent": exp},
                        actual={
                            "intent": pred,
                            "raw_intent": raw.get("intent"),
                            "confidence": conf,
                            "stage": raw.get("stage"),
                            "fallback_used": fb_used,
                        },
                        failure_reason=None if ok else f"Expected '{exp}', predicted '{pred}' (stage={raw.get('stage')}, conf={conf:.2f})",
                    )
                )
        finally:
            pipe.llm_fallback.enabled = orig_enabled
            pipe.config.confidence_threshold = orig_thresh

        cls_metrics = compute_classification_metrics(
            y_true,
            y_pred,
            labels=["policy", "recommendation", "agentic", "clarification_needed"],
            confidences=confs,
        )
        cls_metrics["fallback_activation_rate"] = round(fallback_total / len(cases), 4) if cases else 0.0
        cls_metrics["fallback_accuracy"] = (
            round(fallback_correct / fallback_total, 4) if fallback_total > 0 else None
        )
        return results, cls_metrics, latencies, in_toks, out_toks

    async def evaluate(self, dataset: DatasetManifest | None = None) -> ComponentEvalReport:
        manifest, cases = self.load_cases(dataset)
        if not cases:
            return ComponentEvalReport(
                component=self.component.value,
                status=MetricStatus.SKIPPED,
                blocker_reason="No intent evaluation cases found.",
            )

        stage2_stats = self._eval_rule_stage_only(cases)

        if self.config.dry_run:
            return ComponentEvalReport(
                component=self.component.value,
                status=MetricStatus.SKIPPED,
                blocker_reason="Dry-run mode enabled; validated dataset and Stage 2 rules only.",
                dataset_name=manifest.name if manifest else None,
                dataset_version=manifest.version if manifest else None,
                dataset_sources=manifest.source_breakdown if manifest else {},
                sample_size=len(cases),
                metrics={
                    k: self.metric(k, v, status=MetricStatus.MEASURED)
                    for k, v in stage2_stats.items()
                },
            )

        pipe, load_err = self._try_build_live_pipeline()
        if pipe is None:
            return ComponentEvalReport(
                component=self.component.value,
                status=MetricStatus.SKIPPED,
                blocker_reason=(
                    f"Full Keras IntentClassifierPipeline unavailable in current Python environment ({load_err}). "
                    "Stage 2 deterministic rule & OOD guard metrics were still measured; run inside the Docker image "
                    "or install tensorflow to benchmark full Stage 1-5 intent classification."
                ),
                dataset_name=manifest.name if manifest else None,
                dataset_version=manifest.version if manifest else None,
                dataset_sources=manifest.source_breakdown if manifest else {},
                sample_size=len(cases),
                metrics={
                    k: self.metric(k, v, status=MetricStatus.MEASURED)
                    for k, v in stage2_stats.items()
                }
                | {
                    "accuracy": self.metric("accuracy", None, status=MetricStatus.UNAVAILABLE, reason=load_err),
                    "macro_f1": self.metric("macro_f1", None, status=MetricStatus.UNAVAILABLE, reason=load_err),
                    "weighted_f1": self.metric("weighted_f1", None, status=MetricStatus.UNAVAILABLE, reason=load_err),
                },
            )

        # 1. Primary + Fallback (default production configuration)
        default_thresh = pipe.config.confidence_threshold
        fb_configured = bool(pipe.llm_fallback_configured)
        case_results, primary_fb_metrics, latencies, in_toks, out_toks = await self._run_pipeline_mode(
            pipe, cases, llm_enabled=fb_configured, threshold=default_thresh
        )

        # 2. Primary-only comparison (LLM fallback disabled)
        _, primary_only_metrics, primary_only_lat, _, _ = await self._run_pipeline_mode(
            pipe, cases, llm_enabled=False, threshold=default_thresh
        )

        # 3. Threshold sweep (fast local sweep on primary-only + fallback-enabled if configured)
        threshold_sweep: dict[str, dict[str, Any]] = {}
        for th in self._thresholds:
            _, th_metrics, th_lat, _, _ = await self._run_pipeline_mode(
                pipe, cases, llm_enabled=fb_configured, threshold=th
            )
            threshold_sweep[f"{th:.2f}"] = {
                "accuracy": th_metrics["accuracy"],
                "macro_f1": th_metrics["macro_f1"],
                "fallback_activation_rate": th_metrics["fallback_activation_rate"],
                "p50_ms": compute_latency_stats(th_lat).p50_ms,
            }

        # 4. Optional LLM-only comparison when LLM fallback is explicitly configured
        llm_only_summary: dict[str, Any] = {"status": "unavailable", "reason": "LLM fallback not configured"}
        if fb_configured and (self._injected_llm is not None or self.config.use_live_models):
            _, llm_m, llm_lat, l_in, l_out = await self._run_pipeline_mode(
                pipe, cases, llm_enabled=True, threshold=1.01
            )
            in_toks += l_in
            out_toks += l_out
            llm_only_summary = {
                "status": "measured",
                "accuracy": llm_m["accuracy"],
                "macro_f1": llm_m["macro_f1"],
                "p50_ms": compute_latency_stats(llm_lat).p50_ms,
            }

        metrics: dict[str, Any] = {
            "accuracy": self.metric("accuracy", primary_fb_metrics["accuracy"]),
            "precision_macro": self.metric("precision_macro", primary_fb_metrics["precision_macro"]),
            "recall_macro": self.metric("recall_macro", primary_fb_metrics["recall_macro"]),
            "macro_f1": self.metric("macro_f1", primary_fb_metrics["macro_f1"]),
            "weighted_f1": self.metric("weighted_f1", primary_fb_metrics["weighted_f1"]),
            "incorrect_routing_rate": self.metric(
                "incorrect_routing_rate", primary_fb_metrics["incorrect_routing_rate"]
            ),
            "confidence_calibration_ece": self.metric(
                "confidence_calibration_ece", primary_fb_metrics["ece"]
            ),
            "llm_fallback_activation_rate": self.metric(
                "llm_fallback_activation_rate", primary_fb_metrics["fallback_activation_rate"]
            ),
            "llm_fallback_accuracy": self.metric(
                "llm_fallback_accuracy",
                primary_fb_metrics["fallback_accuracy"],
                status=(
                    MetricStatus.MEASURED
                    if primary_fb_metrics["fallback_accuracy"] is not None
                    else MetricStatus.UNAVAILABLE
                ),
                reason=None if primary_fb_metrics["fallback_accuracy"] is not None else "No fallback calls triggered",
            ),
            **{k: self.metric(k, v) for k, v in stage2_stats.items()},
        }
        for lbl, stats in primary_fb_metrics["per_class"].items():
            metrics[f"f1_{lbl}"] = self.metric(f"f1_{lbl}", stats["f1"])

        passed = sum(1 for r in case_results if r.passed)
        failed_list = [r for r in case_results if not r.passed]
        per_cat: dict[str, dict[str, float]] = {}
        for cat in sorted({r.category or "uncategorized" for r in case_results}):
            sub = [r for r in case_results if (r.category or "uncategorized") == cat]
            per_cat[cat] = {
                "accuracy": round(sum(1 for r in sub if r.passed) / len(sub), 4),
                "count": float(len(sub)),
            }

        return ComponentEvalReport(
            component=self.component.value,
            status=MetricStatus.MEASURED,
            dataset_name=manifest.name if manifest else None,
            dataset_version=manifest.version if manifest else None,
            dataset_sources=manifest.source_breakdown if manifest else {},
            sample_size=len(cases),
            passed_cases=passed,
            failed_cases_count=len(failed_list),
            metrics=metrics,
            per_category_metrics=per_cat,
            comparisons={
                "metric_backend": primary_fb_metrics["backend"],
                "confusion_matrix": {
                    "labels": primary_fb_metrics["labels"],
                    "matrix": primary_fb_metrics["confusion_matrix"],
                },
                "primary_only": {
                    "accuracy": primary_only_metrics["accuracy"],
                    "macro_f1": primary_only_metrics["macro_f1"],
                    "p50_ms": compute_latency_stats(primary_only_lat).p50_ms,
                },
                "primary_with_fallback": {
                    "accuracy": primary_fb_metrics["accuracy"],
                    "macro_f1": primary_fb_metrics["macro_f1"],
                    "fallback_activation_rate": primary_fb_metrics["fallback_activation_rate"],
                    "p50_ms": compute_latency_stats(latencies).p50_ms,
                },
                "llm_only": llm_only_summary,
                "threshold_sweep": threshold_sweep,
            },
            latency=compute_latency_stats(latencies),
            tokens_and_cost=TokenCostStats(
                input_tokens=in_toks,
                output_tokens=out_toks,
                total_tokens=in_toks + out_toks,
                estimated_cost_usd=estimate_cost_usd(
                    input_tokens=in_toks, output_tokens=out_toks, limits=self.config.cost_limits
                ),
                status=MetricStatus.ESTIMATED,
            ),
            failed_cases=failed_list,
            case_results=case_results,
        )
