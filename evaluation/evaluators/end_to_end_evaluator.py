"""End-to-End Evaluator: runs full AIService workflow and attributes failures to specific components."""

from __future__ import annotations

import json
import time
from typing import Any
from uuid import uuid4

from app.schemas.ai import AIProcessRequest
from app.services.ai_service import (
    AIService,
    PolicyRAGPipelineHandler,
    RecommendationPipelineHandler,
    UnsupportedPipelineHandler,
)
from app.services.crawl_service import CrawlService
from app.services.intent_service import IntentService
from app.services.recommendation_service import RecommendationService
from evaluation.evaluators.base import BaseEvaluator
from evaluation.metrics.latency_cost import compute_latency_stats, estimate_cost_usd, estimate_tokens
from evaluation.metrics.recommendation import constraint_satisfaction_rate
from evaluation.observability.tracker import EvalTraceRecord
from evaluation.schemas.dataset import DatasetManifest, EvalCase, EvalComponent
from evaluation.schemas.report import CaseResult, ComponentEvalReport, MetricStatus, TokenCostStats
from intent_classification.context import DEFAULT_LABELS, to_canonical_intent
from intent_classification.rules import is_out_of_domain_request, rule_based_detect
from web_crawl.recommendation.config import EmbeddingConfig, RecommendationConfig, RerankerConfig, StorageConfig
from web_crawl.recommendation.pipeline import RecommendationPipeline


class _DeterministicOfflineIntentPipeline:
    """Uses Cortex's real Stage 2 rules + OOD guard with lightweight keyword routing for offline E2E harnesses."""

    is_loaded = True
    labels = DEFAULT_LABELS
    llm_fallback_configured = False

    class _Cfg:
        model_version = "offline-rule-harness"
        config_version = "v1"
        confidence_threshold = 0.80
        llm_fallback_enabled = False
        groq_model = "none"

    config = _Cfg()

    def load(self) -> None:
        pass

    def close(self) -> None:
        pass

    def classify(self, query: str, context: Any = None, *, include_query_vector: bool = False) -> dict[str, Any]:
        from intent_classification.context import resolve_context

        ctx = resolve_context(query, context=context)
        if is_out_of_domain_request(ctx["raw_query"]):
            return {
                "intent": None,
                "canonical_intent": None,
                "confidence": 0.0,
                "stage": "clarification_needed",
                "message": "Please ask a policy, recommendation, or account action question.",
                "language": ctx["language"],
                "fallback_used": False,
                "model_version": self.config.model_version,
                "scores": None,
            }
        rr = rule_based_detect(ctx, labels=self.labels)
        if rr["matched"]:
            return {
                "intent": rr["intent"],
                "canonical_intent": to_canonical_intent(rr["intent"]),
                "confidence": float(rr["confidence"]),
                "stage": "rule_based",
                "message": rr["intent"],
                "language": ctx["language"],
                "fallback_used": False,
                "model_version": self.config.model_version,
                "scores": None,
            }

        low = ctx["raw_query"].lower()
        if any(w in low for w in ("policy", "refund", "return", "warranty", "shipping", "นโยบาย", "退货")):
            raw = "policy questions"
        elif any(w in low for w in ("cancel", "order #", "reschedule", "book ", "track parcel")):
            raw = "agent"
        elif any(w in low for w in ("recommend", "suggest", "course", "shoes", "hotel", "under $", "best ")):
            raw = "recommendation system"
        else:
            return {
                "intent": None,
                "canonical_intent": None,
                "confidence": 0.25,
                "stage": "clarification_needed",
                "message": "Could you clarify your request?",
                "language": ctx["language"],
                "fallback_used": False,
                "model_version": self.config.model_version,
                "scores": None,
            }
        return {
            "intent": raw,
            "canonical_intent": to_canonical_intent(raw),
            "confidence": 0.88,
            "stage": "prediction_fusion",
            "message": raw,
            "language": ctx["language"],
            "fallback_used": False,
            "model_version": self.config.model_version,
            "scores": None,
        }


class EndToEndEvaluator(BaseEvaluator):
    """Evaluates full AIService routing & execution with intermediate stage failure attribution."""

    component = EvalComponent.END_TO_END

    def __init__(
        self,
        config=None,
        *,
        ai_service: AIService | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(config, **kwargs)
        self._injected_ai = ai_service

    async def _build_default_ai_service(self, cases: list[EvalCase]) -> tuple[AIService, str]:
        if self._injected_ai is not None:
            return self._injected_ai, "injected_ai_service"

        rec_pipe = RecommendationPipeline(
            RecommendationConfig(
                embedding=EmbeddingConfig(backend="hash", output_dimension=512, cache_path=None),
                reranker=RerankerConfig(enabled=True, backend="lexical"),
                storage=StorageConfig(backend="memory", embedding_dim=512),
            )
        )
        rec_svc = RecommendationService(pipeline=rec_pipe)
        ingested: set[str] = set()
        for c in cases:
            wid = str(c.input.get("website_id") or "")
            cat = c.input.get("catalog") or []
            if wid and cat and wid not in ingested:
                await rec_svc.ingest(cat, website_id=wid)
                ingested.add(wid)

        policy_kb: dict[str, str] = {}
        for c in cases:
            for k, v in (c.input.get("policy_facts") or {}).items():
                policy_kb[str(k)] = str(v)

        async def _mock_policy_stream(org_id, question, top_k, history, session_id=None, query_vector=None):
            matched_fact = next(
                (fact for kw, fact in policy_kb.items() if kw.lower() in question.lower()),
                "Returns are accepted within 30 days with receipt [1].",
            )
            yield f"event: sources\ndata: {json.dumps([{'n': 1, 'title': 'Store Policy', 'text': matched_fact}])}\n\n"
            yield f"event: token\ndata: {json.dumps({'text': matched_fact})}\n\n"
            yield "event: done\ndata: {}\n\n"

        intent_svc = IntentService(pipeline=_DeterministicOfflineIntentPipeline())  # type: ignore[arg-type]
        ai_svc = AIService(
            intent_service=intent_svc,
            crawl_service=CrawlService(),
            recommendation_service=rec_svc,
            handlers={
                "policy": PolicyRAGPipelineHandler(stream_fn=_mock_policy_stream),
                "recommendation": RecommendationPipelineHandler(rec_svc),
                "agentic": UnsupportedPipelineHandler(name="agentic_pipeline", canonical_intent="agentic"),
            },
        )
        return ai_svc, "offline_harness"

    async def evaluate(self, dataset: DatasetManifest | None = None) -> ComponentEvalReport:
        manifest, cases = self.load_cases(dataset)
        if not cases:
            return ComponentEvalReport(
                component=self.component.value,
                status=MetricStatus.SKIPPED,
                blocker_reason="No end-to-end evaluation cases found.",
            )

        if self.config.dry_run:
            return ComponentEvalReport(
                component=self.component.value,
                status=MetricStatus.SKIPPED,
                blocker_reason="Dry-run mode enabled; validated end-to-end dataset only.",
                dataset_name=manifest.name if manifest else None,
                dataset_version=manifest.version if manifest else None,
                dataset_sources=manifest.source_breakdown if manifest else {},
                sample_size=len(cases),
            )

        ai_svc, mode_label = await self._build_default_ai_service(cases)
        case_results: list[CaseResult] = []
        latencies: list[float] = []
        routing_ok_count = 0
        answer_ok_count = 0
        constraint_scores: list[float] = []
        error_count = 0
        failure_attribution: dict[str, int] = {}
        in_toks = 0
        out_toks = 0

        for case in cases:
            self.cost_tracker.check_budget()
            msg = str(case.input.get("message") or case.input.get("query") or "")
            wid = case.input.get("website_id")
            org_id = uuid4() if case.input.get("with_organization_id") else None

            t0 = time.perf_counter()
            err_str: str | None = None
            res: dict[str, Any] = {}
            try:
                res = await ai_svc.process(
                    AIProcessRequest(
                        message=msg,
                        website_id=wid,
                        organization_id=org_id,
                    )
                )
            except Exception as exc:
                err_str = f"{type(exc).__name__}: {exc}"
                error_count += 1
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(dt_ms)

            exp_intent = case.expected.get("canonical_intent")
            exp_status = case.expected.get("status")
            exp_pipeline = case.expected.get("pipeline")
            required_terms = [str(x) for x in (case.expected.get("required_terms") or [])]
            constraints = case.expected.get("constraints") or {}

            actual_intent = (res.get("intent") or {}).get("canonical_intent")
            actual_pipeline = (res.get("pipeline") or {}).get("pipeline")
            actual_status = res.get("status")
            leaked_vector = "_query_vector" in (res.get("intent") or {})

            routing_ok = (
                err_str is None
                and actual_intent == exp_intent
                and (exp_pipeline is None or actual_pipeline == exp_pipeline)
                and (exp_status is None or actual_status == exp_status)
                and not leaked_vector
            )
            if routing_ok:
                routing_ok_count += 1

            # Extract answer or recommendations text for content & constraint check
            pipe_data = (res.get("pipeline") or {}).get("data") or {}
            recs = pipe_data.get("recommendations") or []
            blob = json.dumps(pipe_data, ensure_ascii=False).lower()
            answer_ok = (
                all(t.lower() in blob for t in required_terms)
                if required_terms
                else True
            )
            if answer_ok:
                answer_ok_count += 1

            cs_rate = constraint_satisfaction_rate(recs, constraints) if constraints else 1.0
            constraint_scores.append(cs_rate)

            passed = routing_ok and answer_ok and cs_rate == 1.0
            blame: str | None = None
            failure_reason: str | None = None
            if err_str:
                blame = "runtime_error"
                failure_reason = err_str
            elif leaked_vector:
                blame = "orchestration_security"
                failure_reason = "Internal _query_vector leaked into API intent response!"
            elif actual_intent != exp_intent:
                blame = "intent_classification"
                failure_reason = f"Intent mismatch: expected {exp_intent!r}, got {actual_intent!r}"
            elif exp_pipeline and actual_pipeline != exp_pipeline:
                blame = "pipeline_routing"
                failure_reason = f"Pipeline mismatch: expected {exp_pipeline!r}, got {actual_pipeline!r}"
            elif exp_status and actual_status != exp_status:
                blame = actual_pipeline or "pipeline_execution"
                failure_reason = f"Status mismatch: expected {exp_status!r}, got {actual_status!r}"
            elif cs_rate < 1.0:
                blame = "recommendation_constraints"
                failure_reason = f"Constraint satisfaction failed ({cs_rate:.2f})"
            elif not answer_ok:
                blame = actual_pipeline or "response_generation"
                failure_reason = f"Required terms {required_terms} missing from output."

            if blame:
                failure_attribution[blame] = failure_attribution.get(blame, 0) + 1

            in_toks += estimate_tokens(msg)
            out_toks += estimate_tokens(blob[:400])
            self.cost_tracker.add(input_tokens=estimate_tokens(msg), output_tokens=estimate_tokens(blob[:400]))

            self.observer.record(
                EvalTraceRecord(
                    component="end_to_end",
                    duration_ms=round(dt_ms, 2),
                    classification_confidence=(res.get("intent") or {}).get("confidence"),
                    fallback_used=(res.get("intent") or {}).get("fallback_used"),
                    error=err_str,
                    eval_scores={"task_success": 1.0 if passed else 0.0, "routing_ok": 1.0 if routing_ok else 0.0},
                    metadata={"case_id": case.id, "blame": blame},
                )
            )
            case_results.append(
                CaseResult(
                    case_id=case.id,
                    component=self.component.value,
                    passed=passed,
                    category=case.metadata.category or str(exp_intent or "clarification"),
                    language=case.metadata.language,
                    source=case.metadata.source.value,
                    latency_ms=round(dt_ms, 2),
                    metrics={"routing_ok": 1.0 if routing_ok else 0.0, "constraint_satisfaction": cs_rate},
                    expected={"canonical_intent": exp_intent, "pipeline": exp_pipeline, "status": exp_status},
                    actual={"canonical_intent": actual_intent, "pipeline": actual_pipeline, "status": actual_status},
                    intermediate={
                        "intent_stage": (res.get("intent") or {}).get("stage"),
                        "intent_confidence": (res.get("intent") or {}).get("confidence"),
                        "failure_component": blame,
                    },
                    failure_reason=failure_reason,
                    error=err_str,
                )
            )

        n = max(1, len(cases))
        passed_n = sum(1 for r in case_results if r.passed)
        failed = [r for r in case_results if not r.passed]

        # Consistency check: repeat first case and confirm identical intent & status
        consistency = 1.0
        if cases:
            first = cases[0]
            first_msg = str(first.input.get("message") or first.input.get("query") or "")
            r1 = await ai_svc.process(
                AIProcessRequest(
                    message=first_msg,
                    website_id=first.input.get("website_id"),
                    organization_id=uuid4() if first.input.get("with_organization_id") else None,
                )
            )
            r2 = await ai_svc.process(
                AIProcessRequest(
                    message=first_msg,
                    website_id=first.input.get("website_id"),
                    organization_id=uuid4() if first.input.get("with_organization_id") else None,
                )
            )
            consistency = 1.0 if (
                r1.get("status") == r2.get("status")
                and (r1.get("intent") or {}).get("canonical_intent") == (r2.get("intent") or {}).get("canonical_intent")
            ) else 0.0

        est_cost = estimate_cost_usd(
            input_tokens=in_toks, output_tokens=out_toks, limits=self.config.cost_limits
        )
        metrics = {
            "end_to_end_task_success": self.metric("end_to_end_task_success", round(passed_n / n, 4)),
            "routing_correctness": self.metric("routing_correctness", round(routing_ok_count / n, 4)),
            "final_answer_correctness": self.metric("final_answer_correctness", round(answer_ok_count / n, 4)),
            "user_constraint_satisfaction": self.metric(
                "user_constraint_satisfaction", round(sum(constraint_scores) / n, 4)
            ),
            "response_consistency": self.metric("response_consistency", consistency),
            "error_rate": self.metric("error_rate", round(error_count / n, 4)),
            "estimated_cost_per_request_usd": self.metric(
                "estimated_cost_per_request_usd", round(est_cost / n, 6), status=MetricStatus.ESTIMATED, unit="USD"
            ),
        }

        return ComponentEvalReport(
            component=self.component.value,
            status=MetricStatus.MEASURED,
            dataset_name=manifest.name if manifest else None,
            dataset_version=manifest.version if manifest else None,
            dataset_sources=manifest.source_breakdown if manifest else {},
            sample_size=len(cases),
            passed_cases=passed_n,
            failed_cases_count=len(failed),
            metrics=metrics,
            comparisons={
                "execution_mode": mode_label,
                "failure_attribution": failure_attribution,
            },
            latency=compute_latency_stats(latencies),
            tokens_and_cost=TokenCostStats(
                input_tokens=in_toks,
                output_tokens=out_toks,
                total_tokens=in_toks + out_toks,
                estimated_cost_usd=est_cost,
                status=MetricStatus.ESTIMATED,
            ),
            failed_cases=failed,
            case_results=case_results,
        )
