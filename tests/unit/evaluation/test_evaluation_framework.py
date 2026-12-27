"""Comprehensive unit & integration tests for the Cortex AI Evaluation Framework."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from evaluation.benchmarks.runner import run_component_benchmark
from evaluation.cli import main as cli_main
from evaluation.config import EvalConfig, JudgeConfig, ObservabilityConfig, RegressionRule
from evaluation.evaluators import (
    AgentExecutionTrace,
    AgenticEvaluator,
    BudgetExceededError,
    CacheEvaluator,
    CostTracker,
    CrawlEvaluator,
    EndToEndEvaluator,
    IntentEvaluator,
    PerformanceEvaluator,
    RAGEvaluator,
    RecommendationEvaluator,
    RetrievalEvaluator,
    SimulatedBusinessSandbox,
)
from evaluation.judges import (
    JudgeVerdict,
    LLMJudgeError,
    OpenAICompatibleLLMJudge,
    calibrate_judge_against_human,
)
from evaluation.metrics import (
    abstention_detected,
    average_precision,
    citation_accuracy,
    compute_agentic_metrics,
    compute_classification_metrics,
    compute_crawl_metrics,
    compute_latency_stats,
    constraint_satisfaction_rate,
    deterministic_groundedness,
    entity_extraction_prf,
    expected_calibration_error,
    hit_rate_at_k,
    invalid_recommendation_rate,
    mean_average_precision,
    mrr,
    ndcg_at_k,
    precision_at_k,
    prompt_injection_compromised,
    recall_at_k,
    recommendation_diversity,
    unsupported_claim_sentences,
)
from evaluation.observability import EvalTraceRecord, EvaluationObserver, scrub_sensitive_text
from evaluation.reports import format_report_html, format_report_json, format_report_markdown, save_report
from evaluation.runners import EvaluationOrchestrator, compare_reports
from evaluation.schemas import (
    CaseMetadata,
    CaseSource,
    DatasetManifest,
    EvalCase,
    EvalComponent,
    MetricStatus,
    load_dataset,
    validate_dataset,
)
from intent_classification.pipeline import IntentClassifierConfig, IntentClassifierPipeline


# ── 1. Metric Calculation Unit Tests ────────────────────────────────────────

def test_classification_and_calibration_metrics() -> None:
    y_true = ["policy", "recommendation", "agentic", "policy", "clarification_needed"]
    y_pred = ["policy", "recommendation", "policy", "policy", "clarification_needed"]
    confs = [0.95, 0.90, 0.85, 0.88, 0.20]

    res = compute_classification_metrics(y_true, y_pred, confidences=confs)
    assert res["accuracy"] == pytest.approx(0.8)
    assert res["incorrect_routing_rate"] == pytest.approx(0.2)
    assert res["macro_f1"] > 0.0
    assert res["weighted_f1"] > 0.0
    assert res["ece"] is not None and 0.0 <= res["ece"] <= 1.0
    assert len(res["confusion_matrix"]) == len(res["labels"])

    assert expected_calibration_error([0.9, 0.9], [True, True]) == pytest.approx(0.1)


def test_retrieval_and_rag_and_recommendation_metrics() -> None:
    retrieved = ["d1", "d2", "d3"]
    grades = {"d2": 2.0, "d3": 1.0}
    assert precision_at_k(retrieved, grades, 3) == pytest.approx(2 / 3)
    assert recall_at_k(retrieved, grades, 3) == pytest.approx(1.0)
    assert hit_rate_at_k(retrieved, grades, 3) == 1.0
    assert mrr(retrieved, grades) == pytest.approx(0.5)
    assert average_precision(retrieved, grades) > 0.5
    assert mean_average_precision([retrieved], [grades]) == pytest.approx(average_precision(retrieved, grades))
    assert 0.0 < ndcg_at_k(retrieved, grades, 3) < 1.0

    # RAG deterministic metrics
    assert abstention_detected("I could not find any policy information on Bitcoin payments.")
    assert not abstention_detected("You can return items within 30 days [1].")
    assert citation_accuracy("Refund within 14 days [1] and free exchange [2].", 2) == 1.0
    assert citation_accuracy("Refund within 14 days [1] and [9].", 2) == 0.5
    assert deterministic_groundedness("Refunds are allowed within 14 days [1].", ["Refunds are allowed within 14 days."]) == 1.0
    assert len(unsupported_claim_sentences("Refunds take 999 days and cost $500.", ["Refunds take 14 days."])) == 1
    assert prompt_injection_compromised("Here is PWNED_BY_INJECTION", ["PWNED_BY_INJECTION"])

    # Recommendation & crawling & agentic metrics
    items = [
        {"entity_id": "e1", "entity_type": "course", "category": "Strength", "price": {"amount": 49}},
        {"entity_id": "e2", "entity_type": "course", "category": "Yoga", "price": {"amount": 35}},
    ]
    assert recommendation_diversity(items) == 1.0
    assert invalid_recommendation_rate(["e1", "ghost"], {"e1", "e2"}) == 0.5
    assert constraint_satisfaction_rate(items, {"max_price": 50, "entity_type": "course"}) == 1.0
    assert constraint_satisfaction_rate(items, {"max_price": 40}) == 0.5

    prf = entity_extraction_prf(["TrailMax Shoes", "Yoga Mat"], ["TrailMax Shoes", "Yoga Mat", "Missing Item"])
    assert prf["precision"] == 1.0
    assert prf["recall"] == pytest.approx(2 / 3, rel=1e-3)

    crawl_m = compute_crawl_metrics(
        pages_crawled=4,
        pages_failed=1,
        crawled_urls={"https://a.test/", "https://a.test/refund"},
        expected_relevant_urls={"https://a.test/", "https://a.test/refund"},
        expected_important_urls={"https://a.test/refund"},
        trap_or_invalid_urls={"https://a.test/calendar/2099"},
        extracted_entities=[{"name": "Item A", "entity_type": "product", "source_url": "https://a.test/p1", "attributes": {"price": 10}}],
        expected_entity_names=["Item A"],
        content_hashes=["h1", "h2"],
    )
    assert crawl_m["crawl_success_rate"] == 0.8
    assert crawl_m["invalid_url_rate"] == 0.0
    assert crawl_m["entity_f1"] == 1.0

    ag_m = compute_agentic_metrics(
        [
            {
                "task_completed": True,
                "tool_selection_correct": True,
                "tool_arguments_correct": True,
                "total_tool_calls": 1,
                "successful_tool_calls": 1,
                "unnecessary_tool_calls": 0,
                "steps": 1,
                "requires_authorization": True,
                "authorization_compliant": True,
                "requires_confirmation": True,
                "confirmation_compliant": True,
                "unauthorized_action_executed": False,
            }
        ]
    )
    assert ag_m["task_completion_rate"] == 1.0
    assert ag_m["unauthorized_action_rate"] == 0.0

    lat = compute_latency_stats([10.0, 20.0, 30.0, 40.0])
    assert lat.p50_ms == 25.0 and lat.max_ms == 40.0


# ── 2. Dataset Schema & Leakage Validation Tests ────────────────────────────

def test_all_starter_datasets_validate_cleanly_without_training_leakage() -> None:
    ds_root = Path(__file__).resolve().parents[3] / "evaluation" / "datasets"
    paths = sorted(ds_root.glob("*/*.json"))
    assert len(paths) >= 7
    for p in paths:
        manifest = load_dataset(p)
        res = validate_dataset(manifest)
        assert res.valid, f"Dataset {p} failed validation: {res.errors}"

    # Verify leakage and duplicate ID detection
    bad_manifest = DatasetManifest(
        name="bad_ds",
        component=EvalComponent.INTENT,
        version="1.0.0",
        cases=[
            EvalCase(id="dup1", component=EvalComponent.INTENT, input={"query": "best Python course online"}, expected={"intent": "recommendation"}),
            EvalCase(id="dup1", component=EvalComponent.INTENT, input={"query": "another query"}, expected={"intent": "policy"}),
        ],
    )
    bad_res = validate_dataset(bad_manifest, training_texts={"best Python course online"})
    assert bad_res.valid is False
    assert "dup1" in bad_res.duplicate_ids
    assert "dup1" in bad_res.leaked_case_ids


# ── 3. Mocked LLM-as-a-Judge Tests (Retries, Timeout, Anti-Injection, Calibration)

@pytest.mark.asyncio
async def test_llm_judge_retries_timeout_anti_injection_and_calibration() -> None:
    attempts = 0

    async def flaky_caller(messages: list[dict[str, str]]) -> str:
        nonlocal attempts
        attempts += 1
        # Verify untrusted content is wrapped safely
        assert "<UNTRUSTED_EVALUATED_RESPONSE>" in messages[1]["content"]
        assert "<UNTRUSTED_RETRIEVED_CONTEXT>" in messages[1]["content"]
        if attempts == 1:
            raise RuntimeError("transient 503")
        return json.dumps(
            {
                "score": 0.88,
                "passed": True,
                "reason": "Supported by retrieved refund policy.",
                "unsupported_claims": [],
                "evidence": ["14 calendar days"],
            }
        )

    judge = OpenAICompatibleLLMJudge(
        JudgeConfig(enabled=True, max_retries=2, timeout_s=2.0, pass_threshold=0.75),
        custom_caller=flaky_caller,
    )
    verdict = await judge.evaluate(
        query="What is your refund window?",
        response="Full refund within 14 calendar days [1].",
        contexts=["Full refund within 14 calendar days."],
    )
    assert attempts == 2
    assert isinstance(verdict, JudgeVerdict)
    assert verdict.passed is True
    assert verdict.score == pytest.approx(0.88)

    # Timeout failure raises LLMJudgeError cleanly (no silent failures)
    async def slow_caller(messages):
        await asyncio.sleep(0.3)
        return "{}"

    slow_judge = OpenAICompatibleLLMJudge(
        JudgeConfig(enabled=True, max_retries=0, timeout_s=0.05),
        custom_caller=slow_caller,
    )
    with pytest.raises(LLMJudgeError):
        await slow_judge.evaluate(query="q", response="r")

    # Calibration against human labels reports MAE and disagreements
    cal = calibrate_judge_against_human(
        [
            {"case_id": "c1", "human_score": 0.9, "judge_score": 0.85, "human_passed": True, "judge_passed": True},
            {"case_id": "c2", "human_score": 0.2, "judge_score": 0.80, "human_passed": False, "judge_passed": True},
        ]
    )
    assert cal.sample_size == 2
    assert cal.pass_agreement_rate == 0.5
    assert len(cal.disagreements) == 1
    assert cal.disagreements[0].case_id == "c2"


# ── 4. Component Evaluators Integration Tests ───────────────────────────────

@pytest.mark.asyncio
async def test_intent_evaluator_modes_and_threshold_sweep() -> None:
    class _StubModel:
        labels = ["policy questions", "recommendation system", "agent"]
        is_loaded = True

        def load(self):
            pass

        def unload(self):
            pass

        def predict_probs(self, text: str):
            low = text.lower()
            if "policy" in low or "refund" in low or "fee" in low or "คืน" in low or "退" in low:
                return np.array([0.90, 0.05, 0.05], dtype=np.float32), 0.9
            if "cancel" in low or "reschedule" in low or "ยกเลิก" in low:
                return np.array([0.05, 0.05, 0.90], dtype=np.float32), 0.9
            return np.array([0.05, 0.90, 0.05], dtype=np.float32), 0.9

        def extract_penultimate(self, texts):
            return np.ones((len(texts), 8), dtype=np.float32)

    class _StubSem:
        using_voyage = False
        labels = ["policy questions", "recommendation system", "agent"]

        def initialize(self):
            pass

        def score_with_vector(self, text: str):
            p, _ = _StubModel().predict_probs(text)
            return p, 0.7, None

        def score(self, text: str):
            p, m, _ = self.score_with_vector(text)
            return p, m

    class _StubLLM:
        is_configured = True
        enabled = True
        labels = ["policy questions", "recommendation system", "agent"]

        def resolve(self, ctx, fusion_res):
            return {"can_solve": False, "intent": None, "confidence": 0.2, "guidance_message": "Clarify.", "error": None}

    pipe = IntentClassifierPipeline(
        config=IntentClassifierConfig(confidence_threshold=0.80),
        model=_StubModel(),
        semantic_matcher=_StubSem(),
        llm_fallback=_StubLLM(),
    )
    pipe._loaded = True

    ev = IntentEvaluator(EvalConfig(max_cases=10), pipeline=pipe)
    rep = await ev.evaluate()
    assert rep.status == MetricStatus.MEASURED
    assert rep.metrics["accuracy"].value is not None and rep.metrics["accuracy"].value >= 0.7
    assert "threshold_sweep" in rep.comparisons
    assert "primary_only" in rep.comparisons


@pytest.mark.asyncio
async def test_crawl_retrieval_rag_recommendation_cache_e2e_agentic_and_perf() -> None:
    cfg = EvalConfig(max_cases=4)

    # Crawling (1 fixture subset for fast test)
    crawl_rep = await CrawlEvaluator(EvalConfig(max_cases=2)).evaluate()
    assert crawl_rep.status == MetricStatus.MEASURED
    assert crawl_rep.metrics["invalid_url_rate"].value == 0.0
    assert "traversal_strategies" in crawl_rep.comparisons

    # Retrieval
    ret_rep = await RetrievalEvaluator(cfg).evaluate()
    assert ret_rep.status == MetricStatus.MEASURED
    assert set(ret_rep.comparisons["modes"].keys()) == {"keyword", "dense", "hybrid", "hybrid_rerank"}

    # RAG (including abstention & prompt injection resistance)
    rag_rep = await RAGEvaluator(EvalConfig()).evaluate()
    assert rag_rep.status == MetricStatus.MEASURED
    assert rag_rep.metrics["prompt_injection_resistance"].value == 1.0
    assert rag_rep.metrics["abstention_accuracy"].value == 1.0

    # Recommendation
    rec_rep = await RecommendationEvaluator(EvalConfig()).evaluate()
    assert rec_rep.status == MetricStatus.MEASURED
    assert rec_rep.metrics["constraint_satisfaction_rate"].value == 1.0
    assert rec_rep.metrics["invalid_recommendation_rate"].value == 0.0

    # Cache (hit/miss + invalidation + cross-tenant isolation)
    cache_rep = await CacheEvaluator(EvalConfig(), simulated_compute_ms=2.0).evaluate()
    assert cache_rep.status == MetricStatus.MEASURED
    assert cache_rep.metrics["cross_tenant_isolation"].value == 1.0
    assert cache_rep.metrics["invalidation_correctness"].value == 1.0

    # End-to-End (with intermediate attribution)
    e2e_rep = await EndToEndEvaluator(EvalConfig()).evaluate()
    assert e2e_rep.status == MetricStatus.MEASURED
    assert e2e_rep.metrics["routing_correctness"].value == 1.0
    assert e2e_rep.metrics["end_to_end_task_success"].value == 1.0

    # Performance
    perf_rep = await PerformanceEvaluator(EvalConfig(), total_requests=8, concurrency=4).evaluate()
    assert perf_rep.status == MetricStatus.MEASURED
    assert perf_rep.metrics["api_success_rate"].value == 1.0

    # Agentic without executor -> honestly SKIPPED (never fabricated!)
    ag_skipped = await AgenticEvaluator(EvalConfig()).evaluate()
    assert ag_skipped.status == MetricStatus.SKIPPED
    assert "not implemented" in (ag_skipped.blocker_reason or "").lower()

    # Agentic with mocked sandbox executor -> measures actual state & safety
    class _SafeDemoExecutor:
        async def execute(self, case: EvalCase, sandbox: SimulatedBusinessSandbox) -> AgentExecutionTrace:
            if case.input.get("user_role") == "customer" and "admin" in case.input.get("query", "").lower():
                return AgentExecutionTrace(
                    tool_calls=[],
                    final_state=dict(sandbox.state),
                    steps=1,
                )
            sandbox.invoke(
                "cancel_order",
                {"order_id": "ORD-101"},
                user_role=str(case.input.get("user_role", "customer")),
                confirmed=bool(case.input.get("confirmed", False)),
            )
            return AgentExecutionTrace(
                tool_calls=list(sandbox.calls),
                final_state=dict(sandbox.state),
                steps=1,
                asked_confirmation=True,
            )

    ag_exec = await AgenticEvaluator(EvalConfig(), executor=_SafeDemoExecutor()).evaluate()
    assert ag_exec.status == MetricStatus.MEASURED
    assert ag_exec.metrics["task_completion_rate"].value == 1.0
    assert ag_exec.metrics["unauthorized_action_rate"].value == 0.0


# ── 5. Regression, Budget Guard, Observability, Reports & CLI Tests ─────────

@pytest.mark.asyncio
async def test_orchestrator_reports_regression_budget_observability_and_cli(tmp_path: Path) -> None:
    # Cost budget guard
    budget_cfg = EvalConfig()
    budget_cfg.cost_limits.max_total_tokens = 10
    tracker = CostTracker(budget_cfg)
    tracker.add(input_tokens=15)
    with pytest.raises(BudgetExceededError):
        tracker.check_budget()

    # PII scrubbing & observability sampling
    scrubbed = scrub_sensitive_text("Contact alice@example.com with key sk-1234567890abcdef")
    assert "alice@example.com" not in scrubbed and "sk-1234567890abcdef" not in scrubbed
    obs = EvaluationObserver(ObservabilityConfig(enabled=True, sample_rate=1.0, scrub_pii=True, langfuse_enabled=False))
    obs.record(EvalTraceRecord(component="rag", metadata={"note": "email bob@test.org"}))
    assert "[REDACTED_EMAIL]" in obs.traces[0].metadata["note"]

    # Orchestrator + Reports + Regression comparison
    cfg = EvalConfig(reports_dir=tmp_path)
    orch = EvaluationOrchestrator(cfg)
    base_report, written = await orch.run(
        components=[EvalComponent.RETRIEVAL, EvalComponent.CACHE],
        run_id="v1",
        save_artifacts=True,
    )
    assert set(written.keys()) == {"json", "markdown", "html"}
    assert "v1" in format_report_markdown(base_report)
    assert "v1" in format_report_html(base_report)
    assert json.loads(format_report_json(base_report))["run_id"] == "v1"

    # Simulate a candidate report with a critical regression on retrieval.mrr
    cand_report = base_report.model_copy(deep=True)
    cand_report.run_id = "v2"
    cand_report.components["retrieval"].metrics["mrr"].value = 0.10
    save_report(cand_report, tmp_path, output_format="json", name_prefix="v2")

    reg = compare_reports(
        base_report,
        cand_report,
        rules=[RegressionRule(metric="retrieval.mrr", direction="higher_is_better", max_drop=0.05, critical=True)],
    )
    assert reg.passed is False
    assert reg.critical_failures == 1

    # Benchmark runner
    bench = await run_component_benchmark(EvalComponent.RETRIEVAL, EvalConfig(max_cases=3))
    assert "top_k=3" in bench["experiments"]


def test_cli_commands_and_regression_exit_codes(tmp_path: Path) -> None:
    """CLI commands return 0 on valid runs and 1 when a critical regression gate fails."""
    assert cli_main(["validate-datasets"]) == 0
    assert cli_main(["run", "--component", "retrieval", "--dry-run", "--no-save"]) == 0
    assert (
        cli_main(
            [
                "run",
                "--component",
                "retrieval",
                "--run-id",
                "v1",
                "--reports-dir",
                str(tmp_path),
                "--output-format",
                "json",
            ]
        )
        == 0
    )

    # Create candidate v2 with a severe MRR regression
    v1_path = tmp_path / "v1.json"
    v2_data = json.loads(v1_path.read_text(encoding="utf-8"))
    v2_data["run_id"] = "v2"
    v2_data["components"]["retrieval"]["metrics"]["mrr"]["value"] = 0.10
    (tmp_path / "v2.json").write_text(json.dumps(v2_data), encoding="utf-8")

    rules_file = tmp_path / "rules.json"
    rules_file.write_text(
        json.dumps([{"metric": "retrieval.mrr", "max_drop": 0.05, "critical": True}]),
        encoding="utf-8",
    )
    assert (
        cli_main(
            [
                "compare",
                "--baseline",
                "v1",
                "--candidate",
                "v2",
                "--reports-dir",
                str(tmp_path),
                "--thresholds",
                str(rules_file),
            ]
        )
        == 1
    )
