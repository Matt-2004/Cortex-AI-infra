"""Recommendation System Evaluator: compares sparse, dense, hybrid, and hybrid+rerank with graded relevance & hard constraints."""

from __future__ import annotations

import time
from typing import Any

from app.core import config as app_config
from evaluation.evaluators.base import BaseEvaluator
from evaluation.metrics.latency_cost import compute_latency_stats
from evaluation.metrics.recommendation import (
    catalog_coverage,
    check_entity_constraints,
    constraint_satisfaction_rate,
    invalid_recommendation_rate,
    recommendation_diversity,
)
from evaluation.metrics.retrieval import mrr, ndcg_at_k, precision_at_k, recall_at_k
from evaluation.observability.tracker import EvalTraceRecord
from evaluation.schemas.dataset import DatasetManifest, EvalCase, EvalComponent
from evaluation.schemas.report import CaseResult, ComponentEvalReport, MetricStatus
from web_crawl.recommendation.config import EmbeddingConfig, RecommendationConfig, RerankerConfig, StorageConfig
from web_crawl.recommendation.pipeline import RecommendationPipeline


class RecommendationEvaluator(BaseEvaluator):
    """Evaluates Cortex's RecommendationPipeline across retrieval/rerank modes, constraints, and graded relevance."""

    component = EvalComponent.RECOMMENDATION

    def __init__(
        self,
        config=None,
        *,
        k: int = 3,
        embed_backend: str | None = None,
        reranker_backend: str = "lexical",
        **kwargs: Any,
    ) -> None:
        super().__init__(config, **kwargs)
        self.k = max(1, int(k))
        if embed_backend is not None:
            self.embed_backend = embed_backend
        elif self.config.use_live_models and app_config.VOYAGE_API_KEY:
            self.embed_backend = "voyage"
        else:
            self.embed_backend = "hash"
        self.reranker_backend = reranker_backend

    def _build_pipeline(self, cases: list[EvalCase]) -> tuple[RecommendationPipeline, dict[str, set[str]]]:
        pipe = RecommendationPipeline(
            RecommendationConfig(
                embedding=EmbeddingConfig(backend=self.embed_backend, output_dimension=512, cache_path=None),
                reranker=RerankerConfig(enabled=True, backend=self.reranker_backend),
                storage=StorageConfig(backend="memory", embedding_dim=512),
            )
        )
        ingested_sites: set[str] = set()
        valid_ids_by_site: dict[str, set[str]] = {}
        for case in cases:
            wid = str(case.input.get("website_id") or "eval_shop")
            catalog = case.input.get("catalog") or []
            if catalog and wid not in ingested_sites:
                pipe.ingest(catalog, website_id=wid)
                ingested_sites.add(wid)
                valid_ids_by_site[wid] = {e.id for e in pipe.repository.list_entities(website_id=wid)}
        return pipe, valid_ids_by_site

    async def _evaluate_mode(
        self,
        pipe: RecommendationPipeline,
        valid_ids_by_site: dict[str, set[str]],
        cases: list[EvalCase],
        mode: str,
    ) -> tuple[dict[str, float], list[float], list[CaseResult]]:
        p_scores: list[float] = []
        r_scores: list[float] = []
        ndcg_scores: list[float] = []
        mrr_scores: list[float] = []
        diversities: list[float] = []
        constraint_rates: list[float] = []
        invalid_rates: list[float] = []
        entity_accuracies: list[float] = []
        all_rec_ids: set[str] = set()
        latencies: list[float] = []
        case_results: list[CaseResult] = []

        for case in cases:
            query = str(case.input.get("query") or "")
            wid = str(case.input.get("website_id") or "eval_shop")
            top_k = int(case.input.get("top_k") or self.k)
            constraints = case.expected.get("constraints") or {}
            expect_empty = bool(case.expected.get("expect_empty", False))
            graded_names: dict[str, float] = {
                str(k_).strip().lower(): float(v_)
                for k_, v_ in (case.expected.get("graded_relevance") or {}).items()
            }

            t0 = time.perf_counter()
            resp = await pipe.recommend(query, website_id=wid, top_k=top_k, retrieval_mode=mode)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(dt_ms)

            recs = [r.model_dump(mode="json") for r in resp.recommendations]
            rec_ids = [r["entity_id"] for r in recs]
            rec_names = [str(r["name"]).strip().lower() for r in recs]
            all_rec_ids.update(rec_ids)

            valid_ids = valid_ids_by_site.get(wid, set())
            inv_rate = invalid_recommendation_rate(rec_ids, valid_ids)
            ent_acc = round(1.0 - inv_rate, 4)
            cs_rate = constraint_satisfaction_rate(recs, constraints)
            div = recommendation_diversity(recs)

            if expect_empty:
                p = 1.0 if not recs else 0.0
                r_val = 1.0 if not recs else 0.0
                nd = 1.0 if not recs else 0.0
                rr = 1.0 if not recs else 0.0
            else:
                p = precision_at_k(rec_names, graded_names, top_k)
                r_val = recall_at_k(rec_names, graded_names, top_k)
                nd = ndcg_at_k(rec_names, graded_names, top_k)
                rr = mrr(rec_names, graded_names)

            p_scores.append(p)
            r_scores.append(r_val)
            ndcg_scores.append(nd)
            mrr_scores.append(rr)
            diversities.append(div)
            constraint_rates.append(cs_rate)
            invalid_rates.append(inv_rate)
            entity_accuracies.append(ent_acc)

            violations = [
                v for item in recs for v in check_entity_constraints(item, constraints)[1]
            ]
            ok = inv_rate == 0.0 and cs_rate == 1.0 and ((not recs) if expect_empty else (nd > 0.0))

            if mode == "hybrid_rerank":
                self.observer.record(
                    EvalTraceRecord(
                        component="recommendation",
                        duration_ms=round(dt_ms, 2),
                        retrieval_results_count=len(recs),
                        eval_scores={"ndcg": nd, "constraint_satisfaction": cs_rate},
                        metadata={"case_id": case.id, "mode": mode},
                    )
                )

            case_results.append(
                CaseResult(
                    case_id=case.id,
                    component=self.component.value,
                    passed=ok,
                    category=case.metadata.category or wid,
                    language=case.metadata.language,
                    source=case.metadata.source.value,
                    latency_ms=round(dt_ms, 2),
                    metrics={
                        f"precision@{top_k}": round(p, 4),
                        f"recall@{top_k}": round(r_val, 4),
                        f"ndcg@{top_k}": round(nd, 4),
                        "mrr": round(rr, 4),
                        "constraint_satisfaction": cs_rate,
                        "invalid_recommendation_rate": inv_rate,
                    },
                    expected={"expect_empty": expect_empty, "constraints": constraints, "graded_relevance": graded_names},
                    actual={"recommended_names": [r["name"] for r in recs], "constraint_violations": violations},
                    failure_reason=None if ok else (
                        f"Constraint violations: {violations}" if violations else f"Unexpected recommendations: {[r['name'] for r in recs]}"
                    ),
                )
            )

        total_catalog = sum(len(s) for s in valid_ids_by_site.values())
        n = max(1, len(cases))
        summary = {
            f"precision@{self.k}": round(sum(p_scores) / n, 4),
            f"recall@{self.k}": round(sum(r_scores) / n, 4),
            f"ndcg@{self.k}": round(sum(ndcg_scores) / n, 4),
            "mrr": round(sum(mrr_scores) / n, 4),
            "catalog_coverage": catalog_coverage(all_rec_ids, total_catalog),
            "recommendation_diversity": round(sum(diversities) / n, 4),
            "constraint_satisfaction_rate": round(sum(constraint_rates) / n, 4),
            "entity_accuracy": round(sum(entity_accuracies) / n, 4),
            "invalid_recommendation_rate": round(sum(invalid_rates) / n, 4),
            "p50_ms": compute_latency_stats(latencies).p50_ms,
        }
        return summary, latencies, case_results

    async def evaluate(self, dataset: DatasetManifest | None = None) -> ComponentEvalReport:
        manifest, cases = self.load_cases(dataset)
        if not cases:
            return ComponentEvalReport(
                component=self.component.value,
                status=MetricStatus.SKIPPED,
                blocker_reason="No recommendation evaluation cases found.",
            )

        if self.config.dry_run:
            return ComponentEvalReport(
                component=self.component.value,
                status=MetricStatus.SKIPPED,
                blocker_reason="Dry-run mode enabled; validated recommendation dataset only.",
                dataset_name=manifest.name if manifest else None,
                dataset_version=manifest.version if manifest else None,
                dataset_sources=manifest.source_breakdown if manifest else {},
                sample_size=len(cases),
            )

        pipe, valid_ids_by_site = self._build_pipeline(cases)
        mode_comparisons: dict[str, dict[str, float]] = {}
        primary_results: list[CaseResult] = []
        primary_latencies: list[float] = []

        for mode in ("sparse_only", "dense_only", "hybrid_rrf", "hybrid_rerank"):
            summary, lats, results = await self._evaluate_mode(pipe, valid_ids_by_site, cases, mode)
            mode_comparisons[mode] = summary
            if mode == "hybrid_rerank":
                primary_results = results
                primary_latencies = lats

        rrf_ndcg = mode_comparisons["hybrid_rrf"][f"ndcg@{self.k}"]
        rerank_ndcg = mode_comparisons["hybrid_rerank"][f"ndcg@{self.k}"]
        rerank_cost_benefit = {
            f"ndcg@{self.k}_delta": round(rerank_ndcg - rrf_ndcg, 4),
            "p50_latency_delta_ms": round(
                mode_comparisons["hybrid_rerank"]["p50_ms"] - mode_comparisons["hybrid_rrf"]["p50_ms"], 2
            ),
        }

        primary = mode_comparisons["hybrid_rerank"]
        metrics = {k: self.metric(k, v) for k, v in primary.items() if k != "p50_ms"}
        passed = sum(1 for r in primary_results if r.passed)
        failed = [r for r in primary_results if not r.passed]

        per_cat: dict[str, dict[str, float]] = {}
        for cat in sorted({r.category or "general" for r in primary_results}):
            sub = [r for r in primary_results if (r.category or "general") == cat]
            per_cat[cat] = {
                "pass_rate": round(sum(1 for r in sub if r.passed) / len(sub), 4),
                "constraint_satisfaction": round(
                    sum(float(r.metrics.get("constraint_satisfaction") or 0.0) for r in sub) / len(sub), 4
                ),
            }

        return ComponentEvalReport(
            component=self.component.value,
            status=MetricStatus.MEASURED,
            dataset_name=manifest.name if manifest else None,
            dataset_version=manifest.version if manifest else None,
            dataset_sources=manifest.source_breakdown if manifest else {},
            sample_size=len(cases),
            passed_cases=passed,
            failed_cases_count=len(failed),
            metrics=metrics,
            per_category_metrics=per_cat,
            comparisons={
                "modes": mode_comparisons,
                "reranker_cost_benefit": rerank_cost_benefit,
            },
            latency=compute_latency_stats(primary_latencies),
            failed_cases=failed,
            case_results=primary_results,
        )
