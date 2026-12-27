"""Retrieval Evaluator: compares keyword, dense, hybrid, and hybrid+rerank independently of LLM generation."""

from __future__ import annotations

import time
from typing import Any

from app.core import config as app_config
from evaluation.evaluators.base import BaseEvaluator
from evaluation.metrics.latency_cost import compute_latency_stats
from evaluation.metrics.retrieval import (
    average_precision,
    hit_rate_at_k,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from evaluation.observability.tracker import EvalTraceRecord
from evaluation.schemas.dataset import DatasetManifest, EvalCase, EvalComponent
from evaluation.schemas.report import CaseResult, ComponentEvalReport, MetricStatus
from web_crawl.recommendation.config import EmbeddingConfig, RerankerConfig
from web_crawl.recommendation.embeddings.encoder import build_embedding_service
from web_crawl.recommendation.ranking.cross_encoder import CrossEncoderReranker
from web_crawl.recommendation.retrieval.dense_retriever import DenseRetriever
from web_crawl.recommendation.retrieval.fusion import FusedCandidate, reciprocal_rank_fusion
from web_crawl.recommendation.retrieval.sparse_retriever import SparseRetriever
from web_crawl.recommendation.schemas.entity import UniversalEntity
from web_crawl.recommendation.storage.repository import InMemoryRepository


class RetrievalEvaluator(BaseEvaluator):
    """Evaluates retrieval quality independently from answer generation across 4 retrieval modes."""

    component = EvalComponent.RETRIEVAL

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

    def _build_corpus(self, cases: list[EvalCase]) -> tuple[InMemoryRepository, dict[str, UniversalEntity]]:
        repo = InMemoryRepository()
        emb_svc = build_embedding_service(
            EmbeddingConfig(backend=self.embed_backend, output_dimension=512, cache_path=None)
        )
        seen: dict[str, UniversalEntity] = {}
        for case in cases:
            for doc in case.input.get("corpus") or []:
                doc_id = str(doc["id"])
                if doc_id in seen:
                    continue
                seen[doc_id] = UniversalEntity(
                    id=doc_id,
                    website_id=str(doc.get("website_id", "eval_site")),
                    entity_type=str(doc.get("doc_type", "document")),
                    name=str(doc.get("title", doc_id)),
                    description=str(doc.get("content", "")),
                    category=doc.get("category"),
                    tags=list(doc.get("tags") or []),
                    semantic_text=f"{doc.get('title', '')}. {doc.get('content', '')}".strip(),
                    content_hash=doc_id,
                )
        entities = list(seen.values())
        if entities:
            mat, _, _ = emb_svc.embed_texts([e.semantic_text for e in entities])
            emb_map = {e.id: mat[i] for i, e in enumerate(entities)}
            repo.upsert_entities(
                entities,
                embeddings=emb_map,
                model_name=emb_svc.model_name,
                model_version=emb_svc.model_version,
            )
        return repo, seen

    def _run_mode(
        self,
        *,
        mode: str,
        cases: list[EvalCase],
        repo: InMemoryRepository,
        entities_by_id: dict[str, UniversalEntity],
    ) -> tuple[dict[str, float], list[float], list[CaseResult]]:
        emb_svc = build_embedding_service(
            EmbeddingConfig(backend=self.embed_backend, output_dimension=512, cache_path=None)
        )
        dense = DenseRetriever(repo, emb_svc)
        sparse = SparseRetriever(repo)
        reranker = CrossEncoderReranker(RerankerConfig(enabled=(mode == "hybrid_rerank"), backend=self.reranker_backend))

        all_entities = list(entities_by_id.values())
        allowed_ids = set(entities_by_id.keys())

        p_list: list[float] = []
        r_list: list[float] = []
        hr_list: list[float] = []
        mrr_list: list[float] = []
        ap_list: list[float] = []
        ndcg_list: list[float] = []
        latencies: list[float] = []
        case_results: list[CaseResult] = []

        for case in cases:
            query = str(case.input.get("query") or "")
            raw_rel = case.expected.get("relevant_ids") or {}
            relevant: dict[str, float] | set[str] = (
                {str(k): float(v) for k, v in raw_rel.items()}
                if isinstance(raw_rel, dict)
                else {str(x) for x in raw_rel}
            )
            top_k = int(case.input.get("top_k") or self.k)

            t0 = time.perf_counter()
            d_hits = dense.retrieve(query, allowed_ids=allowed_ids, top_k=20) if mode in ("dense", "hybrid", "hybrid_rerank") else []
            s_hits = sparse.retrieve(query, candidates=all_entities, top_k=20) if mode in ("keyword", "hybrid", "hybrid_rerank") else []

            if mode == "keyword":
                ranked_ids = [eid for eid, _ in s_hits[:top_k]]
            elif mode == "dense":
                ranked_ids = [eid for eid, _ in d_hits[:top_k]]
            else:
                fused = reciprocal_rank_fusion(d_hits, s_hits, top_k=20)
                if mode == "hybrid_rerank" and fused:
                    pairs = [(entities_by_id[f.entity_id], f) for f in fused if f.entity_id in entities_by_id]
                    reranked, _ = reranker.rerank(query, pairs)
                    reranked.sort(
                        key=lambda r: (r.calibrated_score if r.calibrated_score is not None else r.fused.rrf_score),
                        reverse=True,
                    )
                    ranked_ids = [r.entity.id for r in reranked[:top_k]]
                else:
                    ranked_ids = [f.entity_id for f in fused[:top_k]]
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(dt_ms)

            p = precision_at_k(ranked_ids, relevant, top_k)
            rec = recall_at_k(ranked_ids, relevant, top_k)
            hr = hit_rate_at_k(ranked_ids, relevant, top_k)
            rr = mrr(ranked_ids, relevant)
            ap = average_precision(ranked_ids, relevant, k=top_k)
            nd = ndcg_at_k(ranked_ids, relevant, top_k)

            p_list.append(p)
            r_list.append(rec)
            hr_list.append(hr)
            mrr_list.append(rr)
            ap_list.append(ap)
            ndcg_list.append(nd)

            ok = hr > 0.0
            if mode == "hybrid_rerank":
                self.observer.record(
                    EvalTraceRecord(
                        component="retrieval",
                        duration_ms=round(dt_ms, 2),
                        retrieval_results_count=len(ranked_ids),
                        eval_scores={"ndcg": nd, "mrr": rr, "hit_rate": hr},
                        metadata={"case_id": case.id, "mode": mode},
                    )
                )
            case_results.append(
                CaseResult(
                    case_id=case.id,
                    component=self.component.value,
                    passed=ok,
                    category=case.metadata.category or "general",
                    language=case.metadata.language,
                    source=case.metadata.source.value,
                    latency_ms=round(dt_ms, 2),
                    metrics={
                        f"precision@{top_k}": round(p, 4),
                        f"recall@{top_k}": round(rec, 4),
                        f"hit_rate@{top_k}": round(hr, 4),
                        "mrr": round(rr, 4),
                        "ap": round(ap, 4),
                        f"ndcg@{top_k}": round(nd, 4),
                    },
                    expected={"relevant_ids": list(relevant.keys()) if isinstance(relevant, dict) else sorted(relevant)},
                    actual={"retrieved_ids": ranked_ids},
                    failure_reason=None if ok else f"No relevant documents found in top-{top_k}: got {ranked_ids}",
                )
            )

        n = max(1, len(cases))
        summary = {
            f"precision@{self.k}": round(sum(p_list) / n, 4),
            f"recall@{self.k}": round(sum(r_list) / n, 4),
            f"hit_rate@{self.k}": round(sum(hr_list) / n, 4),
            "mrr": round(sum(mrr_list) / n, 4),
            "map": round(sum(ap_list) / n, 4),
            f"ndcg@{self.k}": round(sum(ndcg_list) / n, 4),
            "p50_ms": compute_latency_stats(latencies).p50_ms,
        }
        return summary, latencies, case_results

    async def evaluate(self, dataset: DatasetManifest | None = None) -> ComponentEvalReport:
        manifest, cases = self.load_cases(dataset)
        if not cases:
            return ComponentEvalReport(
                component=self.component.value,
                status=MetricStatus.SKIPPED,
                blocker_reason="No retrieval evaluation cases found.",
            )

        if self.config.dry_run:
            return ComponentEvalReport(
                component=self.component.value,
                status=MetricStatus.SKIPPED,
                blocker_reason="Dry-run mode enabled; validated retrieval dataset only.",
                dataset_name=manifest.name if manifest else None,
                dataset_version=manifest.version if manifest else None,
                dataset_sources=manifest.source_breakdown if manifest else {},
                sample_size=len(cases),
            )

        repo, entities_by_id = self._build_corpus(cases)
        comparisons: dict[str, dict[str, float]] = {}
        primary_results: list[CaseResult] = []
        primary_latencies: list[float] = []

        for mode in ("keyword", "dense", "hybrid", "hybrid_rerank"):
            summary, lats, results = self._run_mode(
                mode=mode, cases=cases, repo=repo, entities_by_id=entities_by_id
            )
            comparisons[mode] = summary
            if mode == "hybrid_rerank":
                primary_results = results
                primary_latencies = lats

        best = comparisons["hybrid_rerank"]
        metrics = {
            k: self.metric(k, v)
            for k, v in best.items()
            if k != "p50_ms"
        }

        passed = sum(1 for r in primary_results if r.passed)
        failed = [r for r in primary_results if not r.passed]
        per_cat: dict[str, dict[str, float]] = {}
        for cat in sorted({r.category or "general" for r in primary_results}):
            sub = [r for r in primary_results if (r.category or "general") == cat]
            per_cat[cat] = {
                "hit_rate": round(sum(1 for r in sub if r.passed) / len(sub), 4),
                "mrr": round(sum(float(r.metrics.get("mrr") or 0.0) for r in sub) / len(sub), 4),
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
            comparisons={"modes": comparisons},
            latency=compute_latency_stats(primary_latencies),
            failed_cases=failed,
            case_results=primary_results,
        )
