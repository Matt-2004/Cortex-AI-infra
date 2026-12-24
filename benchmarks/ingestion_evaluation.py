"""Ground-truth quantitative evaluation of the Universal Website Ingestion Architecture
across 8 controlled multi-domain website fixtures (e-commerce, courses, fitness, hotel,
local services, policy-heavy, Next.js JS-rendered, and previously unseen multi-entity coworking).

Run:
    ./.venv/bin/python -m benchmarks.ingestion_evaluation
"""

from __future__ import annotations

import asyncio
import json
import math
import time
from typing import Any

from app.repositories.cache import build_cache_service
from tests.conftest import FakeRedisClient
from tests.fixtures.websites import WebsiteFixture, all_evaluation_fixtures
from web_crawl.crawler import HttpFallbackCrawler
from web_crawl.recommendation.config import EmbeddingConfig, RecommendationConfig, RerankerConfig
from web_crawl.recommendation.pipeline import RecommendationPipeline
from website_ingestion import (
    InMemoryIngestionStore,
    IngestionJobRecord,
    IngestionOptions,
    SharedEmbeddingService,
    UniversalWebsiteIngestionPipeline,
    WebsiteRecord,
    derive_website_identity,
)


def _dcg(relevances: list[int]) -> float:
    return sum(rel / math.log2(idx + 2) for idx, rel in enumerate(relevances))


def _ndcg_at_k(ranked_items: list[str], relevant_set: set[str], k: int = 3) -> float:
    top = ranked_items[:k]
    rels = [1 if item in relevant_set else 0 for item in top]
    dcg = _dcg(rels)
    ideal_count = min(k, len(relevant_set))
    idcg = _dcg([1] * ideal_count)
    return (dcg / idcg) if idcg > 0 else 1.0


async def evaluate_single_fixture(fx: WebsiteFixture) -> dict[str, Any]:
    fake_redis = FakeRedisClient()
    cache = build_cache_service(redis_client=fake_redis, environment="eval", jitter_ratio=0.0)
    store = InMemoryIngestionStore()
    rec_pipe = RecommendationPipeline(
        RecommendationConfig(
            embedding=EmbeddingConfig(backend="hash", cache_path=None),
            reranker=RerankerConfig(backend="lexical"),
        )
    )
    emb = SharedEmbeddingService(backend="hash", dimension=512, cache=cache)
    emb.load()

    identity = derive_website_identity(fx.root_url, tenant_id="eval", resolve_dns=False)
    website = WebsiteRecord(
        website_id=identity.website_id,
        tenant_id="eval",
        root_url=identity.root_url,
        canonical_root_url=identity.canonical_root_url,
        domain=identity.domain,
    )

    # ── Cold ingestion run ──────────────────────────────────────────────────
    crawler = HttpFallbackCrawler(
        allow_private_networks=False,
        resolve_dns=False,
        transport=fx.build_transport(),
    )
    await crawler.start()
    try:
        pipeline = UniversalWebsiteIngestionPipeline(
            store=store,
            embedding_service=emb,
            recommendation_repository=rec_pipe.repository,
            schema_registry=rec_pipe.registry,
            cache=cache,
            crawler=crawler,
            allow_private_networks=False,
            resolve_dns=False,
        )
        t0 = time.perf_counter()
        job1 = IngestionJobRecord(
            job_id=f"eval_{fx.name}_cold",
            website_id=website.website_id,
            tenant_id="eval",
            url=website.root_url,
            options=IngestionOptions(max_pages=30, max_depth=3, rate_limit_delay_s=0.0),
        )
        job1, website = await pipeline.run(job=job1, website=website)
        cold_latency_ms = (time.perf_counter() - t0) * 1000.0

        # Warm incremental refresh run (identical site, verifies 304 + zero wasted embeddings)
        t1 = time.perf_counter()
        job2 = IngestionJobRecord(
            job_id=f"eval_{fx.name}_refresh",
            website_id=website.website_id,
            tenant_id="eval",
            url=website.root_url,
            is_refresh=True,
            options=IngestionOptions(max_pages=30, max_depth=3, rate_limit_delay_s=0.0),
        )
        job2, website = await pipeline.run(job=job2, website=website)
        refresh_latency_ms = (time.perf_counter() - t1) * 1000.0
    finally:
        await crawler.close()

    # ── 1. Relevant Page Discovery Recall & Trap Blocking ───────────────────
    pages_map = store.get_pages_map(website.website_id)
    crawled_urls = set(pages_map.keys())
    found_relevant = crawled_urls & fx.expected_relevant_urls
    discovery_recall = (
        len(found_relevant) / len(fx.expected_relevant_urls) if fx.expected_relevant_urls else 1.0
    )
    traps_leaked = len(crawled_urls & fx.expected_trap_urls)

    # ── 2. Multi-Label Page Classification Precision / Recall / F1 ──────────
    cls_tp = cls_fp = cls_fn = 0
    for url, expected_labels in fx.expected_page_labels.items():
        pred_labels = set((pages_map.get(url) or {}).get("page_types") or [])
        cls_tp += len(pred_labels & expected_labels)
        cls_fp += len(pred_labels - expected_labels)
        cls_fn += len(expected_labels - pred_labels)

    cls_prec = cls_tp / (cls_tp + cls_fp) if (cls_tp + cls_fp) else 1.0
    cls_rec = cls_tp / (cls_tp + cls_fn) if (cls_tp + cls_fn) else 1.0
    cls_f1 = (2 * cls_prec * cls_rec / (cls_prec + cls_rec)) if (cls_prec + cls_rec) else 0.0

    # ── 3. Entity Extraction Precision, Recall, Attribute Accuracy, Dupes ───
    indexed_entities = rec_pipe.repository.list_entities(website_id=website.website_id)
    indexed_by_name = {e.name.strip().lower(): e for e in indexed_entities}
    gt_names = {g.name.strip().lower(): g for g in fx.expected_entities}

    ent_tp = len(set(indexed_by_name.keys()) & set(gt_names.keys()))
    ent_prec = ent_tp / len(indexed_entities) if indexed_entities else (1.0 if not gt_names else 0.0)
    ent_rec = ent_tp / len(gt_names) if gt_names else 1.0
    dup_names_count = len(indexed_entities) - len(indexed_by_name)
    duplicate_entity_rate = dup_names_count / len(indexed_entities) if indexed_entities else 0.0

    attr_checked = 0
    attr_correct = 0
    unsupported_attrs = 0
    total_extracted_attrs = 0
    for name_key, gt in gt_names.items():
        pred = indexed_by_name.get(name_key)
        if pred is None:
            continue
        attrs = pred.attributes or {}
        total_extracted_attrs += len(attrs)
        if gt.price is not None:
            attr_checked += 1
            pred_price = attrs.get("price")
            if isinstance(pred_price, (int, float)) and abs(float(pred_price) - gt.price) < 0.01:
                attr_correct += 1
        elif attrs.get("price") is not None:
            unsupported_attrs += 1
        if gt.currency is not None:
            attr_checked += 1
            if str(attrs.get("currency") or "").upper() == gt.currency.upper():
                attr_correct += 1
        if gt.category is not None:
            attr_checked += 1
            if (pred.category or "").strip().lower() == gt.category.strip().lower():
                attr_correct += 1

    attr_accuracy = attr_correct / attr_checked if attr_checked else 1.0
    unsupported_attr_rate = unsupported_attrs / max(1, total_extracted_attrs)

    # ── 4. Policy Document Coverage ─────────────────────────────────────────
    indexed_docs = store.list_documents(website.website_id, tenant_id="eval")
    indexed_doc_urls = {d.source_url for d in indexed_docs}
    policy_coverage = (
        len(indexed_doc_urls & fx.expected_policy_urls) / len(fx.expected_policy_urls)
        if fx.expected_policy_urls
        else 1.0
    )

    # ── 5. Recommendation Retrieval Recall@3 & NDCG@3 ───────────────────────
    rec_recalls: list[float] = []
    rec_ndcgs: list[float] = []
    for query, rel_names in fx.recommendation_queries:
        res = await rec_pipe.recommend(query, website_id=website.website_id, top_k=3)
        returned = [item.name for item in res.recommendations]
        hits = len(set(returned) & rel_names)
        rec_recalls.append(hits / len(rel_names) if rel_names else 1.0)
        rec_ndcgs.append(_ndcg_at_k(returned, rel_names, k=3))

    # ── 6. Policy RAG Retrieval Recall@3, NDCG@3 & Source Attribution ───────
    pol_recalls: list[float] = []
    pol_ndcgs: list[float] = []
    attr_hits = 0
    attr_total = 0
    for query, rel_urls, expected_keywords in fx.policy_queries:
        q_vec = await emb.embed_query(query, tenant_id="eval")
        hits = store.search_chunks(
            website_id=website.website_id,
            tenant_id="eval",
            query_text=query,
            query_vector=q_vec,
            top_k=3,
        )
        returned_urls = [h["source_url"] for h in hits]
        dedup_urls = list(dict.fromkeys(returned_urls))
        url_hit = bool(set(dedup_urls) & rel_urls)
        pol_recalls.append(1.0 if url_hit else 0.0)
        pol_ndcgs.append(_ndcg_at_k(dedup_urls, rel_urls, k=3))

        combined_top_text = " ".join(h["content"] for h in hits).lower()
        attr_total += 1
        if url_hit and any(kw.lower() in combined_top_text for kw in expected_keywords):
            attr_hits += 1

    return {
        "fixture": fx.name,
        "domain_kind": fx.domain_kind,
        "status": job1.status.value,
        "pages_crawled": job1.statistics.pages_crawled,
        "discovery_recall": round(discovery_recall, 4),
        "traps_leaked": traps_leaked,
        "page_cls_precision": round(cls_prec, 4),
        "page_cls_recall": round(cls_rec, 4),
        "page_cls_f1": round(cls_f1, 4),
        "entities_expected": len(gt_names),
        "entities_indexed": len(indexed_entities),
        "entity_precision": round(ent_prec, 4),
        "entity_recall": round(ent_rec, 4),
        "duplicate_entity_rate": round(duplicate_entity_rate, 4),
        "attribute_accuracy": round(attr_accuracy, 4),
        "unsupported_attribute_rate": round(unsupported_attr_rate, 4),
        "policy_coverage": round(policy_coverage, 4),
        "chunks_indexed": job1.statistics.chunks_indexed,
        "rec_recall_at_3": round(sum(rec_recalls) / len(rec_recalls), 4) if rec_recalls else None,
        "rec_ndcg_at_3": round(sum(rec_ndcgs) / len(rec_ndcgs), 4) if rec_ndcgs else None,
        "policy_recall_at_3": round(sum(pol_recalls) / len(pol_recalls), 4) if pol_recalls else None,
        "policy_ndcg_at_3": round(sum(pol_ndcgs) / len(pol_ndcgs), 4) if pol_ndcgs else None,
        "source_attribution_accuracy": round(attr_hits / attr_total, 4) if attr_total else None,
        "cold_latency_ms": round(cold_latency_ms, 2),
        "refresh_latency_ms": round(refresh_latency_ms, 2),
        "cold_embeddings_generated": job1.statistics.embeddings_generated,
        "refresh_embeddings_generated": job2.statistics.embeddings_generated,
        "refresh_pages_unchanged": job2.statistics.pages_unchanged,
        "capabilities": website.capabilities.model_dump(),
        # Internal counts for exact micro-averaging
        "_cls_counts": (cls_tp, cls_fp, cls_fn),
        "_ent_counts": (ent_tp, len(indexed_entities), len(gt_names)),
        "_attr_counts": (attr_correct, attr_checked),
    }


def _avg_non_null(rows: list[dict[str, Any]], key: str) -> float:
    vals = [r[key] for r in rows if r[key] is not None]
    return round(sum(vals) / len(vals), 4) if vals else 0.0


async def run_evaluation() -> dict[str, Any]:
    fixtures = all_evaluation_fixtures()
    per_site: list[dict[str, Any]] = []
    for fx in fixtures:
        per_site.append(await evaluate_single_fixture(fx))

    tot_cls_tp = sum(r["_cls_counts"][0] for r in per_site)
    tot_cls_fp = sum(r["_cls_counts"][1] for r in per_site)
    tot_cls_fn = sum(r["_cls_counts"][2] for r in per_site)
    micro_cls_p = tot_cls_tp / (tot_cls_tp + tot_cls_fp) if (tot_cls_tp + tot_cls_fp) else 1.0
    micro_cls_r = tot_cls_tp / (tot_cls_tp + tot_cls_fn) if (tot_cls_tp + tot_cls_fn) else 1.0
    micro_cls_f1 = (2 * micro_cls_p * micro_cls_r / (micro_cls_p + micro_cls_r)) if (micro_cls_p + micro_cls_r) else 0.0

    tot_ent_tp = sum(r["_ent_counts"][0] for r in per_site)
    tot_ent_pred = sum(r["_ent_counts"][1] for r in per_site)
    tot_ent_gt = sum(r["_ent_counts"][2] for r in per_site)
    micro_ent_p = tot_ent_tp / tot_ent_pred if tot_ent_pred else 1.0
    micro_ent_r = tot_ent_tp / tot_ent_gt if tot_ent_gt else 1.0

    tot_attr_ok = sum(r["_attr_counts"][0] for r in per_site)
    tot_attr_all = sum(r["_attr_counts"][1] for r in per_site)

    for r in per_site:
        r.pop("_cls_counts", None)
        r.pop("_ent_counts", None)
        r.pop("_attr_counts", None)

    summary = {
        "evaluation_environment": {
            "crawler": "HttpFallbackCrawler + httpx.MockTransport (controlled fixtures)",
            "embeddings": "deterministic-multilingual-hash (512-dim, local offline)",
            "reranker": "lexical",
            "llm_calls": 0,
            "fixtures_evaluated": len(per_site),
        },
        "aggregate_metrics": {
            "relevant_page_discovery_recall": _avg_non_null(per_site, "discovery_recall"),
            "total_crawl_traps_leaked": sum(r["traps_leaked"] for r in per_site),
            "page_classification_precision": round(micro_cls_p, 4),
            "page_classification_recall": round(micro_cls_r, 4),
            "page_classification_f1": round(micro_cls_f1, 4),
            "entity_extraction_precision": round(micro_ent_p, 4),
            "entity_extraction_recall": round(micro_ent_r, 4),
            "attribute_extraction_accuracy": round(tot_attr_ok / tot_attr_all, 4) if tot_attr_all else 1.0,
            "duplicate_entity_rate": _avg_non_null(per_site, "duplicate_entity_rate"),
            "unsupported_attribute_rate": _avg_non_null(per_site, "unsupported_attribute_rate"),
            "policy_document_coverage": _avg_non_null(per_site, "policy_coverage"),
            "recommendation_recall_at_3": _avg_non_null(per_site, "rec_recall_at_3"),
            "recommendation_ndcg_at_3": _avg_non_null(per_site, "rec_ndcg_at_3"),
            "policy_rag_recall_at_3": _avg_non_null(per_site, "policy_recall_at_3"),
            "policy_rag_ndcg_at_3": _avg_non_null(per_site, "policy_ndcg_at_3"),
            "source_attribution_accuracy": _avg_non_null(per_site, "source_attribution_accuracy"),
            "avg_cold_ingestion_latency_ms": round(sum(r["cold_latency_ms"] for r in per_site) / len(per_site), 2),
            "avg_incremental_refresh_latency_ms": round(sum(r["refresh_latency_ms"] for r in per_site) / len(per_site), 2),
            "total_cold_embeddings_generated": sum(r["cold_embeddings_generated"] for r in per_site),
            "total_refresh_embeddings_generated": sum(r["refresh_embeddings_generated"] for r in per_site),
        },
        "per_fixture": per_site,
    }
    return summary


if __name__ == "__main__":
    result = asyncio.run(run_evaluation())
    print(json.dumps(result, indent=2))
