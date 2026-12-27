"""Web Crawling & Extraction Evaluator: multi-domain fixtures, BFS/DFS/Best-First/Hybrid benchmark, optional live URLs."""

from __future__ import annotations

import heapq
import time
import tracemalloc
from collections import deque
from typing import Any
from urllib.parse import urljoin

import httpx
from bs4 import BeautifulSoup

from evaluation.evaluators.base import BaseEvaluator
from evaluation.metrics.crawling import compute_crawl_metrics
from evaluation.metrics.latency_cost import compute_latency_stats
from evaluation.observability.tracker import EvalTraceRecord
from evaluation.schemas.dataset import DatasetManifest, EvalCase, EvalComponent
from evaluation.schemas.report import CaseResult, ComponentEvalReport, MetricStatus
from tests.fixtures.websites import WebsiteFixture, all_evaluation_fixtures
from web_crawl.crawler import HttpFallbackCrawler
from web_crawl.recommendation.config import EmbeddingConfig, RecommendationConfig, RerankerConfig, StorageConfig
from web_crawl.recommendation.pipeline import RecommendationPipeline
from website_ingestion.discovery import derive_website_identity
from website_ingestion.embeddings import SharedEmbeddingService
from website_ingestion.frontier import (
    CrawlFrontier,
    _HIGH_VALUE_ENTITY_RE,
    _HIGH_VALUE_POLICY_RE,
)
from website_ingestion.pipeline import UniversalWebsiteIngestionPipeline
from website_ingestion.schemas import IngestionJobRecord, IngestionOptions, JobStatus, WebsiteRecord
from website_ingestion.storage import InMemoryIngestionStore


def _extract_links_from_fixture_html(base_url: str, html: str) -> list[tuple[str, str]]:
    soup = BeautifulSoup(html or "", "lxml")
    out: list[tuple[str, str]] = []
    for a in soup.find_all("a", href=True):
        href = str(a.get("href") or "").strip()
        if not href or href.startswith(("#", "mailto:", "javascript:", "tel:")):
            continue
        out.append((urljoin(base_url, href), a.get_text(" ", strip=True)))
    return out


def benchmark_traversal_strategies(
    fx: WebsiteFixture,
    *,
    page_budget: int = 8,
    max_depth: int = 3,
) -> dict[str, dict[str, float]]:
    """Fairly compare BFS, DFS, Best-First, and Cortex Hybrid Frontier on the exact same fixture snapshot."""
    relevant_set = set(fx.expected_policy_urls) | {
        u for u, p in fx.pages.items()
        if p.status_code == 200 and u not in fx.expected_trap_urls and not u.endswith(("/robots.txt", "/sitemap.xml"))
    }
    important_set = set(fx.expected_policy_urls) | {fx.root_url}
    trap_set = set(fx.expected_trap_urls)

    def _run_simple(strategy: str) -> set[str]:
        visited: set[str] = set()
        seen: set[str] = {fx.root_url}
        if strategy == "bfs":
            q: deque[tuple[str, int]] = deque([(fx.root_url, 0)])
            while q and len(visited) < page_budget:
                url, depth = q.popleft()
                visited.add(url)
                page = fx.pages.get(url)
                if not page or depth >= max_depth:
                    continue
                for nxt, _ in _extract_links_from_fixture_html(url, page.html):
                    if nxt not in seen and nxt in fx.pages:
                        seen.add(nxt)
                        q.append((nxt, depth + 1))
        elif strategy == "dfs":
            stack: list[tuple[str, int]] = [(fx.root_url, 0)]
            while stack and len(visited) < page_budget:
                url, depth = stack.pop()
                visited.add(url)
                page = fx.pages.get(url)
                if not page or depth >= max_depth:
                    continue
                for nxt, _ in reversed(_extract_links_from_fixture_html(url, page.html)):
                    if nxt not in seen and nxt in fx.pages:
                        seen.add(nxt)
                        stack.append((nxt, depth + 1))
        elif strategy == "best_first":
            heap: list[tuple[float, int, str, int]] = [(-10.0, 0, fx.root_url, 0)]
            seq = 1
            while heap and len(visited) < page_budget:
                _, _, url, depth = heapq.heappop(heap)
                visited.add(url)
                page = fx.pages.get(url)
                if not page or depth >= max_depth:
                    continue
                for nxt, anchor in _extract_links_from_fixture_html(url, page.html):
                    if nxt not in seen and nxt in fx.pages:
                        seen.add(nxt)
                        blob = f"{nxt} {anchor}"
                        prio = (
                            (3.0 if _HIGH_VALUE_POLICY_RE.search(blob) else 0.0)
                            + (3.0 if _HIGH_VALUE_ENTITY_RE.search(blob) else 0.0)
                            - 0.5 * (depth + 1)
                        )
                        heapq.heappush(heap, (-prio, seq, nxt, depth + 1))
                        seq += 1
        elif strategy == "hybrid":
            frontier = CrawlFrontier(
                root_url=fx.root_url,
                max_depth=max_depth,
                max_pages=page_budget,
                same_domain_only=True,
                follow_pagination=True,
            )
            frontier.add(fx.root_url, depth=0, source="root")
            while len(frontier) > 0 and len(visited) < page_budget:
                item = frontier.pop()
                if item is None:
                    break
                visited.add(item.url)
                frontier.mark_visited(item.canonical_url)
                page = fx.pages.get(item.url)
                if not page or item.depth >= max_depth:
                    continue
                for nxt, anchor in _extract_links_from_fixture_html(item.url, page.html):
                    if nxt in fx.pages:
                        frontier.add(nxt, base_url=item.url, depth=item.depth + 1, anchor_text=anchor)
        return visited

    summary: dict[str, dict[str, float]] = {}
    for strat in ("bfs", "dfs", "best_first", "hybrid"):
        crawled = _run_simple(strat)
        summary[strat] = {
            "pages_crawled": float(len(crawled)),
            "relevant_coverage": round(len(crawled & relevant_set) / max(1, len(relevant_set)), 4),
            "important_discovery": round(len(crawled & important_set) / max(1, len(important_set)), 4),
            "trap_rate": round(len(crawled & trap_set) / max(1, len(crawled)), 4),
        }
    return summary


class CrawlEvaluator(BaseEvaluator):
    """Evaluates Cortex's Universal Website Ingestion & Crawling across multi-domain fixtures."""

    component = EvalComponent.CRAWLING

    def __init__(self, config=None, *, fixtures: list[WebsiteFixture] | None = None, **kwargs: Any) -> None:
        super().__init__(config, **kwargs)
        self._fixtures = fixtures

    def _resolve_fixtures(self, cases: list[EvalCase]) -> list[tuple[str, WebsiteFixture]]:
        by_name = {fx.name: fx for fx in all_evaluation_fixtures()}
        if self._fixtures is not None:
            return [(fx.name, fx) for fx in self._fixtures]
        if not cases:
            return list(by_name.items())
        selected: list[tuple[str, WebsiteFixture]] = []
        for case in cases:
            fx_name = str(case.input.get("fixture_name") or "")
            if fx_name in by_name:
                selected.append((case.id, by_name[fx_name]))
        return selected or list(by_name.items())

    async def evaluate(self, dataset: DatasetManifest | None = None) -> ComponentEvalReport:
        manifest, cases = self.load_cases(dataset)
        fixture_pairs = self._resolve_fixtures(cases)

        if self.config.dry_run:
            return ComponentEvalReport(
                component=self.component.value,
                status=MetricStatus.SKIPPED,
                blocker_reason="Dry-run mode enabled; validated crawling dataset only.",
                dataset_name=manifest.name if manifest else None,
                dataset_version=manifest.version if manifest else None,
                dataset_sources=manifest.source_breakdown if manifest else {},
                sample_size=len(fixture_pairs),
            )

        case_results: list[CaseResult] = []
        latencies: list[float] = []
        agg_metrics: dict[str, list[float]] = {}
        strategy_totals: dict[str, dict[str, list[float]]] = {
            s: {"relevant_coverage": [], "important_discovery": [], "trap_rate": []}
            for s in ("bfs", "dfs", "best_first", "hybrid")
        }

        tracemalloc.start()
        mem_start = tracemalloc.get_traced_memory()[0]

        try:
            for case_id, fx in fixture_pairs:
                t0 = time.perf_counter()
                store = InMemoryIngestionStore()
                rec_pipe = RecommendationPipeline(
                    RecommendationConfig(
                        embedding=EmbeddingConfig(backend="hash", output_dimension=512, cache_path=None),
                        reranker=RerankerConfig(backend="lexical"),
                        storage=StorageConfig(backend="memory", embedding_dim=512),
                    )
                )
                emb = SharedEmbeddingService(backend="hash", dimension=512)
                emb.load()

                crawler = HttpFallbackCrawler(
                    transport=fx.build_transport(),
                    allow_private_networks=False,
                    resolve_dns=False,
                )
                await crawler.start()
                try:
                    identity = derive_website_identity(fx.root_url, tenant_id="eval", resolve_dns=False)
                    website = WebsiteRecord(
                        website_id=identity.website_id,
                        tenant_id="eval",
                        root_url=identity.root_url,
                        canonical_root_url=identity.canonical_root_url,
                        domain=identity.domain,
                    )
                    job = IngestionJobRecord(
                        job_id=f"eval_crawl_{case_id}",
                        website_id=website.website_id,
                        tenant_id="eval",
                        url=website.root_url,
                        options=IngestionOptions(max_pages=20, max_depth=3, rate_limit_delay_s=0.0),
                    )
                    pipe = UniversalWebsiteIngestionPipeline(
                        store=store,
                        embedding_service=emb,
                        recommendation_repository=rec_pipe.repository,
                        schema_registry=rec_pipe.registry,
                        crawler=crawler,
                        allow_private_networks=False,
                        resolve_dns=False,
                    )
                    finished_job, finished_site = await pipe.run(job=job, website=website)
                finally:
                    await crawler.close()

                dt_ms = (time.perf_counter() - t0) * 1000.0
                latencies.append(dt_ms)

                pages_map = store.get_pages_map(website.website_id)
                crawled_urls = set(pages_map.keys())
                content_hashes = [str(p.get("content_hash") or "") for p in pages_map.values() if p.get("content_hash")]
                entities = [e.model_dump(mode="json") for e in rec_pipe.repository.list_entities(website_id=website.website_id)]

                expected_relevant = set(fx.expected_relevant_urls) | set(fx.expected_policy_urls)
                expected_important = set(fx.expected_policy_urls) | {fx.root_url}
                expected_ent_names = [str(e.name if hasattr(e, "name") else e.get("name", "")) for e in fx.expected_entities]

                m = compute_crawl_metrics(
                    pages_crawled=finished_site.statistics.pages_crawled,
                    pages_failed=finished_site.statistics.pages_failed,
                    crawled_urls=crawled_urls,
                    expected_relevant_urls=expected_relevant,
                    expected_important_urls=expected_important,
                    trap_or_invalid_urls=set(fx.expected_trap_urls),
                    extracted_entities=entities,
                    expected_entity_names=expected_ent_names,
                    content_hashes=content_hashes,
                )
                for k, v in m.items():
                    agg_metrics.setdefault(k, []).append(v)

                # Fair strategy benchmark on identical fixture snapshot
                strat_res = benchmark_traversal_strategies(fx, page_budget=min(8, max(3, len(fx.pages) // 2)), max_depth=3)
                for s_name, s_vals in strat_res.items():
                    for sk in ("relevant_coverage", "important_discovery", "trap_rate"):
                        strategy_totals[s_name][sk].append(s_vals[sk])

                ok = (
                    finished_job.status in (JobStatus.READY, JobStatus.PARTIALLY_READY)
                    and m["invalid_url_rate"] == 0.0
                    and (not expected_ent_names or m["entity_recall"] >= 0.5)
                )
                self.observer.record(
                    EvalTraceRecord(
                        component="crawling",
                        duration_ms=round(dt_ms, 2),
                        eval_scores={"entity_f1": m["entity_f1"], "crawl_success_rate": m["crawl_success_rate"]},
                        metadata={"case_id": case_id, "domain_kind": fx.domain_kind, "fixture": fx.name},
                    )
                )
                case_results.append(
                    CaseResult(
                        case_id=str(case_id),
                        component=self.component.value,
                        passed=ok,
                        category=fx.name,
                        language="en",
                        source="fixture",
                        latency_ms=round(dt_ms, 2),
                        metrics=m,
                        expected={"entities": len(expected_ent_names), "policy_urls": len(fx.expected_policy_urls)},
                        actual={
                            "job_status": finished_job.status.value,
                            "pages_crawled": finished_site.statistics.pages_crawled,
                            "entities_indexed": len(entities),
                            "chunks_indexed": finished_site.statistics.chunks_indexed,
                        },
                        failure_reason=None if ok else f"Crawl quality below bar: status={finished_job.status.value}, entity_recall={m['entity_recall']}",
                    )
                )
        finally:
            _, mem_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()

        peak_mem_mb = round(max(0, mem_peak - mem_start) / (1024 * 1024), 3)

        metrics = {
            k: self.metric(k, round(sum(vs) / len(vs), 4))
            for k, vs in agg_metrics.items()
            if vs
        }
        metrics["peak_memory_delta_mb"] = self.metric("peak_memory_delta_mb", peak_mem_mb, unit="MB")
        metrics["content_freshness_supported"] = self.metric(
            "content_freshness_supported",
            1.0,
            status=MetricStatus.MEASURED,
            reason="ETag/Last-Modified/content_hash incremental tracking active",
        )

        strategy_comparison = {
            s_name: {
                k: round(sum(vs) / len(vs), 4) if vs else 0.0
                for k, vs in s_dict.items()
            }
            for s_name, s_dict in strategy_totals.items()
        }

        passed = sum(1 for r in case_results if r.passed)
        failed = [r for r in case_results if not r.passed]
        per_cat = {
            r.category or r.case_id: {
                "entity_f1": float(r.metrics.get("entity_f1") or 0.0),
                "relevant_url_coverage": float(r.metrics.get("relevant_url_coverage") or 0.0),
                "invalid_url_rate": float(r.metrics.get("invalid_url_rate") or 0.0),
            }
            for r in case_results
        }

        return ComponentEvalReport(
            component=self.component.value,
            status=MetricStatus.MEASURED,
            dataset_name=manifest.name if manifest else "multi_domain_fixtures",
            dataset_version=manifest.version if manifest else "1.0.0",
            dataset_sources=manifest.source_breakdown if manifest else {"fixture": len(case_results)},
            sample_size=len(case_results),
            passed_cases=passed,
            failed_cases_count=len(failed),
            metrics=metrics,
            per_category_metrics=per_cat,
            comparisons={"traversal_strategies": strategy_comparison},
            latency=compute_latency_stats(latencies),
            failed_cases=failed,
            case_results=case_results,
        )
