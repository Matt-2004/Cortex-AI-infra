"""End-to-end Universal Website Ingestion Pipeline:
Crawl once -> Preprocess (UIR) -> Multi-label Classify -> Dual Entity & Document Pipelines ->
Shared Embedding Service -> Separate Entity & Document Vector Indexes -> Incremental Refresh.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
from collections import Counter
from datetime import datetime, timezone
from typing import Any

import numpy as np

from infrastructure.cache import CacheService
from web_crawl.config import CrawlerSettings, PipelineConfig
from web_crawl.crawler import HybridUniversalCrawler, RateLimiter, RobotsManager
from web_crawl.data_extractor import extract_page_data
from web_crawl.response_validator import CrawlStatus
from web_crawl.url_validator import URLValidationError, canonicalize_url, validate_url

from .discovery import seed_frontier_from_sitemaps
from .document_pipeline import extract_and_chunk_documents
from .embeddings import SharedEmbeddingService
from .entity_pipeline import discover_and_normalize_entities
from .frontier import CrawlFrontier
from .page_classifier import WebsitePageClassifier
from .preprocessor import build_page_ir
from .schemas import (
    CrawlPageIR,
    IngestionJobRecord,
    JobStatus,
    WebsiteCapabilities,
    WebsiteRecord,
    WebsiteStatistics,
)
from .storage import BaseIngestionStore

logger = logging.getLogger("cortex.ingestion.pipeline")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class UniversalWebsiteIngestionPipeline:
    """Single-crawl, dual-index website ingestion and incremental refresh orchestrator."""

    def __init__(
        self,
        *,
        store: BaseIngestionStore,
        embedding_service: SharedEmbeddingService,
        recommendation_repository: Any,
        schema_registry: Any | None = None,
        cache: CacheService | None = None,
        crawler: Any | None = None,
        allow_private_networks: bool = False,
        resolve_dns: bool | None = None,
        extraction_version: str = "v1",
    ) -> None:
        self.store = store
        self.embedding_service = embedding_service
        self.recommendation_repository = recommendation_repository
        self.schema_registry = schema_registry
        self.cache = cache
        self._crawler = crawler
        self.allow_private_networks = allow_private_networks
        self.resolve_dns = (not allow_private_networks) if resolve_dns is None else resolve_dns
        self.extraction_version = extraction_version

    def _update_status(
        self,
        job: IngestionJobRecord,
        website: WebsiteRecord,
        status: JobStatus,
    ) -> None:
        now = _utc_now()
        job.status = status
        job.updated_at = now
        website.status = status
        website.latest_job_id = job.job_id
        website.updated_at = now
        self.store.upsert_job(job)
        self.store.upsert_website(website)

    async def _fetch_single_page(
        self,
        crawler: Any,
        *,
        url: str,
        pipeline_cfg: PipelineConfig,
        prev_page: dict[str, Any] | None,
        force_refresh: bool,
    ) -> tuple[dict[str, Any] | None, str, dict[str, Any]]:
        """Fetch one SSRF-validated URL with conditional ETag/Last-Modified support."""
        etag = None if force_refresh else (prev_page.get("etag") if prev_page else None)
        last_mod = None if force_refresh else (prev_page.get("last_modified") if prev_page else None)

        arun_sig = inspect.signature(crawler.arun)
        kwargs: dict[str, Any] = {}
        if "etag" in arun_sig.parameters:
            kwargs["etag"] = etag
        if "last_modified" in arun_sig.parameters:
            kwargs["last_modified"] = last_mod

        raw_result = await crawler.arun(url, None, **kwargs) if kwargs else await crawler.arun(url)

        if getattr(raw_result, "not_modified", False) or getattr(raw_result, "status_code", None) == 304:
            return None, "", {
                "not_modified": True,
                "status_code": 304,
                "etag": getattr(raw_result, "etag", etag),
                "last_modified": getattr(raw_result, "last_modified", last_mod),
            }

        final_url = getattr(raw_result, "redirected_url", None) or getattr(raw_result, "url", None) or url
        # Revalidate redirect destination against SSRF
        if final_url and final_url != url:
            validate_url(
                final_url,
                allow_private_networks=self.allow_private_networks,
                resolve_dns=self.resolve_dns,
            )

        html = (getattr(raw_result, "html", None) or "")[: pipeline_cfg.crawler.max_html_chars]
        processed = await extract_page_data(
            source_url=url,
            final_url=final_url,
            status_code=getattr(raw_result, "status_code", None),
            redirected_status_code=getattr(raw_result, "redirected_status_code", None),
            crawl4ai_success=getattr(raw_result, "success", None),
            error_message=getattr(raw_result, "error_message", None),
            html=html,
            crawl4ai_metadata=getattr(raw_result, "metadata", None) or {},
            network_requests=getattr(raw_result, "network_requests", None) or [],
            config=pipeline_cfg,
        )
        return processed, html, {
            "not_modified": False,
            "status_code": processed.get("http_status"),
            "etag": getattr(raw_result, "etag", None),
            "last_modified": getattr(raw_result, "last_modified", None),
        }

    async def run(
        self,
        *,
        job: IngestionJobRecord,
        website: WebsiteRecord,
        cancel_event: asyncio.Event | None = None,
    ) -> tuple[IngestionJobRecord, WebsiteRecord]:
        """Execute the full universal website ingestion / incremental refresh job."""
        t0 = time.perf_counter()
        opts = job.options
        job.started_at = _utc_now()
        stats = WebsiteStatistics()
        warnings: list[str] = []
        errors: list[str] = []

        def _is_cancelled() -> bool:
            return cancel_event is not None and cancel_event.is_set()

        # Prepare crawler instance (reuse injected crawler, else Hybrid Fast-HTTP -> Crawl4AI/Playwright -> API probe)
        owns_crawler = self._crawler is None
        crawler = self._crawler
        if crawler is None:
            crawler = HybridUniversalCrawler(
                allow_private_networks=self.allow_private_networks,
                resolve_dns=self.resolve_dns,
                max_bytes=opts.max_response_bytes,
                enable_browser=True,
                enable_api_probe_fallback=True,
            )
            await crawler.start()

        try:
            # ── 1. DISCOVERY ────────────────────────────────────────────────
            self._update_status(job, website, JobStatus.DISCOVERING)
            if _is_cancelled():
                return self._finalize_cancelled(job, website, stats, warnings, errors, t0)

            prev_pages_map = self.store.get_pages_map(website.website_id)
            frontier = CrawlFrontier(
                root_url=website.root_url,
                max_depth=opts.max_depth,
                max_pages=opts.max_pages,
                same_domain_only=opts.same_domain_only,
                follow_pagination=opts.follow_pagination,
                max_pagination_pages=opts.max_pagination_pages,
            )
            frontier.add(website.root_url, depth=0, source="root")

            # On incremental refresh, re-seed previously known URLs so changes/removals are detected
            if job.is_refresh:
                for prev_url in prev_pages_map.keys():
                    frontier.add(prev_url, base_url=website.root_url, depth=1, source="sitemap")

            robots = RobotsManager(
                user_agent=CrawlerSettings().user_agent,
                allow_private_networks=self.allow_private_networks,
            )
            if opts.discover_sitemap and owns_crawler:
                try:
                    await seed_frontier_from_sitemaps(
                        frontier,
                        root_url=website.root_url,
                        robots=robots,
                        max_sitemap_urls=max(opts.max_pages * 2, 40),
                        allow_private_networks=self.allow_private_networks,
                    )
                except Exception as exc:
                    warnings.append(f"Sitemap discovery skipped: {type(exc).__name__}")
            elif opts.discover_sitemap and hasattr(crawler, "_client") and getattr(crawler, "_client", None) is not None:
                # Allow sitemap discovery through injected mock/custom HTTP client if available
                try:
                    sm_resp = await crawler._client.get(f"{website.canonical_root_url.rstrip('/')}/sitemap.xml")
                    if sm_resp.status_code == 200 and sm_resp.text:
                        import xml.etree.ElementTree as ET

                        root_xml = ET.fromstring(sm_resp.text)
                        for loc in root_xml.iter():
                            if loc.tag.lower().endswith("loc") and loc.text:
                                frontier.add(loc.text.strip(), base_url=website.root_url, depth=1, source="sitemap")
                except Exception:
                    pass

            # ── 2. CRAWLING & PREPROCESSING (UIR) ───────────────────────────
            self._update_status(job, website, JobStatus.CRAWLING)
            pipeline_cfg = PipelineConfig(
                crawler=CrawlerSettings(
                    allow_private_networks=self.allow_private_networks,
                    max_html_chars=opts.max_response_bytes,
                    respect_robots_txt=opts.respect_robots_txt,
                )
            )
            rate_limiter = RateLimiter(default_delay_s=opts.rate_limit_delay_s)

            crawled_pages: list[CrawlPageIR] = []
            changed_pages: list[CrawlPageIR] = []
            raw_html_by_url: dict[str, str] = {}
            confirmed_removed_urls: list[str] = []
            deadline = time.monotonic() + opts.max_execution_time_s
            pages_attempted = 0

            while len(frontier) > 0 and pages_attempted < opts.max_pages:
                if _is_cancelled():
                    return self._finalize_cancelled(job, website, stats, warnings, errors, t0)
                if time.monotonic() >= deadline:
                    warnings.append(
                        f"Reached max_execution_time_s ({opts.max_execution_time_s:.0f}s) after {pages_attempted} pages."
                    )
                    break

                item = frontier.pop()
                if item is None:
                    break

                # SSRF validate every frontier URL before fetching
                try:
                    safe_url = validate_url(
                        item.url,
                        allow_private_networks=self.allow_private_networks,
                        resolve_dns=self.resolve_dns,
                    )
                except URLValidationError as exc:
                    warnings.append(f"Blocked unsafe URL {item.url}: {exc}")
                    continue

                if opts.respect_robots_txt and owns_crawler:
                    allowed, robots_delay = await robots.is_allowed(safe_url)
                    if not allowed:
                        warnings.append(f"Disallowed by robots.txt: {safe_url}")
                        continue
                else:
                    robots_delay = 0.0

                await rate_limiter.wait_for_host(safe_url, min_delay_s=robots_delay)
                pages_attempted += 1
                prev_page = prev_pages_map.get(item.canonical_url)

                try:
                    processed, raw_html, fetch_meta = await self._fetch_single_page(
                        crawler,
                        url=safe_url,
                        pipeline_cfg=pipeline_cfg,
                        prev_page=prev_page,
                        force_refresh=opts.force_refresh,
                    )
                except URLValidationError as exc:
                    stats.pages_failed += 1
                    warnings.append(f"Blocked unsafe redirect for {safe_url}: {exc}")
                    continue
                except Exception as exc:
                    stats.pages_failed += 1
                    errors.append(f"Failed crawling {safe_url}: {type(exc).__name__}: {exc}")
                    continue

                # Incremental HTTP 304 Not Modified -> unchanged!
                if fetch_meta.get("not_modified"):
                    stats.pages_crawled += 1
                    stats.pages_unchanged += 1
                    continue

                assert processed is not None
                crawl_status = str(processed.get("crawl_status") or CrawlStatus.NETWORK_ERROR.value)
                http_status = processed.get("http_status")

                if crawl_status not in (CrawlStatus.SUCCESS.value, CrawlStatus.PARTIAL_SUCCESS.value):
                    stats.pages_failed += 1
                    # Distinguish confirmed deletion (404/410) from temporary failure (5xx/timeout/429)
                    if http_status in (404, 410) and prev_page is not None:
                        confirmed_removed_urls.append(item.canonical_url)
                    msg = (processed.get("errors") or [f"{crawl_status} (HTTP {http_status})"])[0]
                    warnings.append(f"Skipped {safe_url}: {msg}")
                    continue

                page_ir = build_page_ir(
                    website_id=website.website_id,
                    tenant_id=website.tenant_id,
                    source_url=safe_url,
                    processed=processed,
                    raw_html=raw_html,
                    anchor_text=item.anchor_text,
                    depth=item.depth,
                    etag=fetch_meta.get("etag"),
                    last_modified=fetch_meta.get("last_modified"),
                    extraction_version=self.extraction_version,
                )
                frontier.mark_visited(page_ir.canonical_url)
                stats.pages_crawled += 1
                crawled_pages.append(page_ir)
                raw_html_by_url[page_ir.canonical_url] = raw_html

                # Enqueue discovered internal links into prioritized frontier
                if item.depth < opts.max_depth:
                    for lk in page_ir.content.internal_links:
                        frontier.add(
                            lk["url"],
                            base_url=page_ir.canonical_url,
                            depth=item.depth + 1,
                            anchor_text=lk.get("text", ""),
                            source=lk.get("source", "content"),
                        )
                    # Also follow entity detail URLs discovered in structured data
                    for ent in page_ir.content.structured_data:
                        ent_url = ent.get("url") or ent.get("source_url")
                        if isinstance(ent_url, str) and ent_url != page_ir.canonical_url:
                            frontier.add(
                                ent_url,
                                base_url=page_ir.canonical_url,
                                depth=item.depth + 1,
                                anchor_text=str(ent.get("name") or ""),
                                source="detail",
                            )

                # Incremental fingerprint comparison
                if (
                    not opts.force_refresh
                    and prev_page is not None
                    and prev_page.get("content_hash") == page_ir.metadata.content_hash
                ):
                    stats.pages_unchanged += 1
                else:
                    changed_pages.append(page_ir)

            stats.pages_discovered = frontier.discovered_count
            if stats.pages_discovered > 0:
                stats.crawl_coverage = round(stats.pages_crawled / stats.pages_discovered, 4)

            if stats.pages_crawled == 0:
                job.statistics = stats
                job.errors = errors or ["No accessible pages could be crawled from the supplied URL."]
                job.warnings = warnings
                job.completed_at = _utc_now()
                website.statistics = stats
                website.errors = list(job.errors)
                website.warnings = list(warnings)
                self._update_status(job, website, JobStatus.FAILED)
                self.store.record_crawl_history(job, website.index_version)
                return job, website

            # ── 3. MULTI-LABEL PAGE CLASSIFICATION ──────────────────────────
            self._update_status(job, website, JobStatus.CLASSIFYING)
            if _is_cancelled():
                return self._finalize_cancelled(job, website, stats, warnings, errors, t0)

            classifier = WebsitePageClassifier(enable_llm_fallback=opts.enable_llm_classifier_fallback)
            class_dist: Counter[str] = Counter()
            for page in crawled_pages:
                cls_res = await self._classify_with_cache(classifier, page)
                page.page_types = cls_res["page_types"]
                page.processing_targets = cls_res["processing_targets"]
                page.classification_confidence = cls_res["confidence"]
                page.classification_evidence = cls_res["evidence"]
                for pt in page.page_types:
                    class_dist[pt] += 1

            stats.page_classification_distribution = dict(class_dist)

            # Detect primary website language from crawled pages
            lang_counts = Counter(p.metadata.language for p in crawled_pages if p.metadata.language)
            if lang_counts:
                website.language = lang_counts.most_common(1)[0][0]

            # ── 4. DUAL EXTRACTION & PROCESSING (ENTITIES + DOCUMENTS) ──────
            self._update_status(job, website, JobStatus.EXTRACTING)
            if _is_cancelled():
                return self._finalize_cancelled(job, website, stats, warnings, errors, t0)

            # For incremental refreshes, process changed pages (or all crawled pages on first run / force)
            target_pages_for_docs = changed_pages if (job.is_refresh and not opts.force_refresh) else crawled_pages
            # For entity merging (listing + detail), process crawled pages when any entity-bearing page changed
            entity_batch = discover_and_normalize_entities(
                crawled_pages if changed_pages or not job.is_refresh else [],
                website_id=website.website_id,
                registry=self.schema_registry,
            )
            warnings.extend(entity_batch.warnings)

            self._update_status(job, website, JobStatus.PROCESSING)
            doc_batch = extract_and_chunk_documents(
                target_pages_for_docs,
                raw_html_by_url=raw_html_by_url,
                chunk_size_tokens=opts.chunk_size_tokens,
                chunk_overlap_tokens=opts.chunk_overlap_tokens,
            )
            warnings.extend(doc_batch.warnings)

            stats.entities_discovered = entity_batch.entities_discovered
            stats.duplicate_entities_removed = entity_batch.duplicates_removed

            # ── 5. SHARED EMBEDDING GENERATION (INCREMENTAL + REDIS CACHED) ─
            self._update_status(job, website, JobStatus.EMBEDDING)
            if _is_cancelled():
                return self._finalize_cancelled(job, website, stats, warnings, errors, t0)

            entity_embeddings: dict[str, np.ndarray] = {}
            if entity_batch.entities:
                existing_hashes = self.recommendation_repository.get_entity_hashes(website.website_id)
                to_embed_entities = [
                    ent
                    for ent in entity_batch.entities
                    if opts.force_refresh
                    or existing_hashes.get(ent.id)
                    != (ent.content_hash or "", self.embedding_service.model_version)
                ]
                if to_embed_entities:
                    ent_emb_out = await self.embedding_service.embed_texts(
                        [e.semantic_text for e in to_embed_entities],
                        content_hashes=[e.content_hash or "" for e in to_embed_entities],
                        input_type="document",
                        tenant_id=website.tenant_id,
                    )
                    stats.embeddings_generated += ent_emb_out.generated_count
                    stats.embeddings_cached += ent_emb_out.cached_count
                    for idx, ent in enumerate(to_embed_entities):
                        entity_embeddings[ent.id] = ent_emb_out.vectors[idx]

            chunk_embeddings: dict[str, np.ndarray] = {}
            if doc_batch.chunks:
                ch_emb_out = await self.embedding_service.embed_texts(
                    [c.content for c in doc_batch.chunks],
                    content_hashes=[c.content_hash for c in doc_batch.chunks],
                    input_type="document",
                    tenant_id=website.tenant_id,
                )
                stats.embeddings_generated += ch_emb_out.generated_count
                stats.embeddings_cached += ch_emb_out.cached_count
                for idx, ch in enumerate(doc_batch.chunks):
                    ch.embedding_model_version = ch_emb_out.model_version
                    chunk_embeddings[ch.chunk_id] = ch_emb_out.vectors[idx]

            # ── 6. SEPARATE VECTOR INDEXING & VERSION INCREMENT ─────────────
            self._update_status(job, website, JobStatus.INDEXING)
            if _is_cancelled():
                return self._finalize_cancelled(job, website, stats, warnings, errors, t0)

            # Upsert crawled page metadata & prune confirmed 404/410 removals only
            self.store.upsert_pages(website.website_id, crawled_pages)
            if confirmed_removed_urls:
                self.store.delete_pages(website.website_id, confirmed_removed_urls)

            # Index 1: Entity Vector Index (`rec_entities` / RecommendationRepository)
            entity_changed = False
            if entity_batch.entities:
                upsert_counts = self.recommendation_repository.upsert_entities(
                    entity_batch.entities,
                    embeddings=entity_embeddings,
                    model_name=self.embedding_service.model_name,
                    model_version=self.embedding_service.model_version,
                    prune_missing_for_website=(
                        website.website_id if (not job.is_refresh and stats.pages_failed == 0) else None
                    ),
                )
                if upsert_counts.get("inserted", 0) + upsert_counts.get("updated", 0) + upsert_counts.get("removed", 0) > 0:
                    entity_changed = True
                    website.entity_index_version += 1

            total_entities = len(self.recommendation_repository.list_entities(website_id=website.website_id))
            stats.entities_indexed = total_entities

            # Index 2: Document Vector Index (`ing_document_chunks`)
            doc_changed = bool(doc_batch.documents or confirmed_removed_urls)
            doc_counts = self.store.replace_documents_and_chunks(
                website_id=website.website_id,
                tenant_id=website.tenant_id,
                documents=doc_batch.documents,
                chunks=doc_batch.chunks,
                embeddings=chunk_embeddings,
                prune_urls=confirmed_removed_urls,
            )
            if doc_changed:
                website.document_index_version += 1

            stats.documents_indexed = doc_counts["documents_total"]
            stats.chunks_indexed = doc_counts["chunks_total"]

            if entity_changed or doc_changed or website.index_version == 0:
                website.index_version += 1
                await self._invalidate_dependent_caches(website)

            # Validate capability readiness (NEVER mark agentic ready from crawling!)
            website.capabilities = WebsiteCapabilities(
                recommendation={
                    "ready": stats.entities_indexed > 0,
                    "entities": stats.entities_indexed,
                    "index_version": website.entity_index_version,
                },
                policy_question={
                    "ready": stats.chunks_indexed > 0,
                    "documents": stats.documents_indexed,
                    "chunks": stats.chunks_indexed,
                    "index_version": website.document_index_version,
                },
                agentic={"ready": False, "reason": "not_implemented"},
            )

            stats.duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            final_status = (
                JobStatus.PARTIALLY_READY
                if stats.pages_failed > 0 and (stats.entities_indexed > 0 or stats.chunks_indexed > 0)
                else (
                    JobStatus.READY
                    if (stats.entities_indexed > 0 or stats.chunks_indexed > 0 or stats.pages_crawled > 0)
                    else JobStatus.FAILED
                )
            )

            job.statistics = stats
            job.warnings = list(dict.fromkeys(warnings))
            job.errors = list(dict.fromkeys(errors))
            job.completed_at = _utc_now()
            website.statistics = stats
            website.warnings = list(job.warnings)
            website.errors = list(job.errors)
            self._update_status(job, website, final_status)
            self.store.record_crawl_history(job, website.index_version)
            return job, website

        except Exception as exc:
            logger.exception("Universal ingestion job %s failed", job.job_id)
            stats.duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            errors.append(f"{type(exc).__name__}: {exc}")
            job.statistics = stats
            job.warnings = list(dict.fromkeys(warnings))
            job.errors = list(dict.fromkeys(errors))
            job.completed_at = _utc_now()
            website.statistics = stats
            website.errors = list(job.errors)
            website.warnings = list(job.warnings)
            self._update_status(job, website, JobStatus.FAILED)
            self.store.record_crawl_history(job, website.index_version)
            return job, website
        finally:
            if owns_crawler and crawler is not None:
                try:
                    await crawler.close()
                except Exception:
                    pass

    def _finalize_cancelled(
        self,
        job: IngestionJobRecord,
        website: WebsiteRecord,
        stats: WebsiteStatistics,
        warnings: list[str],
        errors: list[str],
        t0: float,
    ) -> tuple[IngestionJobRecord, WebsiteRecord]:
        stats.duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        job.statistics = stats
        job.warnings = list(dict.fromkeys(warnings + ["Job cancelled by request."]))
        job.errors = list(dict.fromkeys(errors))
        job.completed_at = _utc_now()
        website.statistics = stats
        self._update_status(job, website, JobStatus.CANCELLED)
        self.store.record_crawl_history(job, website.index_version)
        return job, website

    async def _classify_with_cache(
        self,
        classifier: WebsitePageClassifier,
        page: CrawlPageIR,
    ) -> dict[str, Any]:
        if self.cache is not None and self.cache.policies.is_enabled("query"):
            cache_key = self.cache.keys.build(
                namespace="page_classify",
                version=self.extraction_version,
                payload={
                    "canonical_url": page.canonical_url,
                    "content_hash": page.metadata.content_hash,
                    "llm": classifier.enable_llm_fallback,
                },
                tenant=f"{page.tenant_id}_{page.website_id}",
            )
            cached = await self.cache.get(cache_key, namespace="query")
            if isinstance(cached, dict) and "page_types" in cached:
                return cached

            res = await classifier.classify(page)
            payload = {
                "page_types": res.page_types,
                "processing_targets": res.processing_targets,
                "confidence": res.confidence,
                "evidence": res.evidence,
            }
            await self.cache.set(cache_key, payload, ttl=21600, namespace="query")
            return payload

        res = await classifier.classify(page)
        return {
            "page_types": res.page_types,
            "processing_targets": res.processing_targets,
            "confidence": res.confidence,
            "evidence": res.evidence,
        }

    async def _invalidate_dependent_caches(self, website: WebsiteRecord) -> None:
        if self.cache is None:
            return
        for ns in ("recommendation", "retrieval", "crawl"):
            for tenant in {website.website_id, website.tenant_id, "default"}:
                pattern = self.cache.keys.namespace_pattern(namespace=ns, tenant=tenant)
                await self.cache.invalidate_pattern(pattern)
