"""Unit tests for the Universal Website Ingestion architecture:
URL validation & SSRF, frontier trap guards, UIR preprocessing, multi-label page classification,
dynamic entity discovery & table extraction, policy extraction & semantic chunking,
shared embedding caching, and incremental refresh with 304/404/503 semantics.
"""

from __future__ import annotations

import copy

import pytest

from app.repositories.cache import build_cache_service
from tests.conftest import FakeRedisClient
from tests.fixtures.websites import (
    MockPageSpec,
    build_courses_fixture,
    build_ecommerce_fixture,
    build_fitness_fixture,
    build_nextjs_fixture,
    build_policy_heavy_fixture,
    build_unseen_multi_entity_fixture,
)
from web_crawl.crawler import HttpFallbackCrawler
from web_crawl.recommendation.config import EmbeddingConfig, RecommendationConfig, RerankerConfig
from web_crawl.recommendation.pipeline import RecommendationPipeline
from web_crawl.url_validator import URLValidationError
from website_ingestion import (
    CrawlFrontier,
    InMemoryIngestionStore,
    IngestionJobRecord,
    IngestionOptions,
    JobStatus,
    SharedEmbeddingService,
    UniversalWebsiteIngestionPipeline,
    WebsitePageClassifier,
    WebsiteRecord,
    chunk_document_sections,
    derive_website_identity,
    extract_and_chunk_documents,
)
from website_ingestion.document_pipeline import extract_effective_date
from website_ingestion.schemas import (
    CrawlPageIR,
    DocumentSection,
    PageContentIR,
    PageMetadataIR,
)


def _make_crawler(fixture) -> HttpFallbackCrawler:
    return HttpFallbackCrawler(
        allow_private_networks=False,
        resolve_dns=False,
        transport=fixture.build_transport(),
    )


def _make_rec_pipeline() -> RecommendationPipeline:
    return RecommendationPipeline(
        RecommendationConfig(
            embedding=EmbeddingConfig(backend="hash", cache_path=None),
            reranker=RerankerConfig(backend="lexical"),
        )
    )


# ── 1. URL Validation & SSRF Protection ─────────────────────────────────────

@pytest.mark.parametrize(
    "bad_url",
    [
        "http://localhost:8000/admin",
        "http://127.0.0.1/secret",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/internal",
        "http://192.168.1.1/router",
        "http://metadata.google.internal/computeMetadata/v1/",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "https://user:pass@example.com/private",
    ],
)
def test_ssrf_and_invalid_urls_rejected(bad_url: str) -> None:
    with pytest.raises(URLValidationError):
        derive_website_identity(bad_url, allow_private_networks=False, resolve_dns=False)


@pytest.mark.asyncio
async def test_ssrf_blocks_redirect_to_metadata_endpoint() -> None:
    root = "https://redir.demo.test"
    fixture = build_policy_heavy_fixture()
    fixture.root_url = f"{root}/"
    fixture.pages = {
        f"{root}/": MockPageSpec(
            url=f"{root}/",
            html="",
            status_code=302,
            redirect_to="http://169.254.169.254/latest/meta-data/",
        )
    }
    crawler = _make_crawler(fixture)
    await crawler.start()
    try:
        with pytest.raises(URLValidationError, match="SSRF|non-public|blocked"):
            await crawler.arun(f"{root}/")
    finally:
        await crawler.close()


# ── 2. Crawl Frontier Prioritization & Trap Detection ───────────────────────

def test_crawl_frontier_prioritizes_high_value_pages_and_blocks_traps() -> None:
    root = "https://shop.demo.test/"
    frontier = CrawlFrontier(
        root_url=root,
        max_depth=3,
        max_pages=20,
        max_pagination_pages=3,
    )
    assert frontier.add(root, depth=0, source="root")
    assert frontier.add("/about-us", base_url=root, depth=1, anchor_text="About", source="nav")
    assert frontier.add("/products", base_url=root, depth=1, anchor_text="Shop Products", source="nav")
    assert frontier.add("/refund-policy", base_url=root, depth=1, anchor_text="Refund Policy", source="footer")

    # Crawl traps MUST be rejected
    assert not frontier.add("/login", base_url=root, depth=1)
    assert not frontier.add("/calendar/2025/04/18", base_url=root, depth=1)
    assert not frontier.add("/a/b/a/b/c", base_url=root, depth=1)  # repeated segment loop
    assert not frontier.add("/assets/brochure.pdf", base_url=root, depth=1)
    assert not frontier.add("/products?page=9", base_url=root, depth=1)  # exceeds max_pagination_pages=3
    assert not frontier.add("https://other-domain.test/products", base_url=root, depth=1)  # cross-domain

    # Query-parameter explosion cap (default max_query_variants_per_path=4)
    accepted_variants = sum(
        1 for i in range(12) if frontier.add(f"/products?color=c{i}", base_url=root, depth=1)
    )
    assert accepted_variants == 4

    # Verify root is popped first, then high-value products/refund-policy before generic /about-us
    popped = []
    while len(frontier) > 0:
        item = frontier.pop()
        assert item is not None
        popped.append(item.canonical_url)

    assert popped[0] == root
    assert popped.index("https://shop.demo.test/products") < popped.index("https://shop.demo.test/about-us")
    assert popped.index("https://shop.demo.test/refund-policy") < popped.index("https://shop.demo.test/about-us")


# ── 3. Multi-Label Page Classification ──────────────────────────────────────

@pytest.mark.asyncio
async def test_multilabel_page_classifier_routes_mixed_page_to_both_pipelines() -> None:
    classifier = WebsitePageClassifier(enable_llm_fallback=False)
    mixed_page = CrawlPageIR(
        website_id="site-1",
        tenant_id="t1",
        page_id="pg-1",
        url="https://skillcraft.demo.test/pricing-faq",
        canonical_url="https://skillcraft.demo.test/pricing-faq",
        title="Subscription Pricing Plans and Frequently Asked Questions",
        content=PageContentIR(
            cleaned_text=(
                "Starter Monthly Pass $39/month. Pro Annual Pass $299/year. "
                "Frequently Asked Questions: Can I request a refund? Yes, 14-day money-back guarantee."
            ),
            headings=[
                {"level": "h1", "text": "Pricing Plans and Frequently Asked Questions"},
                {"level": "h2", "text": "Frequently Asked Questions"},
                {"level": "h3", "text": "Can I request a refund if a course is not right for me?"},
            ],
            tables=[
                {
                    "headers": ["Plan", "Price", "Description"],
                    "rows": [["Starter", "$39/month", "Access to beginner courses"]],
                }
            ],
        ),
        metadata=PageMetadataIR(status_code=200, content_hash="abc123"),
    )

    res = await classifier.classify(mixed_page)
    assert "pricing" in res.page_types
    assert "faq" in res.page_types
    assert "recommendation" in res.processing_targets
    assert "rag" in res.processing_targets
    assert res.confidence > 0.5
    assert len(res.evidence) >= 2


# ── 4. Policy Document Extraction & Heading-Aware Semantic Chunking ─────────

def test_effective_date_and_heading_aware_chunker_preserves_faq_pairs() -> None:
    assert extract_effective_date("Effective Date: January 15, 2026. All returns...") == "January 15, 2026"
    assert extract_effective_date("Last updated: 2026-03-01") == "2026-03-01"

    from website_ingestion.schemas import ExtractedDocument

    sections = [
        DocumentSection(
            heading="Can I request a refund if a course is not right for me?",
            level=3,
            heading_path=["Refund Policy", "FAQ"],
            content=(
                "Q: Can I request a refund if a course is not right for me?\n"
                "A: Yes, all individual course purchases include a 14-day money-back guarantee "
                "if less than 25% of lessons are completed."
            ),
        ),
        DocumentSection(
            heading="Refund Processing Timeline",
            level=2,
            heading_path=["Refund Policy", "Refund Processing Timeline"],
            content=" ".join(
                [
                    f"Policy sentence {i}: Customers receive refunds within 5 business days after warehouse verification."
                    for i in range(45)
                ]
            ),
        ),
    ]
    doc = ExtractedDocument(
        document_id="doc_1",
        website_id="site_1",
        tenant_id="t1",
        document_type="refund_policy",
        title="Refund Policy",
        source_url="https://example.test/refunds",
        canonical_url="https://example.test/refunds",
        language="en",
        effective_date="January 15, 2026",
        sections=sections,
        raw_text="\n\n".join(s.content for s in sections),
        content_hash="hash_doc_1",
    )
    chunks = chunk_document_sections(
        doc,
        chunk_size_tokens=120,
        chunk_overlap_tokens=25,
    )
    assert len(chunks) >= 3
    # First chunk keeps FAQ question and answer intact together
    assert "Q: Can I request a refund" in chunks[0].content
    assert "14-day money-back guarantee" in chunks[0].content
    assert chunks[0].metadata["effective_date"] == "January 15, 2026"
    # Subsequent chunks split long section cleanly with sequential chunk_index
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert len({c.chunk_id for c in chunks}) == len(chunks)


# ── 5. Shared Embedding Service & Redis Fingerprint Caching ─────────────────

@pytest.mark.asyncio
async def test_shared_embedding_service_normalizes_and_caches_by_fingerprint() -> None:
    fake_redis = FakeRedisClient()
    cache = build_cache_service(redis_client=fake_redis, environment="test", jitter_ratio=0.0)
    svc = SharedEmbeddingService(backend="hash", dimension=512, cache=cache)
    svc.load()

    texts = ["TrailMax Running Shoes $119", "30-day return policy for unworn items"]
    out1 = await svc.embed_texts(texts, input_type="document", tenant_id="tenant-a")
    assert out1.vectors.shape == (2, 512)
    assert out1.generated_count == 2
    assert out1.cached_count == 0
    # L2 normalized
    norms = (out1.vectors ** 2).sum(axis=1) ** 0.5
    assert all(abs(n - 1.0) < 1e-4 for n in norms)

    # Second call with same texts -> 100% cache hit, 0 generated!
    out2 = await svc.embed_texts(texts, input_type="document", tenant_id="tenant-a")
    assert out2.generated_count == 0
    assert out2.cached_count == 2
    assert (out1.vectors - out2.vectors).max() < 1e-5


# ── 6. Multi-Domain Pipeline Execution (Table, Next.js, Multi-Entity, Policy)

@pytest.mark.asyncio
async def test_universal_pipeline_handles_diverse_domains_without_custom_config() -> None:
    fixtures = [
        build_ecommerce_fixture(),
        build_courses_fixture(),
        build_fitness_fixture(),
        build_nextjs_fixture(),
        build_policy_heavy_fixture(),
        build_unseen_multi_entity_fixture(),
    ]
    for fx in fixtures:
        store = InMemoryIngestionStore()
        rec_pipe = _make_rec_pipeline()
        emb = SharedEmbeddingService(backend="hash", dimension=512)
        emb.load()
        crawler = _make_crawler(fx)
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
                job_id=f"job_{fx.name}",
                website_id=website.website_id,
                tenant_id="eval",
                url=website.root_url,
                options=IngestionOptions(max_pages=25, max_depth=3, rate_limit_delay_s=0.0),
            )
            pipeline = UniversalWebsiteIngestionPipeline(
                store=store,
                embedding_service=emb,
                recommendation_repository=rec_pipe.repository,
                schema_registry=rec_pipe.registry,
                crawler=crawler,
                allow_private_networks=False,
                resolve_dns=False,
            )
            finished_job, finished_site = await pipeline.run(job=job, website=website)
            assert finished_job.status == JobStatus.READY, f"{fx.name} failed: {finished_job.errors}"
            assert finished_site.capabilities.agentic["ready"] is False

            # Check entities & policy readiness accurately reflect actual site content
            if fx.expected_entities:
                assert finished_site.capabilities.recommendation["ready"] is True
                assert finished_site.statistics.entities_indexed >= len(fx.expected_entities)
            else:
                assert finished_site.capabilities.recommendation["ready"] is False

            if fx.expected_policy_urls:
                assert finished_site.capabilities.policy_question["ready"] is True
                assert finished_site.statistics.chunks_indexed > 0

            # Verify no trap URLs were crawled
            crawled_urls = set(store.get_pages_map(website.website_id).keys())
            assert crawled_urls.isdisjoint(fx.expected_trap_urls), f"{fx.name} crawled traps: {crawled_urls & fx.expected_trap_urls}"
        finally:
            await crawler.close()


# ── 7. Incremental Refresh (304 Not Modified, Changed, 404 Prune, 503 Keep) ─

@pytest.mark.asyncio
async def test_incremental_refresh_304_update_404_prune_and_503_preserve() -> None:
    fx = build_ecommerce_fixture()
    fake_redis = FakeRedisClient()
    cache = build_cache_service(redis_client=fake_redis, environment="test", jitter_ratio=0.0)
    store = InMemoryIngestionStore()
    rec_pipe = _make_rec_pipeline()
    emb = SharedEmbeddingService(backend="hash", dimension=512, cache=cache)
    emb.load()

    identity = derive_website_identity(fx.root_url, tenant_id="t1", resolve_dns=False)
    website = WebsiteRecord(
        website_id=identity.website_id,
        tenant_id="t1",
        root_url=identity.root_url,
        canonical_root_url=identity.canonical_root_url,
        domain=identity.domain,
    )

    # Seed a dependent recommendation cache key to verify invalidation on index update
    dep_key = cache.keys.build(
        namespace="recommendation",
        version="v1",
        payload={"q": "running shoes"},
        tenant=website.website_id,
    )
    await cache.set(dep_key, {"stale": True}, ttl=300, namespace="recommendation")
    assert await cache.exists(dep_key)

    crawler1 = _make_crawler(fx)
    await crawler1.start()
    try:
        pipe1 = UniversalWebsiteIngestionPipeline(
            store=store,
            embedding_service=emb,
            recommendation_repository=rec_pipe.repository,
            schema_registry=rec_pipe.registry,
            cache=cache,
            crawler=crawler1,
            allow_private_networks=False,
            resolve_dns=False,
        )
        job1 = IngestionJobRecord(
            job_id="job_initial",
            website_id=website.website_id,
            tenant_id="t1",
            url=website.root_url,
            options=IngestionOptions(max_pages=20, max_depth=3, rate_limit_delay_s=0.0),
        )
        job1, website = await pipe1.run(job=job1, website=website)
        assert job1.status == JobStatus.READY
        assert website.index_version == 1
        assert not await cache.exists(dep_key)  # invalidated!
        initial_docs = {d.source_url for d in store.list_documents(website.website_id, tenant_id="t1")}
        assert "https://gearpeak.demo.test/policies/returns" in initial_docs
        assert "https://gearpeak.demo.test/policies/shipping" in initial_docs
    finally:
        await crawler1.close()

    # Run 2: Incremental refresh with ZERO changes -> HTTP 304 Not Modified on every page
    crawler2 = _make_crawler(fx)
    await crawler2.start()
    try:
        pipe2 = UniversalWebsiteIngestionPipeline(
            store=store,
            embedding_service=emb,
            recommendation_repository=rec_pipe.repository,
            schema_registry=rec_pipe.registry,
            cache=cache,
            crawler=crawler2,
            allow_private_networks=False,
            resolve_dns=False,
        )
        job2 = IngestionJobRecord(
            job_id="job_refresh_noop",
            website_id=website.website_id,
            tenant_id="t1",
            url=website.root_url,
            is_refresh=True,
            options=IngestionOptions(max_pages=20, max_depth=3, rate_limit_delay_s=0.0),
        )
        job2, website = await pipe2.run(job=job2, website=website)
        assert job2.status == JobStatus.READY
        assert job2.statistics.pages_unchanged >= 6
        assert job2.statistics.embeddings_generated == 0
        assert website.index_version == 1  # unchanged!
    finally:
        await crawler2.close()

    # Run 3: Mutate fixture:
    # - /policies/returns -> updated wording (45 days instead of 30 days) + new ETag
    # - /policies/shipping -> temporary 503 outage (existing doc MUST NOT be deleted!)
    # - /products/aerolite-jacket -> confirmed 404 removal (page removed from pages map!)
    fx_v2 = copy.deepcopy(fx)
    returns_spec = fx_v2.pages["https://gearpeak.demo.test/policies/returns"]
    returns_spec.html = returns_spec.html.replace("30 days", "45 days")
    returns_spec.headers["etag"] = '"gp-returns-v2"'

    shipping_spec = fx_v2.pages["https://gearpeak.demo.test/policies/shipping"]
    shipping_spec.status_code = 503
    shipping_spec.html = "<html><body><h1>503 Service Unavailable</h1></body></html>"
    shipping_spec.headers.pop("etag", None)

    fx_v2.pages.pop("https://gearpeak.demo.test/products/aerolite-jacket")

    crawler3 = _make_crawler(fx_v2)
    await crawler3.start()
    try:
        pipe3 = UniversalWebsiteIngestionPipeline(
            store=store,
            embedding_service=emb,
            recommendation_repository=rec_pipe.repository,
            schema_registry=rec_pipe.registry,
            cache=cache,
            crawler=crawler3,
            allow_private_networks=False,
            resolve_dns=False,
        )
        job3 = IngestionJobRecord(
            job_id="job_refresh_delta",
            website_id=website.website_id,
            tenant_id="t1",
            url=website.root_url,
            is_refresh=True,
            options=IngestionOptions(max_pages=20, max_depth=3, rate_limit_delay_s=0.0),
        )
        job3, website = await pipe3.run(job=job3, website=website)
        assert job3.status == JobStatus.PARTIALLY_READY  # because 503 + 404 failed pages occurred
        assert website.index_version == 2
        assert website.document_index_version >= 2

        docs_after = {d.source_url: d for d in store.list_documents(website.website_id, tenant_id="t1")}
        # Updated policy page now has "45 days"
        assert "45 days" in docs_after["https://gearpeak.demo.test/policies/returns"].raw_text
        # Temporarily 503 shipping policy was PRESERVED (NOT deleted!)
        assert "https://gearpeak.demo.test/policies/shipping" in docs_after
        assert "$75" in docs_after["https://gearpeak.demo.test/policies/shipping"].raw_text
        # Confirmed 404 page was pruned from crawled pages table
        pages_after = store.get_pages_map(website.website_id)
        assert "https://gearpeak.demo.test/products/aerolite-jacket" not in pages_after
    finally:
        await crawler3.close()


@pytest.mark.asyncio
async def test_startup_recovery_clears_stuck_crawling_websites() -> None:
    """Worker restart recovery must reconcile BOTH `ing_jobs` AND `ing_websites` so sites never stick at `crawling`."""
    from app.services.recommendation_service import RecommendationService
    from app.services.website_ingestion_service import WebsiteIngestionService
    from website_ingestion.schemas import WebsiteCapabilities

    store = InMemoryIngestionStore()
    # Case 1: Website had prior indexed data, then a refresh got interrupted mid-crawl
    store.upsert_website(
        WebsiteRecord(
            website_id="fitlab-existing",
            tenant_id="t1",
            root_url="https://fitlab.example",
            canonical_root_url="https://fitlab.example",
            domain="fitlab.example",
            status=JobStatus.CRAWLING,
            latest_job_id="job_1",
            capabilities=WebsiteCapabilities(recommendation={"ready": True, "entities": 20}),
        )
    )
    store.upsert_job(
        IngestionJobRecord(
            job_id="job_1",
            website_id="fitlab-existing",
            tenant_id="t1",
            url="https://fitlab.example",
            status=JobStatus.CRAWLING,
            is_refresh=True,
        )
    )

    # Case 2: Brand new website with no indexed data yet, interrupted mid-crawl (job already failed earlier)
    store.upsert_website(
        WebsiteRecord(
            website_id="newsite-empty",
            tenant_id="t1",
            root_url="https://newsite.example",
            canonical_root_url="https://newsite.example",
            domain="newsite.example",
            status=JobStatus.CRAWLING,
            latest_job_id="job_2",
        )
    )
    store.upsert_job(
        IngestionJobRecord(
            job_id="job_2",
            website_id="newsite-empty",
            tenant_id="t1",
            url="https://newsite.example",
            status=JobStatus.FAILED,
        )
    )

    emb = SharedEmbeddingService(backend="hash", dimension=512)
    svc = WebsiteIngestionService(
        recommendation_service=RecommendationService(),
        store=store,
        embedding_service=emb,
    )
    await svc.startup()

    # Job 1 marked failed; Website 1 restored to READY because prior indexed data exists
    job1 = store.get_job("job_1")
    site1 = store.get_website("fitlab-existing")
    assert job1 is not None and job1.status == JobStatus.FAILED
    assert site1 is not None and site1.status == JobStatus.READY
    assert any("interrupted" in w.lower() for w in site1.warnings)

    # Website 2 had no prior data -> marked FAILED instead of stuck at CRAWLING
    site2 = store.get_website("newsite-empty")
    assert site2 is not None and site2.status == JobStatus.FAILED
    assert any("interrupted" in e.lower() for e in site2.errors)
