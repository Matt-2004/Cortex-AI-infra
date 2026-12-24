"""
crawl_service.py: application service wrapping the existing Crawl4AI WebCrawlerPipeline
with centralized Redis cache-aside, distributed lock stampede protection, and SSRF enforcement.
"""

from __future__ import annotations

import asyncio
import os
import time
from typing import Any, Callable

from app.core import config
from app.core.errors import (
    BlockedURLServiceError,
    CrawlTimeoutServiceError,
    CrawlUpstreamServiceError,
    ValidationServiceError,
)
from app.core.logs import log
from infrastructure.cache import CacheKeyBuilder, CacheService, SingleFlight, compute_fingerprint
from web_crawl import (
    CrawlerSettings,
    CrawlStatus,
    HttpFallbackCrawler,
    HybridUniversalCrawler,
    PipelineConfig,
    URLValidationError,
    WebCrawlerPipeline,
    validate_url,
)

_SSRF_BLOCK_MARKERS = (
    "ssrf",
    "blocked",
    "non-public ip",
    "unsafe host",
    "unsafe redirect",
    "robots.txt",
)


def _is_ssrf_or_blocked_message(message: str) -> bool:
    low = (message or "").lower()
    return any(marker in low for marker in _SSRF_BLOCK_MARKERS)


class CrawlService:
    """Application service orchestrating safe, concurrency-bounded, cached web crawling."""

    def __init__(
        self,
        *,
        cache: CacheService | None = None,
        max_concurrent: int | None = None,
        default_timeout_s: float | None = None,
        max_depth_limit: int | None = None,
        max_pages_limit: int | None = None,
        max_html_chars: int | None = None,
        respect_robots_txt: bool | None = None,
        allow_private_networks: bool | None = None,
        headless: bool | None = None,
        extraction_version: str | None = None,
        cache_ttl_seconds: int | None = None,
        crawler_base_dir: str | None = None,
        pipeline_factory: Callable[[PipelineConfig], Any] | None = None,
        shared_crawler: Any | None = None,
    ) -> None:
        self._cache = cache
        self._max_concurrent = max(
            1, max_concurrent if max_concurrent is not None else config.CRAWL_MAX_CONCURRENT
        )
        self._default_timeout_s = (
            default_timeout_s if default_timeout_s is not None else config.CRAWL_TIMEOUT_SECONDS
        )
        self._max_depth_limit = (
            max_depth_limit if max_depth_limit is not None else config.CRAWL_MAX_DEPTH
        )
        self._max_pages_limit = (
            max_pages_limit if max_pages_limit is not None else config.CRAWL_MAX_PAGES
        )
        self._max_html_chars = (
            max_html_chars if max_html_chars is not None else config.CRAWL_MAX_HTML_CHARS
        )
        self._respect_robots_txt = (
            respect_robots_txt if respect_robots_txt is not None else config.CRAWL_RESPECT_ROBOTS_TXT
        )
        self._allow_private_networks = (
            allow_private_networks
            if allow_private_networks is not None
            else config.CRAWL_ALLOW_PRIVATE_NETWORKS
        )
        self._headless = headless if headless is not None else config.CRAWL_HEADLESS
        self._extraction_version = extraction_version or config.CRAWL_EXTRACTION_VERSION
        self._cache_ttl = cache_ttl_seconds
        self._crawler_base_dir = crawler_base_dir or config.CRAWL4_AI_BASE_DIRECTORY
        self._pipeline_factory = pipeline_factory or WebCrawlerPipeline

        self._semaphore = asyncio.Semaphore(self._max_concurrent)
        self._browser_lock = asyncio.Lock()
        self._fallback_key_builder = CacheKeyBuilder(environment=config.APP_ENV)
        self._local_sf = SingleFlight()
        self._shared_crawler: Any | None = shared_crawler
        self._owns_crawler: bool = shared_crawler is None
        self._crawler_available: bool = False
        self._crawler_engine: str = "custom" if shared_crawler is not None else "uninitialized"
        self._browser_started: bool = shared_crawler is not None
        self._last_error: str | None = None

    @property
    def is_ready(self) -> bool:
        return self._crawler_available or self._shared_crawler is not None

    @property
    def browser_started(self) -> bool:
        return self._browser_started

    @property
    def engine(self) -> str:
        return self._crawler_engine

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def status_summary(self) -> dict[str, Any]:
        return {
            "ready": self.is_ready,
            "engine": self._crawler_engine,
            "browser_started": self._browser_started,
            "max_concurrent": self._max_concurrent,
            "timeout_seconds": self._default_timeout_s,
            "extraction_version": self._extraction_version,
            "error": self._last_error,
        }

    def _ensure_base_directory(self) -> None:
        os.environ.setdefault("CRAWL4_AI_BASE_DIRECTORY", self._crawler_base_dir)
        os.makedirs(self._crawler_base_dir, exist_ok=True)

    async def startup(self, *, init_browser: bool = False) -> None:
        """Select Crawl4AI browser engine if installed, otherwise lightweight SSRF-safe httpx fallback."""
        self._ensure_base_directory()
        if self._shared_crawler is not None:
            self._crawler_available = True
            self._browser_started = True
            self._last_error = None
            return

        import importlib.util

        if importlib.util.find_spec("crawl4ai") is not None:
            self._crawler_engine = "crawl4ai"
            self._crawler_available = True
            self._last_error = None
            if init_browser:
                try:
                    await self._get_or_start_browser()
                except Exception as exc:
                    self._last_error = f"{type(exc).__name__}: {exc}"
                    log.error("Failed to initialize Crawl4AI browser at startup: %s", self._last_error)
            return

        # No Playwright/Crawl4AI installed -> use lightweight SSRF-safe httpx HTTP crawler
        self._crawler_engine = "httpx"
        self._crawler_available = True
        self._last_error = None
        log.info("CrawlService ready using lightweight httpx crawler (Playwright/Crawl4AI not installed).")

    async def _get_or_start_browser(self) -> Any:
        if self._shared_crawler is not None:
            return self._shared_crawler

        async with self._browser_lock:
            if self._shared_crawler is not None:
                return self._shared_crawler

            self._ensure_base_directory()
            try:
                from crawl4ai import AsyncWebCrawler, BrowserConfig

                browser_cfg = BrowserConfig(
                    headless=self._headless,
                    user_agent=CrawlerSettings().user_agent,
                    verbose=False,
                    extra_args=["--disable-dev-shm-usage", "--no-sandbox"],
                )
                crawler = AsyncWebCrawler(
                    config=browser_cfg,
                    base_directory=self._crawler_base_dir,
                )
                await crawler.start()
                self._shared_crawler = crawler
                self._owns_crawler = True
                self._crawler_engine = "crawl4ai"
                self._crawler_available = True
                self._browser_started = True
                self._last_error = None
                log.info("Started shared Crawl4AI browser instance (headless=%s).", self._headless)
                return self._shared_crawler
            except ImportError:
                hybrid_crawler = HybridUniversalCrawler(
                    user_agent=CrawlerSettings().user_agent,
                    timeout_s=self._default_timeout_s,
                    allow_private_networks=self._allow_private_networks,
                    max_bytes=self._max_html_chars,
                    enable_browser=False,
                    enable_api_probe_fallback=True,
                )
                await hybrid_crawler.start()
                self._shared_crawler = hybrid_crawler
                self._owns_crawler = True
                self._crawler_engine = "httpx+api"
                self._crawler_available = True
                self._browser_started = False
                self._last_error = None
                log.info("Started shared hybrid httpx+api crawler (Crawl4AI not installed).")
                return self._shared_crawler
            except Exception as exc:
                self._browser_started = False
                self._last_error = f"{type(exc).__name__}: {exc}"
                log.error("Failed to start crawler engine: %s", self._last_error)
                raise CrawlUpstreamServiceError(
                    "Failed to initialize crawler engine.",
                    status=503,
                    code="browser_failure",
                ) from exc

    async def shutdown(self) -> None:
        """Close the shared Crawl4AI browser instance cleanly during shutdown."""
        async with self._browser_lock:
            crawler = self._shared_crawler
            self._shared_crawler = None
            self._browser_started = False
            if crawler is not None and self._owns_crawler:
                try:
                    await crawler.close()
                    log.info("Closed shared Crawl4AI browser instance.")
                except Exception as exc:
                    log.warning("Error closing Crawl4AI browser: %s", exc)

    def _build_pipeline_config(
        self,
        options: dict[str, Any],
    ) -> tuple[PipelineConfig, float, dict[str, Any], dict[str, Any]]:
        capture_network = bool(options.get("capture_network_requests", True))
        scan_full_page = bool(options.get("scan_full_page", True))
        max_depth = min(max(0, int(options.get("max_depth", 0))), self._max_depth_limit)
        max_pages = min(max(1, int(options.get("max_pages", 1))), self._max_pages_limit)
        discover_sitemap = bool(options.get("discover_sitemap", False))
        respect_robots = bool(options.get("respect_robots_txt", self._respect_robots_txt))
        requested_timeout = options.get("timeout_seconds")
        timeout_s = (
            min(max(5.0, float(requested_timeout)), self._default_timeout_s)
            if requested_timeout is not None
            else self._default_timeout_s
        )
        page_timeout_ms = min(config.CRAWL_PAGE_TIMEOUT_MS, max(5_000, int(timeout_s * 1000)))
        max_retries = min(max(0, int(options.get("max_retries", 1))), 3)

        crawler_settings = CrawlerSettings(
            headless=self._headless,
            page_timeout_ms=page_timeout_ms,
            max_retries=max_retries,
            scan_full_page=scan_full_page,
            capture_network_requests=capture_network,
            max_depth=max_depth,
            max_pages=max_pages,
            discover_sitemap=discover_sitemap,
            respect_robots_txt=respect_robots,
            allow_private_networks=self._allow_private_networks,
            max_html_chars=self._max_html_chars,
            # Never capture heavy raw artifacts in API responses / cache
            include_screenshot=False,
            include_pdf=False,
            include_mhtml=False,
            include_raw_html=False,
        )
        pipeline_cfg = PipelineConfig(crawler=crawler_settings)
        crawl_config_fp = {
            "capture_network_requests": capture_network,
            "scan_full_page": scan_full_page,
            "max_depth": max_depth,
            "max_pages": max_pages,
            "discover_sitemap": discover_sitemap,
            "respect_robots_txt": respect_robots,
        }
        extraction_config_fp = {
            "max_html_chars": self._max_html_chars,
            "llm_enabled": pipeline_cfg.llm.enabled,
        }
        return pipeline_cfg, timeout_s, crawl_config_fp, extraction_config_fp

    def _validate_target_url(self, raw_url: str) -> str:
        try:
            return validate_url(
                raw_url,
                allow_private_networks=self._allow_private_networks,
                resolve_dns=not self._allow_private_networks,
            )
        except URLValidationError as exc:
            msg = str(exc)
            if _is_ssrf_or_blocked_message(msg):
                raise BlockedURLServiceError(msg) from exc
            raise ValidationServiceError(msg, code="invalid_url") from exc

    def build_cache_key(
        self,
        normalized_url: str,
        *,
        crawl_config: dict[str, Any],
        extraction_config: dict[str, Any],
        tenant_scope: str | None = None,
    ) -> str:
        keys = self._cache.keys if self._cache is not None else self._fallback_key_builder
        return keys.crawl_key(
            normalized_url=normalized_url,
            crawl_config=crawl_config,
            extraction_config=extraction_config,
            extraction_version=self._extraction_version,
            tenant=tenant_scope,
        )

    async def invalidate_cache(
        self,
        url: str,
        options: dict[str, Any] | None = None,
        *,
        tenant_scope: str | None = None,
    ) -> bool:
        if self._cache is None:
            return False
        normalized_url = self._validate_target_url(url)
        _, _, crawl_fp, ext_fp = self._build_pipeline_config(options or {})
        key = self.build_cache_key(
            normalized_url,
            crawl_config=crawl_fp,
            extraction_config=ext_fp,
            tenant_scope=tenant_scope,
        )
        return (await self._cache.delete(key)) > 0

    async def invalidate_tenant_cache(self, *, tenant_scope: str | None = None) -> int:
        """Targeted SCAN-based invalidation for a website/tenant scope."""
        if self._cache is None:
            return 0
        pattern = self._cache.keys.namespace_pattern(
            namespace="crawl",
            tenant=tenant_scope or "*",
        )
        return await self._cache.invalidate_pattern(pattern)

    async def crawl(
        self,
        url: str,
        options: dict[str, Any] | None = None,
        *,
        force_refresh: bool = False,
        tenant_scope: str | None = None,
    ) -> dict[str, Any]:
        """Validate URL, then execute cache-aside crawling with distributed lock protection."""
        opts = dict(options or {})
        effective_force_refresh = bool(force_refresh or opts.get("force_refresh", False))

        # 1. Validate URL BEFORE cache lookup (SSRF & syntax protection)
        normalized_url = self._validate_target_url(url)
        pipeline_cfg, timeout_s, crawl_fp, ext_fp = self._build_pipeline_config(opts)
        cache_key = self.build_cache_key(
            normalized_url,
            crawl_config=crawl_fp,
            extraction_config=ext_fp,
            tenant_scope=tenant_scope,
        )

        # Never serve or store cached entries when private-network crawling is enabled
        cache_allowed = self._cache is not None and not self._allow_private_networks

        async def _execute_crawl() -> dict[str, Any]:
            started = time.perf_counter()
            async with self._semaphore:
                crawler_instance = (
                    self._shared_crawler
                    if self._pipeline_factory is not WebCrawlerPipeline
                    else await self._get_or_start_browser()
                )
                pipeline = self._pipeline_factory(pipeline_cfg)
                try:
                    processed, _ = await asyncio.wait_for(
                        pipeline.crawl(normalized_url, crawler=crawler_instance),
                        timeout=timeout_s,
                    )
                except asyncio.TimeoutError as exc:
                    raise CrawlTimeoutServiceError(
                        f"Crawl timed out after {timeout_s:.1f}s for {normalized_url}.",
                        details={"url": normalized_url, "timeout_seconds": timeout_s},
                    ) from exc
                except (
                    ValidationServiceError,
                    BlockedURLServiceError,
                    CrawlTimeoutServiceError,
                    CrawlUpstreamServiceError,
                ):
                    raise
                except Exception as exc:
                    log.exception("Unexpected crawler failure for %s", normalized_url)
                    raise CrawlUpstreamServiceError(
                        f"Crawler execution failed: {type(exc).__name__}",
                        status=502,
                        code="browser_failure",
                        details={"url": normalized_url},
                    ) from exc

            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            crawl_status = str(processed.get("crawl_status") or CrawlStatus.NETWORK_ERROR.value)
            http_status = processed.get("http_status")
            errors = list(processed.get("errors") or [])
            warnings = list(processed.get("warnings") or [])

            if crawl_status == CrawlStatus.VALIDATION_ERROR.value:
                msg = errors[0] if errors else "URL validation failed."
                if _is_ssrf_or_blocked_message(msg):
                    raise BlockedURLServiceError(msg, details={"url": normalized_url})
                raise ValidationServiceError(msg, code="invalid_url", details={"url": normalized_url})

            if crawl_status == CrawlStatus.BLOCKED_BY_ROBOTS.value:
                msg = errors[0] if errors else f"Crawling disallowed by robots.txt for {normalized_url}."
                raise BlockedURLServiceError(msg, details={"url": normalized_url, "crawl_status": crawl_status})

            if crawl_status not in (CrawlStatus.SUCCESS.value, CrawlStatus.PARTIAL_SUCCESS.value):
                msg = errors[0] if errors else f"Crawl failed with status '{crawl_status}'."
                code_map = {
                    CrawlStatus.HTTP_ERROR.value: "crawl_http_error",
                    CrawlStatus.SOFT_404.value: "crawl_soft_404",
                    CrawlStatus.AUTH_REQUIRED.value: "crawl_auth_required",
                    CrawlStatus.EMPTY_PAGE.value: "crawl_empty_page",
                    CrawlStatus.NETWORK_ERROR.value: "crawl_network_error",
                }
                raise CrawlUpstreamServiceError(
                    msg,
                    status=502,
                    code=code_map.get(crawl_status, "crawl_failed"),
                    details={
                        "url": normalized_url,
                        "final_url": processed.get("final_url"),
                        "status_code": http_status,
                        "crawl_status": crawl_status,
                        "errors": errors,
                    },
                )

            # Strip any debug artifacts defensively before returning or caching
            clean_data = {k: v for k, v in processed.items() if k != "debug_artifacts"}
            content_hash = compute_fingerprint(
                {
                    "text": (clean_data.get("main_content") or {}).get("text", ""),
                    "entities": clean_data.get("extracted_entities") or [],
                },
                length=32,
            )

            return {
                "success": True,
                "url": normalized_url,
                "final_url": processed.get("final_url") or normalized_url,
                "status_code": http_status,
                "crawl_status": crawl_status,
                "data": clean_data,
                "metadata": {
                    "cached": False,
                    "cached_at": None,
                    "cache_ttl_remaining": None,
                    "content_hash": content_hash,
                    "extraction_version": self._extraction_version,
                    "extraction_method": processed.get("extraction_method"),
                    "entity_count": len(processed.get("extracted_entities") or []),
                    "api_response_count": len(processed.get("useful_api_responses") or []),
                    "pages_crawled": processed.get("pages_crawled", 1),
                    "duration_ms": elapsed_ms,
                    "warnings": warnings,
                },
            }

        def _is_cacheable_crawl(res: dict[str, Any]) -> bool:
            status_code = res.get("status_code")
            if status_code is not None and int(status_code) >= 400:
                return False
            return bool(
                res.get("success")
                and res.get("crawl_status") in (CrawlStatus.SUCCESS.value, CrawlStatus.PARTIAL_SUCCESS.value)
            )

        if cache_allowed and self._cache is not None:
            computed = await self._cache.get_or_compute(
                key=cache_key,
                compute_fn=_execute_crawl,
                ttl=self._cache_ttl,
                namespace="crawl",
                force_refresh=effective_force_refresh,
                should_cache=_is_cacheable_crawl,
                use_distributed_lock=True,
                lock_ttl_ms=max(30_000, int(timeout_s * 1000)),
            )
            payload = dict(computed.value)
            meta = dict(payload.get("metadata") or {})
            meta["cached"] = computed.cached
            meta["cached_at"] = computed.cached_at
            meta["cache_ttl_remaining"] = computed.ttl_remaining
            if computed.cached:
                self._cache.metrics.record_crawl_avoided()
            return {**payload, "metadata": meta}

        sf_key = f"{cache_key}:refresh" if effective_force_refresh else cache_key
        result, _ = await self._local_sf.run(sf_key, _execute_crawl)
        return result
