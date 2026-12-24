"""Asynchronous Crawl4AI crawling orchestration with retries, robots.txt, rate limiting, and deep crawl."""

from __future__ import annotations

import asyncio
import logging
import random
import re
import time
import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx

from .config import PipelineConfig
from .data_extractor import extract_page_data
from .normalizer import deduplicate_and_merge_entities
from .response_validator import CrawlStatus
from .storage import serialize_raw_crawl_result
from .url_validator import URLValidationError, canonicalize_url, is_same_domain, validate_url

logger = logging.getLogger("web_crawl.crawler")

# Smart content-readiness predicate:
# Uses DOM readiness + dynamic content stabilization instead of fragile networkidle (which hangs on
# WebSockets/Socket.IO/slow third-party widgets). Waits for skeletons/loaders to finish and for
# meaningful rendered text to stabilize, while self-bounding so sparse/404 pages return cleanly.
CONTENT_READY_JS = """js:() => {
  if (!window.__crawlReadyStart) window.__crawlReadyStart = Date.now();
  const elapsed = Date.now() - window.__crawlReadyStart;
  if (document.readyState !== 'complete' || !document.body) return false;
  const root = document.querySelector('main') || document.body;
  const text = (root.innerText || '').trim();
  const textLen = text.length;
  const hasSkeleton = Boolean(
    root.querySelector('[aria-busy="true"], [data-loading="true"], .skeleton, .animate-pulse')
  );
  if (hasSkeleton && elapsed < 10000) return false;
  if (elapsed < 1200) return false;
  if (textLen >= 180) {
    if (window.__crawlLastLen !== textLen) {
      window.__crawlLastLen = textLen;
      window.__crawlStableSince = Date.now();
      return false;
    }
    if (Date.now() - (window.__crawlStableSince || 0) >= 600) return true;
    return elapsed >= 8000;
  }
  return elapsed >= 5500;
}"""


@dataclass(slots=True)
class RobotsRule:
    allow: bool
    path: str


@dataclass(slots=True)
class RobotsPolicy:
    rules_by_agent: dict[str, list[RobotsRule]] = field(default_factory=dict)
    crawl_delay_s: float = 0.0
    sitemaps: list[str] = field(default_factory=list)
    fetched: bool = False


def _parse_robots_txt(lines: list[str], user_agent: str) -> RobotsPolicy:
    """Parse robots.txt using RFC 9309 longest-match semantics."""
    policy = RobotsPolicy(fetched=True)
    current_agents: list[str] = []
    seen_rule_in_group = False

    for raw_line in lines:
        line = raw_line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        directive, value = line.split(":", 1)
        directive = directive.strip().lower()
        value = value.strip()

        if directive == "sitemap" and value:
            policy.sitemaps.append(value)
        elif directive == "user-agent":
            if seen_rule_in_group:
                current_agents = []
                seen_rule_in_group = False
            if value:
                current_agents.append(value.lower())
        elif directive in ("allow", "disallow"):
            seen_rule_in_group = True
            if not current_agents:
                continue
            if directive == "disallow" and value == "":
                continue
            rule = RobotsRule(allow=(directive == "allow"), path=value)
            for agent in current_agents:
                policy.rules_by_agent.setdefault(agent, []).append(rule)
        elif directive == "crawl-delay":
            seen_rule_in_group = True
            try:
                delay = float(value)
                ua_low = user_agent.lower()
                if any(a == "*" or a in ua_low for a in current_agents) and delay > policy.crawl_delay_s:
                    policy.crawl_delay_s = delay
            except ValueError:
                pass

    return policy


def _evaluate_robots_rules(policy: RobotsPolicy, user_agent: str, url: str) -> bool:
    """Return True if URL is allowed under RFC 9309 longest-match-wins rules."""
    if not policy.rules_by_agent:
        return True

    ua_low = user_agent.lower()
    matching_agents = [a for a in policy.rules_by_agent if a != "*" and a in ua_low]
    if matching_agents:
        best_agent = max(matching_agents, key=len)
        rules = policy.rules_by_agent[best_agent]
    else:
        rules = policy.rules_by_agent.get("*", [])

    if not rules:
        return True

    parsed = urlparse(url)
    target_path = parsed.path or "/"
    if parsed.query:
        target_path = f"{target_path}?{parsed.query}"

    best_rule: RobotsRule | None = None
    best_len = -1
    for rule in rules:
        if not rule.path:
            continue
        if target_path.startswith(rule.path):
            rule_len = len(rule.path)
            if rule_len > best_len or (rule_len == best_len and rule.allow):
                best_len = rule_len
                best_rule = rule

    return True if best_rule is None else best_rule.allow


async def _safe_http_get(
    client: httpx.AsyncClient,
    url: str,
    *,
    allow_private_networks: bool = False,
    max_redirects: int = 5,
    max_bytes: int = 2_000_000,
) -> httpx.Response | None:
    """Perform an HTTP GET with SSRF revalidation on every redirect hop."""
    current = validate_url(url, allow_private_networks=allow_private_networks)
    for _ in range(max_redirects + 1):
        resp = await client.get(current, follow_redirects=False)
        if resp.status_code in (301, 302, 303, 307, 308):
            location = resp.headers.get("location")
            if not location:
                return resp
            next_url = urljoin(current, location)
            current = validate_url(next_url, allow_private_networks=allow_private_networks)
            continue
        if len(resp.content) > max_bytes:
            return None
        return resp
    return None


class RobotsManager:
    """Fetches and caches robots.txt policies per origin."""

    def __init__(
        self,
        user_agent: str,
        timeout_s: float = 8.0,
        allow_private_networks: bool = False,
    ) -> None:
        self.user_agent = user_agent
        self.timeout_s = timeout_s
        self.allow_private_networks = allow_private_networks
        self._cache: dict[str, RobotsPolicy] = {}

    async def get_policy(self, url: str) -> RobotsPolicy:
        parsed = urlparse(url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        if origin in self._cache:
            return self._cache[origin]

        robots_url = f"{origin}/robots.txt"
        policy = RobotsPolicy(fetched=True)
        try:
            async with httpx.AsyncClient(
                timeout=self.timeout_s,
                follow_redirects=False,
                headers={"User-Agent": self.user_agent},
            ) as client:
                resp = await _safe_http_get(
                    client,
                    robots_url,
                    allow_private_networks=self.allow_private_networks,
                )
            if resp is not None and resp.status_code == 200 and resp.text:
                policy = _parse_robots_txt(resp.text.splitlines(), self.user_agent)
        except Exception as exc:
            logger.debug("Could not fetch robots.txt for %s: %s", origin, exc)

        self._cache[origin] = policy
        return policy

    async def is_allowed(self, url: str) -> tuple[bool, float]:
        policy = await self.get_policy(url)
        allowed = _evaluate_robots_rules(policy, self.user_agent, url)
        return allowed, policy.crawl_delay_s


async def discover_sitemap_urls(
    base_url: str,
    *,
    robots_manager: RobotsManager | None = None,
    timeout_s: float = 10.0,
    max_urls: int = 30,
    user_agent: str = "WebDataExtractorBot/1.0",
    allow_private_networks: bool = False,
) -> list[str]:
    """Discover same-domain URLs from robots.txt Sitemap directives and /sitemap.xml."""
    parsed = urlparse(base_url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    sitemap_queue: deque[tuple[str, int]] = deque()
    seen_sitemaps: set[str] = set()

    if robots_manager is not None:
        policy = await robots_manager.get_policy(base_url)
        for sm in policy.sitemaps:
            sitemap_queue.append((sm, 0))
    sitemap_queue.append((f"{origin}/sitemap.xml", 0))

    discovered: list[str] = []
    seen_urls: set[str] = set()

    async with httpx.AsyncClient(
        timeout=timeout_s,
        follow_redirects=False,
        headers={"User-Agent": user_agent},
    ) as client:
        while sitemap_queue and len(discovered) < max_urls:
            sm_url, depth = sitemap_queue.popleft()
            if sm_url in seen_sitemaps or depth > 2:
                continue
            seen_sitemaps.add(sm_url)

            try:
                resp = await _safe_http_get(
                    client,
                    sm_url,
                    allow_private_networks=allow_private_networks,
                )
                if resp is None or resp.status_code != 200 or not resp.text:
                    continue
                root = ET.fromstring(resp.text)
            except Exception as exc:
                logger.debug("Skipping sitemap %s: %s", sm_url, exc)
                continue

            root_tag = root.tag.lower()
            if root_tag.endswith("sitemapindex"):
                for loc in root.iter():
                    if loc.tag.lower().endswith("loc") and loc.text:
                        child_sm = loc.text.strip()
                        if child_sm and child_sm not in seen_sitemaps:
                            sitemap_queue.append((child_sm, depth + 1))
            elif root_tag.endswith("urlset"):
                for loc in root.iter():
                    if loc.tag.lower().endswith("loc") and loc.text:
                        canon = canonicalize_url(loc.text.strip(), base_url=base_url)
                        if canon and is_same_domain(canon, base_url) and canon not in seen_urls:
                            seen_urls.add(canon)
                            discovered.append(canon)
                            if len(discovered) >= max_urls:
                                break

    return discovered


class RateLimiter:
    """Simple per-host asynchronous rate limiter."""

    def __init__(self, default_delay_s: float = 0.5) -> None:
        self.default_delay_s = max(0.0, default_delay_s)
        self._last_request_at: dict[str, float] = {}

    async def wait_for_host(self, url: str, min_delay_s: float = 0.0) -> None:
        host = (urlparse(url).hostname or "").lower()
        delay = max(self.default_delay_s, min_delay_s)
        if delay <= 0:
            return
        now = time.monotonic()
        last = self._last_request_at.get(host)
        if last is not None:
            remaining = delay - (now - last)
            if remaining > 0:
                await asyncio.sleep(remaining)
        self._last_request_at[host] = time.monotonic()


def _build_debug_artifacts(result: Any, config: PipelineConfig) -> dict[str, Any]:
    artifacts: dict[str, Any] = {}
    if config.crawler.include_raw_html and getattr(result, "html", None):
        artifacts["raw_html"] = result.html
    if config.crawler.include_screenshot and getattr(result, "screenshot", None):
        artifacts["screenshot_base64"] = result.screenshot
    if config.crawler.include_pdf and getattr(result, "pdf", None):
        from .storage import to_jsonable

        artifacts["pdf_base64"] = to_jsonable(result.pdf)
    if config.crawler.include_mhtml and getattr(result, "mhtml", None):
        artifacts["mhtml"] = result.mhtml
    return artifacts


def _error_output(
    *,
    source_url: str,
    crawl_status: CrawlStatus,
    error_message: str,
    http_status: int | None = None,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "source_url": source_url,
        "final_url": source_url,
        "http_status": http_status,
        "crawl_status": crawl_status.value,
        "page_metadata": {},
        "main_content": {
            "title": None,
            "headings": [],
            "text": "",
            "tables": [],
        },
        "extracted_entities": [],
        "relevant_internal_links": [],
        "useful_api_responses": [],
        "extraction_method": "none",
        "warnings": warnings or [],
        "errors": [error_message],
        "crawl_timestamp": datetime.now(timezone.utc).isoformat(),
    }


@dataclass(slots=True)
class _HttpCrawlResult:
    """CrawlResult-compatible object returned by HttpFallbackCrawler (zero Playwright)."""

    url: str
    redirected_url: str
    status_code: int | None
    redirected_status_code: int | None
    html: str
    success: bool
    error_message: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    network_requests: list[dict[str, Any]] = field(default_factory=list)
    etag: str | None = None
    last_modified: str | None = None
    not_modified: bool = False


class HttpFallbackCrawler:
    """Lightweight SSRF-safe async HTTP crawler used when Crawl4AI/Playwright is not installed.

    Reuses the full deterministic extraction pipeline (JSON-LD, Microdata, OpenGraph,
    __NEXT_DATA__, inline RSC Flight payloads, HTML cards, tables, main prose, and
    independent HTTP/soft-404/auth validation).
    """

    def __init__(
        self,
        *,
        user_agent: str = "WebDataExtractorBot/1.0",
        timeout_s: float = 30.0,
        allow_private_networks: bool = False,
        resolve_dns: bool | None = None,
        max_bytes: int = 5_000_000,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.user_agent = user_agent
        self.timeout_s = timeout_s
        self.allow_private_networks = allow_private_networks
        self.resolve_dns = (not allow_private_networks) if resolve_dns is None else resolve_dns
        self.max_bytes = max_bytes
        self._transport = transport
        self._client: httpx.AsyncClient | None = None

    async def start(self) -> None:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=self.timeout_s,
                follow_redirects=False,
                transport=self._transport,
                headers={
                    "User-Agent": self.user_agent,
                    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                    "Accept-Language": "en-US,en;q=0.9",
                },
            )

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def __aenter__(self) -> HttpFallbackCrawler:
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.close()

    async def arun(
        self,
        url: str,
        config: Any = None,
        *,
        etag: str | None = None,
        last_modified: str | None = None,
    ) -> _HttpCrawlResult:
        if self._client is None:
            await self.start()
        assert self._client is not None

        current = validate_url(
            url,
            allow_private_networks=self.allow_private_networks,
            resolve_dns=self.resolve_dns,
        )
        first_status: int | None = None
        final_status: int | None = None
        extra_headers: dict[str, str] = {}
        if etag:
            extra_headers["If-None-Match"] = etag
        if last_modified:
            extra_headers["If-Modified-Since"] = last_modified

        for _ in range(6):
            resp = await self._client.get(current, follow_redirects=False, headers=extra_headers or None)
            if first_status is None:
                first_status = resp.status_code
            final_status = resp.status_code

            if resp.status_code == 304:
                return _HttpCrawlResult(
                    url=url,
                    redirected_url=current,
                    status_code=304,
                    redirected_status_code=None,
                    html="",
                    success=True,
                    etag=resp.headers.get("etag") or etag,
                    last_modified=resp.headers.get("last-modified") or last_modified,
                    not_modified=True,
                )

            if resp.status_code in (301, 302, 303, 307, 308):
                location = resp.headers.get("location")
                if not location:
                    break
                next_url = urljoin(current, location)
                current = validate_url(
                    next_url,
                    allow_private_networks=self.allow_private_networks,
                    resolve_dns=self.resolve_dns,
                )
                extra_headers = {}
                continue

            raw_bytes = resp.content[: self.max_bytes]
            encoding = resp.encoding or "utf-8"
            html = raw_bytes.decode(encoding, errors="replace")
            return _HttpCrawlResult(
                url=url,
                redirected_url=current,
                status_code=first_status,
                redirected_status_code=final_status if current != url else None,
                html=html,
                success=200 <= resp.status_code < 400,
                error_message=None if resp.status_code < 400 else f"HTTP {resp.status_code}",
                etag=resp.headers.get("etag"),
                last_modified=resp.headers.get("last-modified"),
            )

        return _HttpCrawlResult(
            url=url,
            redirected_url=current,
            status_code=first_status,
            redirected_status_code=final_status,
            html="",
            success=False,
            error_message="Too many redirects.",
        )


_CSR_FRAMEWORK_MARKERS = (
    "/_next/static",
    'id="__next"',
    "id='__next'",
    'id="root"',
    "id='root'",
    'id="app"',
    "id='app'",
    "data-reactroot",
    "ng-version",
    "__nuxt__",
    "__sveltekit",
    'type="module"',
)
_CSR_LOADING_HINTS = (
    "loading",
    "enable javascript",
    "you need to enable javascript",
    "please wait",
    "initializing",
)
_INLINE_API_PATH_RE = re.compile(r"""["'](/api/[a-zA-Z0-9_/\-?=&%]+)["']""")


def looks_like_csr_shell(html: str) -> bool:
    """Detect whether an HTTP-200 HTML response is a client-side rendered (CSR) JS shell
    that needs headless browser execution (or public API probing) to obtain real content.
    """
    if not html or len(html) < 20:
        return True

    low = html.lower()
    # If inline JSON-LD or substantial __NEXT_DATA__ is already present, HTTP extraction suffices.
    if 'type="application/ld+json"' in low or "type='application/ld+json'" in low:
        return False
    next_idx = low.find('id="__next_data__"')
    if next_idx != -1:
        end_idx = low.find("</script>", next_idx)
        if end_idx != -1 and (end_idx - next_idx) > 450:
            return False

    has_js_markers = any(marker in low for marker in _CSR_FRAMEWORK_MARKERS) or "<script" in low
    if not has_js_markers:
        return False

    # Strip boilerplate & script/style tags to measure actual visible main text
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "lxml")
    for tag in soup.find_all(["script", "style", "noscript", "svg", "header", "nav", "footer"]):
        tag.decompose()
    main_el = soup.find("main") or soup.find("article") or soup.body or soup
    visible_text = " ".join(main_el.get_text(" ", strip=True).split())
    vis_len = len(visible_text)

    # Check if tables have real rows (pricing/catalog tables without prose are valid SSR)
    if main_el.find("table") and len(main_el.find_all("td")) >= 4:
        return False

    if vis_len < 120:
        return True
    if vis_len < 320 and any(hint in visible_text.lower() for hint in _CSR_LOADING_HINTS):
        return True
    return False


class HybridUniversalCrawler:
    """Two-tier universal crawler:
      - Tier 1: Fast SSRF-safe HTTP crawler (handles static/SSR/JSON-LD/__NEXT_DATA__ & 304 ETag).
      - Tier 2a: Lazy shared Crawl4AI/Playwright headless Chromium for JS CSR/SPA pages (universal).
      - Tier 2b: Same-origin public JSON API probe fallback when Playwright/Crawl4AI is unavailable.
    """

    def __init__(
        self,
        *,
        user_agent: str = "WebDataExtractorBot/1.0",
        timeout_s: float = 30.0,
        allow_private_networks: bool = False,
        resolve_dns: bool | None = None,
        max_bytes: int = 5_000_000,
        enable_browser: bool = True,
        enable_api_probe_fallback: bool = True,
        headless: bool = True,
        transport: httpx.AsyncBaseTransport | None = None,
        browser_crawler: Any | None = None,
    ) -> None:
        self.user_agent = user_agent
        self.timeout_s = timeout_s
        self.allow_private_networks = allow_private_networks
        self.resolve_dns = (not allow_private_networks) if resolve_dns is None else resolve_dns
        self.max_bytes = max_bytes
        self.enable_browser = enable_browser
        self.enable_api_probe_fallback = enable_api_probe_fallback
        self.headless = headless

        self._http = HttpFallbackCrawler(
            user_agent=user_agent,
            timeout_s=timeout_s,
            allow_private_networks=allow_private_networks,
            resolve_dns=self.resolve_dns,
            max_bytes=max_bytes,
            transport=transport,
        )
        self._browser: Any | None = browser_crawler
        self._owns_browser: bool = browser_crawler is None
        self._browser_lock = asyncio.Lock()
        self._browser_failed_permanently: bool = False

        # Counters for observability/testing
        self.http_fetches: int = 0
        self.browser_escalations: int = 0
        self.api_probe_hits: int = 0

    @property
    def _client(self) -> httpx.AsyncClient | None:
        return self._http._client

    async def start(self) -> None:
        await self._http.start()

    async def close(self) -> None:
        await self._http.close()
        if self._owns_browser and self._browser is not None:
            try:
                await self._browser.close()
            except Exception:
                pass
            self._browser = None

    async def __aenter__(self) -> HybridUniversalCrawler:
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.close()

    async def _get_or_start_browser(self) -> Any | None:
        if not self.enable_browser or self._browser_failed_permanently:
            return None
        if self._browser is not None:
            return self._browser
        async with self._browser_lock:
            if self._browser is not None:
                return self._browser
            try:
                import os

                os.environ.setdefault("CRAWL4_AI_BASE_DIRECTORY", "/tmp/cortex-crawl4ai")
                from crawl4ai import AsyncWebCrawler, BrowserConfig

                browser = AsyncWebCrawler(
                    config=BrowserConfig(
                        headless=self.headless,
                        verbose=False,
                        extra_args=["--disable-dev-shm-usage", "--no-sandbox"],
                    )
                )
                await browser.start()
                self._browser = browser
                self._owns_browser = True
                logger.info("HybridUniversalCrawler lazily started headless Crawl4AI Chromium browser.")
                return self._browser
            except Exception as exc:
                self._browser_failed_permanently = True
                logger.warning(
                    "Headless browser unavailable (%s: %s); falling back to HTTP + public JSON API probe.",
                    type(exc).__name__,
                    exc,
                )
                return None

    async def _run_browser_crawl(self, url: str) -> Any | None:
        browser = await self._get_or_start_browser()
        if browser is None:
            return None

        run_cfg: Any = None
        try:
            from crawl4ai import CacheMode, CrawlerRunConfig

            run_cfg = CrawlerRunConfig(
                cache_mode=CacheMode.BYPASS,
                wait_until="networkidle",
                page_timeout=int(self.timeout_s * 1000),
                wait_for=CONTENT_READY_JS,
                wait_for_timeout=15000,
                delay_before_return_html=1.5,
                scan_full_page=True,
                scroll_delay=0.25,
                max_scroll_steps=4,
                capture_network_requests=True,
                verbose=False,
            )
        except ImportError:
            run_cfg = None

        self.browser_escalations += 1
        try:
            return await browser.arun(url=url, config=run_cfg)
        except Exception as exc:
            # Retry once with relaxed domcontentloaded wait condition on timeout
            if run_cfg is not None and "timeout" in str(exc).lower():
                try:
                    from crawl4ai import CacheMode, CrawlerRunConfig

                    relaxed_cfg = CrawlerRunConfig(
                        cache_mode=CacheMode.BYPASS,
                        wait_until="domcontentloaded",
                        page_timeout=int(self.timeout_s * 1000),
                        delay_before_return_html=2.0,
                        scan_full_page=True,
                        capture_network_requests=True,
                        verbose=False,
                    )
                    return await browser.arun(url=url, config=relaxed_cfg)
                except Exception as retry_exc:
                    logger.warning("Browser crawl retry failed for %s: %s", url, retry_exc)
                    return None
            logger.warning("Browser crawl failed for %s: %s", url, exc)
            return None

    async def _probe_public_json_apis(self, page_url: str, html: str) -> list[dict[str, Any]]:
        """Tier 2b: When a CSR shell is detected and no browser is available, safely probe
        same-origin public JSON API endpoints (e.g. /api/courses, /api/courses/<id>).
        """
        if not self.enable_api_probe_fallback or self._http._client is None:
            return []

        parsed = urlparse(page_url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        path = (parsed.path or "/").rstrip("/")
        query = parsed.query

        candidates: list[str] = []
        if path and path != "/" and not path.startswith("/api/"):
            if query:
                candidates.append(f"{origin}/api{path}?{query}")
            candidates.append(f"{origin}/api{path}")
            candidates.append(f"{origin}/api/v1{path}")

        # Also inspect inline HTML/scripts for explicit same-origin /api/... paths
        for match in _INLINE_API_PATH_RE.findall(html or ""):
            if not any(bad in match.lower() for bad in ("/auth", "/login", "/logout", "/session", "/token", "/csrf")):
                candidates.append(f"{origin}{match}")

        # Deduplicate while keeping order, strictly capped to 3 probes per page
        unique_candidates: list[str] = []
        seen: set[str] = set()
        for cand in candidates:
            if cand not in seen:
                seen.add(cand)
                unique_candidates.append(cand)
            if len(unique_candidates) >= 3:
                break

        events: list[dict[str, Any]] = []
        for api_url in unique_candidates:
            try:
                safe_api = validate_url(
                    api_url,
                    allow_private_networks=self.allow_private_networks,
                    resolve_dns=self.resolve_dns,
                )
            except URLValidationError:
                continue

            try:
                resp = await self._http._client.get(
                    safe_api,
                    follow_redirects=False,
                    timeout=min(10.0, self.timeout_s),
                    headers={"Accept": "application/json, text/plain, */*"},
                )
            except Exception:
                continue

            if resp.status_code != 200:
                continue
            ct = (resp.headers.get("content-type") or "").lower()
            body_text = resp.content[: min(self.max_bytes, 2_000_000)].decode(
                resp.encoding or "utf-8", errors="replace"
            ).strip()
            if not body_text:
                continue
            if "json" not in ct and not body_text.startswith(("{", "[")):
                continue

            self.api_probe_hits += 1
            events.append(
                {
                    "event_type": "request",
                    "url": safe_api,
                    "method": "GET",
                    "resource_type": "fetch",
                }
            )
            events.append(
                {
                    "event_type": "response",
                    "url": safe_api,
                    "status": resp.status_code,
                    "headers": {"content-type": resp.headers.get("content-type") or "application/json"},
                    "body": body_text,
                    "resource_type": "fetch",
                }
            )
            # Stop after the first rich JSON payload for the exact page path
            if len(body_text) >= 120:
                break

        return events

    async def arun(
        self,
        url: str,
        config: Any = None,
        *,
        etag: str | None = None,
        last_modified: str | None = None,
    ) -> Any:
        # Tier 1: Fast SSRF-safe HTTP fetch (with conditional ETag / Last-Modified)
        self.http_fetches += 1
        http_res = await self._http.arun(url, config, etag=etag, last_modified=last_modified)

        # Never escalate 304 Not Modified or explicit HTTP error statuses (4xx/5xx)
        if getattr(http_res, "not_modified", False) or not getattr(http_res, "success", False):
            return http_res
        status_code = getattr(http_res, "redirected_status_code", None) or getattr(http_res, "status_code", None)
        if status_code is None or status_code >= 400:
            return http_res

        html = getattr(http_res, "html", "") or ""
        if not looks_like_csr_shell(html):
            return http_res

        # Tier 2a: Escalate to universal headless browser (Crawl4AI/Playwright) when available
        target_url = getattr(http_res, "redirected_url", None) or url
        browser_res = await self._run_browser_crawl(target_url)
        if browser_res is not None and getattr(browser_res, "success", False):
            # Preserve ETag/Last-Modified from Tier 1 HTTP headers for incremental refresh
            if not getattr(browser_res, "etag", None) and getattr(http_res, "etag", None):
                try:
                    setattr(browser_res, "etag", http_res.etag)
                except Exception:
                    pass
            if not getattr(browser_res, "last_modified", None) and getattr(http_res, "last_modified", None):
                try:
                    setattr(browser_res, "last_modified", http_res.last_modified)
                except Exception:
                    pass
            return browser_res

        # Tier 2b: Lightweight public JSON API fallback when headless browser is unavailable
        probed_events = await self._probe_public_json_apis(target_url, html)
        if probed_events:
            http_res.network_requests = list(http_res.network_requests or []) + probed_events
        return http_res


class WebCrawlerPipeline:
    """End-to-end async Crawl4AI crawling and deterministic-first data extraction pipeline."""

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or PipelineConfig()
        self.robots = RobotsManager(
            user_agent=self.config.crawler.user_agent,
            timeout_s=self.config.crawler.robots_timeout_s,
            allow_private_networks=self.config.crawler.allow_private_networks,
        )
        self.rate_limiter = RateLimiter(default_delay_s=self.config.crawler.rate_limit_delay_s)

    def _make_run_config(self, *, wait_until: str, use_wait_for: bool) -> Any:
        try:
            from crawl4ai import CacheMode, CrawlerRunConfig
        except ImportError:
            return None

        c = self.config.crawler
        return CrawlerRunConfig(
            cache_mode=CacheMode.BYPASS if c.bypass_cache else CacheMode.ENABLED,
            wait_until=wait_until,
            page_timeout=c.page_timeout_ms,
            wait_for=CONTENT_READY_JS if (use_wait_for and c.wait_for_content) else None,
            wait_for_timeout=c.wait_for_timeout_ms if (use_wait_for and c.wait_for_content) else None,
            delay_before_return_html=c.delay_before_return_s,
            scan_full_page=c.scan_full_page,
            scroll_delay=c.scroll_delay_s,
            max_scroll_steps=c.max_scroll_steps,
            capture_network_requests=c.capture_network_requests,
            capture_console_messages=c.capture_network_requests,
            screenshot=c.include_screenshot,
            pdf=c.include_pdf,
            capture_mhtml=c.include_mhtml,
            verbose=False,
        )

    async def _crawl_single_with_retries(
        self,
        crawler: Any,
        url: str,
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Crawl one validated URL with exponential backoff retries on transient failures."""
        c = self.config.crawler

        if c.respect_robots_txt:
            allowed, robots_delay = await self.robots.is_allowed(url)
            if not allowed:
                logger.warning("Blocked by robots.txt: %s", url)
                return (
                    _error_output(
                        source_url=url,
                        crawl_status=CrawlStatus.BLOCKED_BY_ROBOTS,
                        error_message=f"Crawling disallowed by robots.txt for {url}.",
                    ),
                    None,
                )
        else:
            robots_delay = 0.0

        last_processed: dict[str, Any] | None = None
        last_raw: dict[str, Any] | None = None
        wait_until = c.wait_until
        use_wait_for = c.wait_for_content

        for attempt in range(c.max_retries + 1):
            await self.rate_limiter.wait_for_host(url, min_delay_s=robots_delay)
            run_cfg = self._make_run_config(wait_until=wait_until, use_wait_for=use_wait_for)
            logger.info("Crawling %s (attempt %d/%d, wait_until=%s)", url, attempt + 1, c.max_retries + 1, wait_until)

            try:
                raw_result = await crawler.arun(url=url, config=run_cfg)
            except Exception as exc:
                err_str = str(exc)
                logger.warning("Crawl exception for %s on attempt %d: %s", url, attempt + 1, err_str)
                last_processed = _error_output(
                    source_url=url,
                    crawl_status=CrawlStatus.NETWORK_ERROR,
                    error_message=f"Browser crawl error: {err_str}",
                )
                # If wait_until or wait_for timed out, relax wait_until while keeping content readiness where possible
                if "wait condition" in err_str.lower():
                    use_wait_for = False
                elif "timeout" in err_str.lower():
                    wait_until = "domcontentloaded"
                if attempt < c.max_retries:
                    backoff = min(c.backoff_max_s, c.backoff_base_s * (2**attempt)) + random.uniform(0.0, 0.3)
                    await asyncio.sleep(backoff)
                    continue
                return last_processed, last_raw

            if self.config.raw_output_path is not None:
                last_raw = serialize_raw_crawl_result(raw_result)

            final_url = getattr(raw_result, "redirected_url", None) or getattr(raw_result, "url", None) or url

            # Revalidate redirect destination against SSRF / DNS rebinding before reading any content
            if final_url and final_url != url:
                try:
                    validate_url(final_url, allow_private_networks=c.allow_private_networks)
                except URLValidationError as exc:
                    logger.warning("Blocked unsafe redirect from %s to %s: %s", url, final_url, exc)
                    return (
                        _error_output(
                            source_url=url,
                            crawl_status=CrawlStatus.VALIDATION_ERROR,
                            error_message=f"Blocked unsafe redirect destination: {exc}",
                        ),
                        None,
                    )

            status_code = getattr(raw_result, "status_code", None)
            redirected_status = getattr(raw_result, "redirected_status_code", None)
            html = getattr(raw_result, "html", None) or ""
            extra_warnings: list[str] = []
            if len(html) > c.max_html_chars:
                html = html[: c.max_html_chars]
                extra_warnings.append(
                    f"HTML response truncated to {c.max_html_chars} characters for safety."
                )
            metadata = getattr(raw_result, "metadata", None) or {}
            network_requests = getattr(raw_result, "network_requests", None) or []
            crawl4ai_success = getattr(raw_result, "success", None)
            error_message = getattr(raw_result, "error_message", None) or ""
            debug_artifacts = _build_debug_artifacts(raw_result, self.config)

            processed = await extract_page_data(
                source_url=url,
                final_url=final_url,
                status_code=status_code,
                redirected_status_code=redirected_status,
                crawl4ai_success=crawl4ai_success,
                error_message=error_message or None,
                html=html,
                crawl4ai_metadata=metadata,
                network_requests=network_requests,
                config=self.config,
                debug_artifacts=debug_artifacts or None,
            )
            if extra_warnings:
                processed["warnings"] = list(dict.fromkeys((processed.get("warnings") or []) + extra_warnings))
            last_processed = processed

            status_enum = CrawlStatus(processed["crawl_status"])
            retryable = status_enum in (CrawlStatus.NETWORK_ERROR, CrawlStatus.EMPTY_PAGE) or (
                status_enum == CrawlStatus.HTTP_ERROR
                and processed.get("http_status") in (408, 425, 429, 500, 502, 503, 504)
            )
            if not retryable or attempt >= c.max_retries:
                return processed, last_raw

            # On retry after empty page or timeout, keep content readiness enabled and wait on domcontentloaded
            if status_enum == CrawlStatus.EMPTY_PAGE:
                wait_until = "load"
                use_wait_for = True
            elif "timeout" in error_message.lower():
                wait_until = "domcontentloaded"
                use_wait_for = True

            backoff = min(c.backoff_max_s, c.backoff_base_s * (2**attempt)) + random.uniform(0.0, 0.3)
            logger.info("Retrying %s in %.2fs (status=%s)", url, backoff, status_enum.value)
            await asyncio.sleep(backoff)

        assert last_processed is not None
        return last_processed, last_raw

    async def crawl(
        self,
        raw_url: str,
        *,
        crawler: Any | None = None,
    ) -> tuple[dict[str, Any], Any | None]:
        """Validate URL and execute single-page or deep BFS crawl.

        When `crawler` is supplied (e.g., a lifespan-managed shared AsyncWebCrawler),
        it is reused directly without launching a new browser instance.
        """
        try:
            validated_url = validate_url(
                raw_url,
                allow_private_networks=self.config.crawler.allow_private_networks,
            )
        except URLValidationError as exc:
            return (
                _error_output(
                    source_url=raw_url,
                    crawl_status=CrawlStatus.VALIDATION_ERROR,
                    error_message=str(exc),
                ),
                None,
            )

        c = self.config.crawler
        is_deep = c.max_depth > 0 or c.max_pages > 1 or c.discover_sitemap

        # Fast-fail single-page robots.txt blocks without launching a browser
        if not is_deep and c.respect_robots_txt:
            allowed, _ = await self.robots.is_allowed(validated_url)
            if not allowed:
                logger.warning("Blocked by robots.txt: %s", validated_url)
                return (
                    _error_output(
                        source_url=validated_url,
                        crawl_status=CrawlStatus.BLOCKED_BY_ROBOTS,
                        error_message=f"Crawling disallowed by robots.txt for {validated_url}.",
                    ),
                    None,
                )

        if crawler is not None:
            return await self._execute_with_crawler(crawler, validated_url, is_deep=is_deep)

        try:
            from crawl4ai import AsyncWebCrawler, BrowserConfig

            browser_cfg = BrowserConfig(
                headless=self.config.crawler.headless,
                user_agent=self.config.crawler.user_agent,
                verbose=False,
            )
            async with AsyncWebCrawler(config=browser_cfg) as managed_crawler:
                return await self._execute_with_crawler(managed_crawler, validated_url, is_deep=is_deep)
        except ImportError:
            async with HttpFallbackCrawler(
                user_agent=self.config.crawler.user_agent,
                timeout_s=max(5.0, self.config.crawler.page_timeout_ms / 1000.0),
                allow_private_networks=self.config.crawler.allow_private_networks,
                max_bytes=self.config.crawler.max_html_chars,
            ) as http_crawler:
                return await self._execute_with_crawler(http_crawler, validated_url, is_deep=is_deep)

    async def _execute_with_crawler(
        self,
        crawler: Any,
        validated_url: str,
        *,
        is_deep: bool,
    ) -> tuple[dict[str, Any], Any | None]:
        c = self.config.crawler
        if not is_deep:
            return await self._crawl_single_with_retries(crawler, validated_url)

        # Deep BFS crawl with canonical URL deduplication and loop prevention
        queue: deque[tuple[str, int]] = deque([(validated_url, 0)])
        visited: set[str] = set()
        queued: set[str] = {canonicalize_url(validated_url) or validated_url}

        if c.discover_sitemap:
            sm_urls = await discover_sitemap_urls(
                validated_url,
                robots_manager=self.robots,
                timeout_s=c.sitemap_timeout_s,
                max_urls=max(c.max_pages * 3, 15),
                user_agent=c.user_agent,
                allow_private_networks=c.allow_private_networks,
            )
            for sm_url in sm_urls:
                if sm_url not in queued:
                    queued.add(sm_url)
                    queue.append((sm_url, 1))

        pages: list[dict[str, Any]] = []
        raw_pages: list[dict[str, Any]] = []
        all_entities: list[dict[str, Any]] = []
        all_warnings: list[str] = []
        all_errors: list[str] = []

        while queue and len(pages) < c.max_pages:
            current_url, depth = queue.popleft()
            canon = canonicalize_url(current_url) or current_url
            if canon in visited:
                continue
            visited.add(canon)

            # SSRF-validate discovered URLs before fetching
            try:
                safe_url = validate_url(
                    current_url,
                    allow_private_networks=c.allow_private_networks,
                )
            except URLValidationError as exc:
                all_warnings.append(f"Skipped unsafe discovered URL {current_url}: {exc}")
                continue

            page_data, raw_data = await self._crawl_single_with_retries(crawler, safe_url)
            pages.append(page_data)
            if raw_data is not None:
                raw_pages.append(raw_data)

            # Also mark final redirected URL as visited to prevent redirect loops
            final_canon = canonicalize_url(page_data.get("final_url") or safe_url)
            if final_canon:
                visited.add(final_canon)

            all_entities.extend(page_data.get("extracted_entities") or [])
            all_warnings.extend(page_data.get("warnings") or [])
            all_errors.extend(page_data.get("errors") or [])

            if depth < c.max_depth and len(pages) < c.max_pages:
                for link in page_data.get("relevant_internal_links") or []:
                    link_url = link.get("url")
                    if not link_url:
                        continue
                    if c.same_domain_only and not is_same_domain(link_url, validated_url):
                        continue
                    link_canon = canonicalize_url(link_url)
                    if link_canon and link_canon not in visited and link_canon not in queued:
                        queued.add(link_canon)
                        queue.append((link_canon, depth + 1))

        succeeded = [
            p for p in pages if p.get("crawl_status") in (CrawlStatus.SUCCESS.value, CrawlStatus.PARTIAL_SUCCESS.value)
        ]
        if not pages:
            overall_status = CrawlStatus.NETWORK_ERROR.value
        elif len(succeeded) == len(pages):
            overall_status = CrawlStatus.SUCCESS.value
        elif succeeded:
            overall_status = CrawlStatus.PARTIAL_SUCCESS.value
        else:
            overall_status = pages[0].get("crawl_status", CrawlStatus.HTTP_ERROR.value)

        dedup_entities = deduplicate_and_merge_entities(all_entities, base_url=validated_url)
        root_page = pages[0] if pages else {}

        combined_output: dict[str, Any] = {
            "source_url": validated_url,
            "final_url": root_page.get("final_url", validated_url),
            "http_status": root_page.get("http_status"),
            "crawl_status": overall_status,
            "page_metadata": root_page.get("page_metadata", {}),
            "main_content": root_page.get("main_content", {}),
            "extracted_entities": dedup_entities,
            "relevant_internal_links": root_page.get("relevant_internal_links", []),
            "useful_api_responses": root_page.get("useful_api_responses", []),
            "extraction_method": root_page.get("extraction_method", "deterministic"),
            "pages_crawled": len(pages),
            "pages": pages,
            "warnings": list(dict.fromkeys(all_warnings)),
            "errors": list(dict.fromkeys(all_errors)),
            "crawl_timestamp": datetime.now(timezone.utc).isoformat(),
        }
        return combined_output, (raw_pages if raw_pages else None)
