"""
engine.py: the crawl itself. Config, browser, page queue, and the final result.

RECEIVES
  CrawlConfig:
    domain                "https://shop.example"  (required)
    search_query          text to search; None = crawl mode (sitemap / links)
    limit                 keep only the top N results
    fetch_details         also open each result's own page (default True)
    require_verification  owner token must be at /.well-known/cortex-verification.txt
    verification_token    that token
    concurrency, delay_seconds, max_pages, max_depth, url_pattern, page_timeout_ms
    memory_path           remembered search URLs file (None = off)
    headless, channel ("chrome" = installed Chrome), user_agent

SENDS (to the site, through a real browser)
  - GET /.well-known/cortex-verification.txt   (only if require_verification)
  - GET /robots.txt, and /sitemap.xml in crawl mode
  - the homepage or a remembered results URL, then the site's own search (typed into its box)
  - each result's page: first with JavaScript off (HTML only); if that HTML has no data,
    again in the full browser
  Blocked, never downloaded: images, fonts, media, and ads/analytics/video hosts.
  Every page visit waits delay_seconds (shared by all workers); robots.txt is obeyed.

RETURNS (Crawler.crawl / run_crawl)
  {
    "query":      the search query (None in crawl mode),
    "search_url": the results page URL the search ended on,
    "items": [{
        "url":        the result's own page,
        "source":     "json" | "embedded_json" | "jsonld" | "dom"   ("page" in crawl mode),
        "source_url": the response / page the result was found in,
        "result":     the result exactly as the search page had it (None in crawl mode),
        "detail":     {url, title, json, embedded, jsonld, meta, variants, options, text}
                      (see extract.py), or None if not fetched / failed
    }],
    "stats":    {pages_visited, items, with_detail, remembered_search_url, errors[(url, reason)]},
    "warnings": [human-readable problems]
  }
"""

import asyncio
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Optional
from urllib.parse import urldefrag, urljoin, urlparse
from urllib.robotparser import RobotFileParser

from playwright.async_api import TimeoutError as PWTimeout
from playwright.async_api import async_playwright

from .extract import (MAX_JSON_BYTES, collect_detail, dedupe, find_items, item_key, make_item,
                      normalize_url, read_embedded, relevant_json)
from .search import (DEFAULT_MEMORY, SEARCH_CONTROL, SEARCH_INPUT, SearchMemory,
                     collect_search_results, discover_detail_template, search_page,
                     wait_for_results)


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------

DEFAULT_UA = "CortexBot/1.0 (+https://your-cortex-site/bot)"


@dataclass
class CrawlConfig:
    domain: str                                   # "https://example.com"
    verification_token: Optional[str] = None      # owner-proof, see verify_domain()
    require_verification: bool = True
    user_agent: str = DEFAULT_UA
    max_pages: int = 200
    max_depth: int = 2                            # link depth when no sitemap exists
    concurrency: int = 3                          # pages open in parallel
    delay_seconds: float = 1.0                    # global delay between page visits
    page_timeout_ms: int = 20000
    url_pattern: Optional[str] = None             # regex, only visit matching URLs
    search_query: Optional[str] = None            # search the site and return its results
    fetch_details: bool = True                    # search mode: also open each result's own page
    limit: Optional[int] = None                   # search mode: keep only the top N results
    memory_path: Optional[str] = DEFAULT_MEMORY   # remembered search URLs per site (None = off)
    headless: bool = True
    channel: Optional[str] = None                 # "chrome" = use installed Chrome, no browser download


BLOCKED_RESOURCES = {"image", "font", "media"}
SKIP_EXTENSIONS = (
    ".jpg", ".jpeg", ".png", ".gif", ".webp", ".svg", ".pdf", ".zip",
    ".css", ".js", ".ico", ".mp4", ".mp3", ".woff", ".woff2",
)
# Third-party video/ads/analytics traffic never carries item data, but keeps the
# network busy so "networkidle" waits run to their timeout. Block it.
BLOCKED_HOSTS = (
    "youtube.com", "youtube-nocookie.com", "ytimg.com", "googlevideo.com",
    "google-analytics.com", "googletagmanager.com", "doubleclick.net",
    "googlesyndication.com", "jnn-pa.googleapis.com", "facebook.net", "hotjar.com",
)
RATE_LIMIT_MSG = "HTTP 429 rate limited by the site: lower --concurrency and/or raise --delay"


class RateLimiter:
    """Global delay between page visits, shared by all workers."""

    def __init__(self, delay: float):
        self.delay = delay
        self._lock = asyncio.Lock()
        self._last = 0.0

    async def wait(self):
        async with self._lock:
            gap = self.delay - (time.monotonic() - self._last)
            if gap > 0:
                await asyncio.sleep(gap)
            self._last = time.monotonic()


def same_host(url: str, domain: str) -> bool:
    return urlparse(url).netloc.lower() == urlparse(domain).netloc.lower()


# --------------------------------------------------------------------------
# Domain verification, robots.txt, sitemaps
# --------------------------------------------------------------------------

async def verify_domain(ctx, cfg: CrawlConfig) -> bool:
    """Owner proves control by publishing the token at <domain>/.well-known/cortex-verification.txt"""
    if not cfg.verification_token:
        return False
    url = urljoin(cfg.domain, "/.well-known/cortex-verification.txt")
    try:
        resp = await ctx.request.get(url, timeout=10000)
        return resp.ok and cfg.verification_token in (await resp.text())
    except Exception:
        return False


async def load_robots(ctx, cfg: CrawlConfig) -> Optional[RobotFileParser]:
    """
    Fetch robots.txt with the crawler's own user agent. (urllib's RobotFileParser.read()
    sends "Python-urllib", which many sites refuse, and it then treats a 401/403 as
    "everything disallowed".) Like Google, a missing/unreadable robots.txt means no rules.
    """
    url = urljoin(cfg.domain, "/robots.txt")
    try:
        resp = await ctx.request.get(url, timeout=10000)
        if resp.status != 200:
            return None
        text = await resp.text()
    except Exception:
        return None
    rp = RobotFileParser()
    rp.set_url(url)
    rp.parse(text.splitlines())
    return rp


def allowed(rp: Optional[RobotFileParser], cfg: CrawlConfig, url: str) -> bool:
    return True if rp is None else rp.can_fetch(cfg.user_agent, url)


def parse_sitemap(xml_text: str):
    root = ET.fromstring(xml_text)
    kind = root.tag.split("}")[-1]  # "urlset" or "sitemapindex"
    locs = [e.text.strip() for e in root.iter() if e.tag.split("}")[-1] == "loc" and e.text]
    return kind, locs


async def discover_from_sitemaps(ctx, cfg: CrawlConfig, rp) -> list:
    roots = list(rp.site_maps() or []) if rp else []
    if not roots:
        roots = [urljoin(cfg.domain, "/sitemap.xml")]

    pages, seen, queue = [], set(), list(roots)
    while queue and len(seen) < 30 and len(pages) < cfg.max_pages:
        sm = queue.pop(0)
        if sm in seen:
            continue
        seen.add(sm)
        try:
            resp = await ctx.request.get(sm, timeout=15000)
            if not resp.ok:
                continue
            kind, locs = parse_sitemap(await resp.text())
        except Exception:
            continue  # missing, gzipped or malformed sitemap
        if kind == "sitemapindex":
            queue.extend(locs)
        else:
            pages.extend(locs)
    return pages


# --------------------------------------------------------------------------
# Crawl state
# --------------------------------------------------------------------------

class CrawlState:
    def __init__(self, cfg: CrawlConfig, rp, limiter: RateLimiter):
        self.cfg, self.rp, self.limiter = cfg, rp, limiter
        self.queue: asyncio.Queue = asyncio.Queue()
        self.visited: set = set()
        self.pages_done = 0
        self.items: dict = {}      # key -> item
        self.pending: dict = {}    # detail page url -> item key
        self.search_url: Optional[str] = None
        self.errors: list = []
        self.ctx_static = None             # browser context with JavaScript off
        self.memory: Optional[SearchMemory] = None
        self.direct_url: Optional[str] = None      # remembered results URL being tried
        self.direct_source: Optional[str] = None
        # Once a typed search starts, only responses to requests sent after that point are
        # kept; homepage calls still in flight would otherwise mix into the results.
        self.search_filters: dict = {}             # page -> set of requests
        # do detail pages carry their data in the HTML? None = not known yet (try it),
        # True = yes, False = no (go straight to the full browser)
        self.static_details: Optional[bool] = None

    def arm_search_filter(self, page):
        self.search_filters[page] = set()

    def reject_reason(self, url: str) -> Optional[str]:
        cfg = self.cfg
        if url in self.visited:
            return "already queued"
        if len(self.visited) >= cfg.max_pages:
            return f"--max-pages {cfg.max_pages} reached"
        if not url.startswith(("http://", "https://")):
            return "not an http(s) URL"
        if not same_host(url, cfg.domain):
            return "different host"
        if url.lower().endswith(SKIP_EXTENSIONS):
            return "file, not a page"
        if cfg.url_pattern and not re.search(cfg.url_pattern, url):
            return "doesn't match --pattern"
        if not allowed(self.rp, cfg, url):
            return "disallowed by robots.txt"
        return None

    def enqueue(self, url: str, depth: int) -> Optional[str]:
        """
        Queue a page. Returns None when queued, otherwise the reason it was skipped.
        The page is visited at its exact URL (a stripped trailing "/" can cost a redirect
        that bypasses the site's page cache); the normalized form only detects duplicates.
        """
        key = normalize_url(url)
        reason = self.reject_reason(key)
        if reason:
            return reason
        self.visited.add(key)
        self.queue.put_nowait((urldefrag(url)[0], depth))
        return None

    def add(self, item: dict) -> str:
        key = item_key(item)
        self.items.setdefault(key, item)
        return key


# --------------------------------------------------------------------------
# Search step
# --------------------------------------------------------------------------

async def typed_search(page, cfg: CrawlConfig, captured: list, state: CrawlState, url: str):
    """Homepage -> search box -> results. Returns items, or None on failure (error recorded)."""
    try:   # go as soon as a search box/button is usable
        await page.locator(f"{SEARCH_INPUT}, {SEARCH_CONTROL}").first.wait_for(timeout=8000)
        await page.wait_for_load_state("load", timeout=1500)  # usually enough for scripts to attach
    except PWTimeout:
        pass
    before_embedded = await read_embedded(page)
    captured.clear()
    state.arm_search_filter(page)

    def results_ready():
        return any(find_items(d, page.url, "json") for _, d in list(captured))

    if not await search_page(page, cfg.search_query, ready=results_ready):
        state.errors.append((url, "Search box not found"))
        return None
    items = await collect_search_results(page, captured, before_embedded)
    if not items:
        state.errors.append((page.url, "Search ran but no results were found"))
        return None
    if state.memory:
        state.memory.learn(cfg.domain, cfg.search_query, page.url, items[0]["source"])
    return items


async def finish_search(page, cfg: CrawlConfig, state: CrawlState, items: list):
    """Give URL-less results a URL (learned template), store them, queue their detail pages."""
    no_url = [i for i in items if not i["url"] and i["ids"]]
    if no_url:
        # remembered from an earlier search on this site, otherwise click one card to learn it
        found = state.memory.detail_template(cfg.domain) if state.memory else None
        if not found or not any(i["ids"].get(found[0]) for i in no_url):
            found = await discover_detail_template(page, no_url)
            if found and state.memory:
                state.memory.learn_detail(cfg.domain, *found)
        if found:
            id_key, template = found
            for i in no_url:
                if i["ids"].get(id_key):
                    i["url"] = template.replace("{id}", i["ids"][id_key])

    for i in items:
        key = state.add(i)
        if cfg.fetch_details and i["url"]:
            state.pending[normalize_url(i["url"])] = key
            state.enqueue(i["url"], cfg.max_depth)


# --------------------------------------------------------------------------
# Detail step
# --------------------------------------------------------------------------

class RateLimited(Exception):
    pass


STRUCTURED = ('script[type="application/ld+json"], script#__NEXT_DATA__, '
              'meta[property="og:title"], meta[property^="product:"]')


async def wait_for_detail(page, captured: list, item: Optional[dict], timeout: float = 6.0):
    """
    Return as soon as this item's data is available:
      - a response for this item arrived (client-rendered pages), or
      - the HTML already carries structured data (server-rendered pages: JSON-LD, og: tags), or
      - the network went idle / timeout.
    """
    idle = asyncio.ensure_future(page.wait_for_load_state("networkidle", timeout=timeout * 1000))
    idle.add_done_callback(lambda f: f.cancelled() or f.exception())
    deadline = time.monotonic() + timeout
    html_checked_at = 0.0
    try:
        while time.monotonic() < deadline and not idle.done():
            if item and relevant_json(captured, item):
                await asyncio.sleep(0.4)  # related calls usually fire in parallel
                return
            if time.monotonic() - html_checked_at > 0.25:
                html_checked_at = time.monotonic()
                if await page.locator(STRUCTURED).count():
                    # server-rendered data is there; give the page's own data calls a moment
                    await asyncio.sleep(0.3)
                    if item and item["ids"] and not relevant_json(captured, item):
                        continue   # client-rendered page whose shell has meta tags: keep waiting
                    return
            await asyncio.sleep(0.05)
    finally:
        if not idle.done():
            idle.cancel()


async def read_without_js(ctx_static, url: str, item: Optional[dict], timeout_ms: int) -> Optional[dict]:
    """
    Visit a page with JavaScript off: just the server's HTML, no scripts, so many pages can
    load in parallel without the CPU cost of running each shop's apps. Returns None when the
    HTML has no data of its own (client-rendered page) so the caller can use the full browser.
    """
    page = await ctx_static.new_page()
    try:
        resp = await page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
        if resp is not None and resp.status == 429:
            raise RateLimited()
        if resp is None or resp.status >= 400:
            return None
        detail = await collect_detail(page, [], item)
        has_data = detail["jsonld"] or detail["embedded"] or detail["meta"]
        # an app shell can carry site-wide meta tags but has (almost) no text without JS
        return detail if has_data and len(detail["text"]) > 200 else None
    except RateLimited:
        raise
    except Exception:
        return None
    finally:
        await page.close()


# --------------------------------------------------------------------------
# One page visit (search page, detail page, or crawl-mode page)
# --------------------------------------------------------------------------

async def visit(ctx, state: CrawlState, url: str, depth: int):
    cfg = state.cfg
    item_key_ = state.pending.get(normalize_url(url))
    item = state.items.get(item_key_) if item_key_ else None
    if item and state.static_details is not False:
        try:
            detail = await read_without_js(state.ctx_static, url, item, cfg.page_timeout_ms)
        except RateLimited:
            state.errors.append((url, RATE_LIMIT_MSG))
            return
        if detail:
            item["detail"] = detail
            state.static_details = True
            return
        if state.static_details is None:
            state.static_details = False   # site renders in the browser: skip this step from now on
        # this page needs JavaScript: fall through to the full browser

    page = await ctx.new_page()
    captured = []                    # [(response url, json)]

    def on_request(req):
        reqs = state.search_filters.get(page)
        if reqs is not None:
            reqs.add(req)

    async def on_response(resp):
        try:
            reqs = state.search_filters.get(page)
            if reqs is not None and resp.request not in reqs:
                return
            if (
                resp.status == 200
                and "json" in (resp.headers.get("content-type") or "")
                and int(resp.headers.get("content-length") or 0) < MAX_JSON_BYTES
            ):
                captured.append((resp.url, await resp.json()))
        except Exception:
            pass

    page.on("request", on_request)
    page.on("response", on_response)

    if item:
        # detail pages are only read, never clicked: styles aren't needed
        async def no_css(route):
            if route.request.resource_type == "stylesheet":
                await route.abort()
            else:
                await route.fallback()
        await page.route("**/*", no_css)

    try:
        resp = await page.goto(url, wait_until="domcontentloaded", timeout=cfg.page_timeout_ms)
        direct = bool(cfg.search_query and depth == 0 and state.direct_url
                      and normalize_url(url) == state.direct_url)
        if resp is not None and resp.status == 429:
            state.errors.append((url, RATE_LIMIT_MSG))
            return
        if not direct and (resp is None or resp.status >= 400):
            state.errors.append((url, f"HTTP {resp.status if resp else 'none'}"))
            return

        # ---- search ----
        if cfg.search_query and depth == 0:
            items = []
            if direct:
                # remembered results URL: no homepage, no typing
                if resp is not None and resp.status < 400:
                    items = await wait_for_results(page, captured, state.direct_source)
                if state.memory:
                    state.memory.mark(cfg.domain, bool(items))
                if not items:
                    # doesn't work on its own: go back to typing into the search box
                    captured.clear()
                    resp = await page.goto(cfg.domain, wait_until="domcontentloaded",
                                           timeout=cfg.page_timeout_ms)
                    if resp is None or resp.status >= 400:
                        state.errors.append((cfg.domain, f"HTTP {resp.status if resp else 'none'}"))
                        return
            if not items:
                items = await typed_search(page, cfg, captured, state, url)
                if items is None:
                    return
            state.search_url = page.url
            items = dedupe(items)
            if cfg.limit:
                items = items[:cfg.limit]
            await finish_search(page, cfg, state, items)
            return

        # ---- detail page of a search result ----
        if item:
            await wait_for_detail(page, captured, item)
            item["detail"] = await collect_detail(page, captured, item)
            return

        # ---- crawl mode: every page is an item ----
        try:
            await page.wait_for_load_state("networkidle", timeout=5000)
        except PWTimeout:
            pass
        detail = await collect_detail(page, captured, None)
        if detail["jsonld"] or detail["embedded"] or detail["json"] or detail["meta"]:
            page_item = make_item(None, page.url, "page", title=detail["title"], url=page.url)
            page_item["detail"] = detail
            state.add(page_item)
        if depth < cfg.max_depth:
            links = await page.eval_on_selector_all("a[href]", "els => els.map(e => e.href)")
            for link in links:
                state.enqueue(link, depth + 1)
    finally:
        state.search_filters.pop(page, None)
        await page.close()


async def worker(ctx, state: CrawlState):
    while True:
        url, depth = await state.queue.get()
        try:
            if state.pages_done < state.cfg.max_pages:
                state.pages_done += 1
                await state.limiter.wait()
                await visit(ctx, state, url, depth)
        except Exception as e:
            state.errors.append((url, repr(e)))
        finally:
            state.queue.task_done()


# --------------------------------------------------------------------------
# Crawler: browser that stays open between searches
# --------------------------------------------------------------------------

class Crawler:
    """
    A browser that stays open between searches: no Chrome start per search, and the
    sites' scripts stay cached.

        async with Crawler(channel="chrome") as crawler:
            r1 = await crawler.crawl(CrawlConfig(domain=..., search_query="...", limit=4))
            r2 = await crawler.crawl(CrawlConfig(domain=..., search_query="...", limit=4))
    """

    def __init__(self, channel: Optional[str] = None, headless: bool = True,
                 user_agent: str = DEFAULT_UA, memory_path: Optional[str] = DEFAULT_MEMORY):
        self.channel, self.headless, self.user_agent = channel, headless, user_agent
        self.memory = SearchMemory(memory_path) if memory_path else None
        self._robots: dict = {}

    async def start(self):
        self._pw = await async_playwright().start()
        self.browser = await self._pw.chromium.launch(headless=self.headless, channel=self.channel)
        self.ctx = await self.browser.new_context(user_agent=self.user_agent)

        async def block_heavy(route):
            host = urlparse(route.request.url).hostname or ""
            if route.request.resource_type in BLOCKED_RESOURCES or host.endswith(BLOCKED_HOSTS):
                await route.abort()
            else:
                await route.continue_()

        await self.ctx.route("**/*", block_heavy)

        # second context with JavaScript off, for detail pages whose HTML already has the data
        self.ctx_static = await self.browser.new_context(user_agent=self.user_agent,
                                                         java_script_enabled=False)

        async def html_only(route):
            if route.request.resource_type == "document":
                await route.continue_()
            else:
                await route.abort()

        await self.ctx_static.route("**/*", html_only)
        return self

    async def close(self):
        await self.browser.close()
        await self._pw.stop()

    async def __aenter__(self):
        return await self.start()

    async def __aexit__(self, *exc):
        await self.close()

    async def _robots_for(self, cfg: CrawlConfig):
        host = urlparse(cfg.domain).netloc.lower()
        if host not in self._robots:
            self._robots[host] = await load_robots(self.ctx, cfg)
        return self._robots[host]

    async def crawl(self, cfg: CrawlConfig) -> dict:
        warnings = []
        if cfg.require_verification and not await verify_domain(self.ctx, cfg):
            raise PermissionError(
                "Domain not verified. Publish the token at "
                "/.well-known/cortex-verification.txt first."
            )

        rp = await self._robots_for(cfg)
        state = CrawlState(cfg, rp, RateLimiter(cfg.delay_seconds))
        state.ctx_static = self.ctx_static
        memory = self.memory if cfg.memory_path else None
        state.memory = memory

        if cfg.search_query:
            remembered = memory.url_for(cfg.domain, cfg.search_query) if memory else None
            if remembered and state.enqueue(remembered[0], 0) is None:
                state.direct_url = normalize_url(remembered[0])
                state.direct_source = remembered[1]
            else:
                reason = state.enqueue(cfg.domain, 0)
                if reason:
                    state.errors.append((cfg.domain, f"Start page not visited: {reason}"))
        else:
            seeds = await discover_from_sitemaps(self.ctx, cfg, rp)
            for u in seeds:
                state.enqueue(u, cfg.max_depth)   # sitemap URLs: no link expansion
            if not seeds:
                warnings.append("No sitemap found, crawling links from the homepage.")
                state.enqueue(cfg.domain, 0)

        workers = [asyncio.create_task(worker(self.ctx, state)) for _ in range(cfg.concurrency)]
        await state.queue.join()
        for w in workers:
            w.cancel()
        await asyncio.gather(*workers, return_exceptions=True)

        items = [
            {k: i[k] for k in ("url", "source", "source_url", "result", "detail")}
            for i in state.items.values()
        ]
        if not items:
            warnings.append("No results found.")
        missing = sum(1 for i in items if cfg.search_query and cfg.fetch_details and not i["detail"])
        if missing:
            warnings.append(f"{missing} result(s) have no detail data (no page URL, or the page failed).")
        if state.errors:
            warnings.append(f"{len(state.errors)} page(s) failed, see stats.errors.")

        used_memory = bool(state.direct_url and state.search_url
                           and normalize_url(state.search_url) == state.direct_url)
        return {
            "query": cfg.search_query,
            "search_url": state.search_url,
            "items": items,
            "stats": {
                "pages_visited": state.pages_done,
                "items": len(items),
                "with_detail": sum(1 for i in items if i["detail"]),
                "remembered_search_url": used_memory,
                "errors": state.errors[:50],
            },
            "warnings": warnings,
        }


async def run_crawl(cfg: CrawlConfig) -> dict:
    """One-off crawl: starts a browser, crawls, closes it."""
    async with Crawler(channel=cfg.channel, headless=cfg.headless, user_agent=cfg.user_agent,
                       memory_path=cfg.memory_path) as crawler:
        return await crawler.crawl(cfg)
