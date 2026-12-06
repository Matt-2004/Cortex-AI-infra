"""
search.py: run a site's own search and read its results page.

RECEIVES
  - a Playwright `page` on the site (homepage, or a remembered results URL)
  - the search query string
  - `captured`: list of (response_url, parsed_json) the page loads while searching

RETURNS
  - a list of items (see extract.py for the item shape), read from the FIRST source that
    has any results:
        1. "json"           JSON responses the page loaded after the search (XHR / fetch)
        2. "embedded_json"  embedded JSON scripts that changed after the search
        3. "jsonld"         schema.org ItemList / Product / Movie ... blocks
        4. "dom"            repeated cards in the rendered grid
  - for result cards that open via JavaScript (no <a href>): a learned detail-URL template,
    e.g. ("id", "https://site/movie/{id}")

STORES (SearchMemory, file .cortex_search_urls.json next to the crawler/ folder)
    {"<host>": {"template": "https://site/?s={q}", "source": "json",
                "works": true|false|null, "detail": ["id", "https://site/movie/{id}"]}}
  The next search on that host opens the results URL directly, skipping homepage + typing.
"""

import asyncio
import json
import re
import time
from pathlib import Path
from typing import Optional
from urllib.parse import quote, quote_plus, urlparse

from playwright.async_api import TimeoutError as PWTimeout

from .extract import (extract_dom_grid, find_items, has_value, iter_jsonld_items, make_item,
                      parse_embedded, read_embedded, read_jsonld)

DEFAULT_MEMORY = str(Path(__file__).resolve().parent.parent / ".cortex_search_urls.json")


# --------------------------------------------------------------------------
# Typing into the search box
# --------------------------------------------------------------------------

def _visible(selectors) -> str:
    return ", ".join(f"{s}:visible" for s in selectors)


SEARCH_INPUTS = (
    "input[type='search']", "input[name='q']", "input[name='s']", "input[name='query']",
    "input[name*='search' i]", "input[name*='keyword' i]", "input[placeholder*='search' i]",
    "input[aria-label*='search' i]", "[role='searchbox']",
)
SEARCH_CONTROLS = (
    "button[aria-label*='search' i]", "a[aria-label*='search' i]",
    "[role='button'][aria-label*='search' i]",
    "button[title*='search' i]", "a[title*='search' i]",
    "button:has-text('Search')", "a:has-text('Search')",
)
SEARCH_INPUT = _visible(SEARCH_INPUTS)
SEARCH_CONTROL = _visible(SEARCH_CONTROLS)


async def _submit_search(page, box, query: str, ready=None):
    """
    Don't wait for network silence (shops with trackers never go quiet). Stop when:
      - the search's results JSON has arrived (SPA), or
      - the URL changed and the new page's HTML is loaded (classic form submit), or
      - neither happened within 3 s (in-place results): short idle wait.
    """
    before = page.url
    await box.fill(query)
    await box.press("Enter")
    ready = ready or (lambda: False)
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        if ready():
            await asyncio.sleep(0.15)  # let sibling responses land
            return
        if page.url != before:
            break
        await asyncio.sleep(0.05)
    if page.url != before:
        try:
            await page.wait_for_load_state("domcontentloaded", timeout=10000)
        except PWTimeout:
            pass
        # SPA route change: results JSON may still be on its way
        settle = time.monotonic() + 1.0
        while time.monotonic() < settle and not ready():
            await asyncio.sleep(0.05)
        await asyncio.sleep(0.15)
        return
    try:
        await page.wait_for_load_state("networkidle", timeout=3000)
    except PWTimeout:
        pass


async def search_page(page, query: str, ready=None) -> bool:
    """
    Submit a site search using a visible input, opening a search button first if needed.
    ready: optional callable, True once results have arrived (skips the idle wait).
    """
    box = page.locator(SEARCH_INPUT).first
    if await box.count():
        await _submit_search(page, box, query, ready)
        return True

    control = page.locator(SEARCH_CONTROL).first
    if not await control.count():
        return False
    await control.click(timeout=2000)
    try:
        await page.locator(SEARCH_INPUT).first.wait_for(timeout=3000)
    except PWTimeout:
        return False
    await _submit_search(page, page.locator(SEARCH_INPUT).first, query, ready)
    return True


# --------------------------------------------------------------------------
# Reading the results page
# --------------------------------------------------------------------------

async def scroll_page(page, steps: int = 4):
    """Trigger lazy-loaded / infinite-scroll results."""
    for _ in range(steps):
        await page.mouse.wheel(0, 2500)
        await asyncio.sleep(0.4)
    try:
        await page.wait_for_load_state("networkidle", timeout=3000)
    except PWTimeout:
        pass


async def read_results(page, captured: list, before_embedded: Optional[dict],
                       only: Optional[str] = None) -> list:
    """
    Results currently on the page, from the first source that has any.
    before_embedded: embedded scripts before the search (only changed ones count); None = all.
    only: read just this source (the one that worked for this site before).
    """
    page_url = page.url
    items = []
    if only in (None, "json"):
        items = [i for url, data in list(captured) for i in find_items(data, page_url, "json", url)]
    if not items and only in (None, "embedded_json"):
        after = await read_embedded(page)
        changed = {k: v for k, v in after.items()
                   if before_embedded is None or before_embedded.get(k) != v}
        for key, data in parse_embedded(changed):
            items.extend(find_items(data, page_url, "embedded_json", f"{page_url}#{key}"))
    if not items and only in (None, "jsonld"):
        for block in await read_jsonld(page):
            items.extend(make_item(n, page_url, "jsonld", page_url) for n in iter_jsonld_items(block))
    if not items and only in (None, "dom"):
        items = await extract_dom_grid(page, page_url)
    return items


async def collect_search_results(page, captured: list, before_embedded: dict) -> list:
    """After a typed search: read results; if none, scroll (lazy loading) and try again."""
    items = await read_results(page, captured, before_embedded)
    if not items:
        await scroll_page(page)
        page_url = page.url
        items = [i for url, data in captured for i in find_items(data, page_url, "json", url)]
        if not items:
            items = await extract_dom_grid(page, page_url)
    return items


async def wait_for_results(page, captured: list, source: str, timeout: float = 4.0) -> list:
    """Remembered results URL opened directly: poll the source that worked for this site."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        items = await read_results(page, captured, None, only=source)
        if items:
            if source == "json":
                await asyncio.sleep(0.15)   # let sibling responses land
                items = await read_results(page, captured, None, only=source)
            return items
        await asyncio.sleep(0.05 if source == "json" else 0.25)
    return []


async def discover_detail_template(page, items: list):
    """
    Result cards without <a href> open their page via JavaScript. Click one card and see
    which of its id values appears in the URL it opens: https://site/movie/123 -> ("id", ".../movie/{id}").
    """
    for item in [i for i in items if i["title"] and i["ids"]][:3]:
        before = page.url
        try:
            target = page.get_by_text(item["title"], exact=True).first
            await target.wait_for(state="visible", timeout=3000)
            await target.click(timeout=5000)
            await page.wait_for_url(lambda u: u != before, timeout=5000)
        except Exception:
            continue
        opened = page.url
        for key, value in item["ids"].items():
            if has_value(opened, value):
                pattern = rf"(?<![0-9A-Za-z]){re.escape(value)}(?![0-9A-Za-z])"
                return key, re.sub(pattern, "{id}", opened, count=1)
        try:
            await page.go_back(timeout=5000)
        except Exception:
            return None
    return None


# --------------------------------------------------------------------------
# Remembered search URLs (skip the homepage + typing on the next search)
# --------------------------------------------------------------------------

class SearchMemory:
    """
    After a typed search, the results URL is saved per site as a template, e.g.
      aulathailand.com -> https://aulathailand.com/?s={q}&post_type=product&dgwt_wcas=1
    The next search on that site opens the results page directly. If that ever fails
    (e.g. an app route that only works after clicking), the site is marked and the
    crawler goes back to typing into the search box.
    """

    def __init__(self, path: str):
        self.path = Path(path)
        try:
            self.data = json.loads(self.path.read_text())
        except Exception:
            self.data = {}

    @staticmethod
    def _host(domain: str) -> str:
        return urlparse(domain).netloc.lower()

    def _save(self):
        try:
            self.path.write_text(json.dumps(self.data, indent=2))
        except Exception:
            pass

    def url_for(self, domain: str, query: str) -> Optional[tuple]:
        entry = self.data.get(self._host(domain))
        if not entry or not entry.get("template") or entry.get("works") is False:
            return None
        template = entry["template"]
        in_query = "?" in template and template.index("{q}") > template.index("?")
        encoded = quote_plus(query) if in_query else quote(query, safe="")
        return template.replace("{q}", encoded), entry["source"]

    def learn(self, domain: str, query: str, results_url: str, source: str):
        host = self._host(domain)
        if self.data.get(host, {}).get("works") is False:
            return
        for encoded in (quote_plus(query), quote(query), quote(query, safe=""), query):
            if encoded and encoded in results_url:
                template = results_url.replace(encoded, "{q}", 1)
                entry = self.data.setdefault(host, {})
                if entry.get("template") != template or entry.get("source") != source:
                    entry.update({"template": template, "source": source, "works": None})
                    self._save()
                return

    def detail_template(self, domain: str) -> Optional[tuple]:
        entry = self.data.get(self._host(domain)) or {}
        return tuple(entry["detail"]) if entry.get("detail") else None

    def learn_detail(self, domain: str, id_key: str, template: str):
        entry = self.data.setdefault(self._host(domain), {})
        if entry.get("detail") != [id_key, template]:
            entry["detail"] = [id_key, template]
            self._save()

    def mark(self, domain: str, works: bool):
        entry = self.data.get(self._host(domain))
        if entry and entry.get("works") is not works:
            entry["works"] = works
            self._save()
