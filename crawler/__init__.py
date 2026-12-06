"""
Cortex site crawler (Playwright async): visit a site, run its own search, return the raw data.

Works on any site with a search box (movie sites, e-commerce shops, ...) with no site-specific
setup. It never calls a site's API itself: all data is what the pages load while being visited.

INPUT   a site URL + a search query (CrawlConfig)
OUTPUT  {"query", "search_url", "items": [{"url", "source", "source_url", "result", "detail"}],
         "stats", "warnings"}
        result = each search result exactly as the site delivered it
        detail = data from the result's own page: json, embedded, jsonld, meta, variants,
                 options, text

Files (each one lists at its top what it receives and returns):
  engine.py     CrawlConfig, browser, page queue, rate limit, robots.txt, final result
  search.py     typing into the search box, reading the results page, remembered search URLs
  extract.py    reading data out of a page; recognising result objects in JSON
  __main__.py   command line and local HTTP server

Install:   pip install playwright && playwright install chromium
CLI:       python -m crawler https://shop.example --search "running shoes" --limit 4 --no-verify
Server:    python -m crawler --serve        (then add --server http://127.0.0.1:8787 to CLI calls)
Notebook:  from crawler import CrawlConfig, run_crawl
           result = await run_crawl(CrawlConfig(domain="https://shop.example", search_query="shoes",
                                                require_verification=False))
"""

from .engine import CrawlConfig, Crawler, run_crawl

__all__ = ["CrawlConfig", "Crawler", "run_crawl"]
