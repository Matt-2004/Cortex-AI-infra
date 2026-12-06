"""
__main__.py: command line and local HTTP server.

RECEIVES
  CLI:     python -m crawler https://shop.example --search "running shoes" --limit 4 --no-verify
           [--chrome] [--show] [--delay 1] [--concurrency 3] [--no-details] [--out results.json]
  Server:  python -m crawler --serve [--port 8787] [--chrome]
           then GET http://127.0.0.1:8787/search?site=<url>&q=<query>
                    [&limit=4&details=1&delay=1&concurrency=3&max_pages=200&verify=0&token=..&memory=0]
  Client:  python -m crawler <site> --search "..." --server http://127.0.0.1:8787
           (sends the search to a running --serve process: warm browser, faster)

RETURNS
  CLI:     writes the full result (see engine.py) to --out, prints {stats, warnings}
  Server:  the full result as JSON (200), plus stats.seconds;
           400 bad request, 403 domain not verified, 500 crawler error -> {"error": "..."}
  The server listens on 127.0.0.1 only.
"""

import argparse
import asyncio
import json
import time
from urllib.parse import parse_qs, urlencode, urlparse

from .engine import CrawlConfig, Crawler, run_crawl
from .search import DEFAULT_MEMORY


# --------------------------------------------------------------------------
# Server mode: keep the browser warm, answer searches over HTTP (localhost only)
# --------------------------------------------------------------------------

def config_from_params(qs: dict) -> CrawlConfig:
    return CrawlConfig(
        domain=qs["site"],
        search_query=qs["q"],
        limit=int(qs["limit"]) if qs.get("limit") else None,
        fetch_details=qs.get("details", "1") != "0",
        delay_seconds=float(qs.get("delay", 1.0)),
        concurrency=int(qs.get("concurrency", 3)),
        max_pages=int(qs.get("max_pages", 200)),
        require_verification=qs.get("verify", "1") != "0",
        verification_token=qs.get("token"),
        memory_path=None if qs.get("memory") == "0" else DEFAULT_MEMORY,
    )


async def serve(crawler: Crawler, host: str = "127.0.0.1", port: int = 8787):
    async def handle(reader, writer):
        status, result = 200, None
        try:
            request_line = (await reader.readline()).decode("latin-1")
            while (await reader.readline()) not in (b"\r\n", b"\n", b""):
                pass
            u = urlparse(request_line.split(" ")[1])
            qs = {k: v[-1] for k, v in parse_qs(u.query).items()}
            if u.path != "/search" or not qs.get("site") or not qs.get("q"):
                status, result = 400, {"error": "use /search?site=https://shop.example&q=query"
                                                "[&limit=4&details=1&delay=1&concurrency=3&verify=0]"}
            else:
                started = time.monotonic()
                result = await crawler.crawl(config_from_params(qs))
                result["stats"]["seconds"] = round(time.monotonic() - started, 2)
        except PermissionError as e:
            status, result = 403, {"error": str(e)}
        except Exception as e:
            status, result = 500, {"error": repr(e)}
        body = json.dumps(result, ensure_ascii=False, default=str).encode()
        reason = {200: "OK", 400: "Bad Request", 403: "Forbidden", 500: "Internal Server Error"}[status]
        writer.write(f"HTTP/1.1 {status} {reason}\r\nContent-Type: application/json; charset=utf-8\r\n"
                     f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode() + body)
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(handle, host, port)
    print(f"Cortex crawler ready: http://{host}:{port}/search?site=<url>&q=<query>&limit=4", flush=True)
    async with server:
        await server.serve_forever()


def search_via_server(server: str, args) -> dict:
    """Send the search to a running --serve process (warm browser)."""
    import urllib.error
    import urllib.request
    params = {"site": args.domain, "q": args.search_query, "delay": args.delay,
              "concurrency": args.concurrency, "max_pages": args.max_pages,
              "details": "0" if args.no_details else "1", "verify": "0" if args.no_verify else "1"}
    if args.limit:
        params["limit"] = args.limit
    if args.token:
        params["token"] = args.token
    if args.no_memory:
        params["memory"] = "0"
    try:
        with urllib.request.urlopen(f"{server.rstrip('/')}/search?{urlencode(params)}", timeout=600) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise SystemExit(f"server error {e.code}: {e.read().decode()}")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(prog="python -m crawler")
    ap.add_argument("domain", nargs="?")
    ap.add_argument("--search", dest="search_query", default=None,
                    help="search the site and return its results")
    ap.add_argument("--limit", type=int, default=None, help="keep only the top N search results")
    ap.add_argument("--out", default="results.json")
    ap.add_argument("--no-details", action="store_true",
                    help="only read the search results page, don't open each result's page")
    ap.add_argument("--delay", type=float, default=1.0,
                    help="seconds between page visits (lower = faster, harder on the site)")
    ap.add_argument("--concurrency", type=int, default=3, help="pages open in parallel")
    ap.add_argument("--max-pages", type=int, default=200)
    ap.add_argument("--max-depth", type=int, default=2)
    ap.add_argument("--pattern", default=None, help="regex, only visit matching URLs")
    ap.add_argument("--token", default=None)
    ap.add_argument("--no-verify", action="store_true", help="only for your own test sites")
    ap.add_argument("--no-memory", action="store_true",
                    help="always type into the search box (don't use remembered search URLs)")
    ap.add_argument("--chrome", action="store_true", help="use your installed Chrome")
    ap.add_argument("--show", action="store_true", help="show the browser window")
    ap.add_argument("--serve", action="store_true",
                    help="keep a browser running and answer searches on http://127.0.0.1:PORT")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--server", default=None,
                    help="send this search to a running --serve process, e.g. http://127.0.0.1:8787")
    args = ap.parse_args()

    if args.serve:
        async def main_serve():
            async with Crawler(channel="chrome" if args.chrome else None, headless=not args.show) as c:
                await serve(c, port=args.port)
        try:
            asyncio.run(main_serve())
        except KeyboardInterrupt:
            pass
        return

    if not args.domain:
        ap.error("domain is required (or use --serve)")

    if args.server:
        result = search_via_server(args.server, args)
    else:
        result = asyncio.run(run_crawl(CrawlConfig(
            domain=args.domain,
            verification_token=args.token,
            require_verification=not args.no_verify,
            max_pages=args.max_pages,
            max_depth=args.max_depth,
            url_pattern=args.pattern,
            search_query=args.search_query,
            fetch_details=not args.no_details,
            limit=args.limit,
            memory_path=None if args.no_memory else DEFAULT_MEMORY,
            delay_seconds=args.delay,
            concurrency=args.concurrency,
            channel="chrome" if args.chrome else None,
            headless=not args.show,
        )))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)
    print(json.dumps({"stats": result["stats"], "warnings": result["warnings"]}, indent=2))


if __name__ == "__main__":
    main()
