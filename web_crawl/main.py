"""CLI entrypoint for the Crawl4AI business data extraction pipeline."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Sequence

from .config import CrawlerSettings, LLMSettings, PipelineConfig, configure_logging
from .crawler import WebCrawlerPipeline
from .response_validator import CrawlStatus
from .storage import save_processed_output, save_raw_output
from .url_validator import URLValidationError, split_url_and_stray_flags


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description=(
            "Extract clean, structured business data from a website using Crawl4AI "
            "(deterministic-first, with optional schema-based LLM fallback)."
        ),
    )
    parser.add_argument(
        "url",
        nargs="?",
        help="Target website URL (if omitted, prompts interactively). Pass CLI flags separately.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="output.json",
        help="Output path for processed JSON (default: output.json).",
    )
    parser.add_argument(
        "--raw-output",
        default=None,
        help="Optional separate file path to save raw Crawl4AI output for debugging.",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=0,
        help="Maximum BFS link-following depth (default: 0 = single page).",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=1,
        help="Maximum total pages to crawl when deep crawling (default: 1).",
    )
    parser.add_argument(
        "--discover-sitemap",
        action="store_true",
        help="Discover additional internal URLs from robots.txt and /sitemap.xml.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=45.0,
        help="Page load timeout in seconds (default: 45).",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=2,
        help="Maximum retry attempts for transient network/5xx errors (default: 2).",
    )
    parser.add_argument(
        "--rate-limit",
        type=float,
        default=0.5,
        help="Minimum delay in seconds between requests to the same host (default: 0.5).",
    )
    parser.add_argument(
        "--no-robots",
        action="store_true",
        help="Skip robots.txt checks (respects robots.txt by default).",
    )
    parser.add_argument(
        "--no-scroll",
        action="store_true",
        help="Disable full-page lazy-load scrolling.",
    )
    parser.add_argument(
        "--max-scroll-steps",
        type=int,
        default=6,
        help="Maximum scroll iterations for lazy-loaded/infinite-scroll pages (default: 6).",
    )
    parser.add_argument(
        "--enable-llm",
        action="store_true",
        help="Enable schema-based LLM fallback when deterministic extraction finds insufficient entities.",
    )
    parser.add_argument(
        "--llm-provider",
        default=None,
        help="LiteLLM model identifier for optional LLM fallback (e.g. openai/gpt-4o-mini).",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Write minified single-line JSON for minimum size.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO).",
    )

    # Explicit opt-in debug artifacts (excluded from processed output by default)
    parser.add_argument(
        "--screenshot",
        action="store_true",
        help="Explicitly include base64 PNG screenshot in debug_artifacts.",
    )
    parser.add_argument(
        "--pdf",
        action="store_true",
        help="Explicitly include base64 PDF in debug_artifacts.",
    )
    parser.add_argument(
        "--mhtml",
        action="store_true",
        help="Explicitly include MHTML snapshot in debug_artifacts.",
    )
    parser.add_argument(
        "--include-raw-html",
        action="store_true",
        help="Explicitly include raw HTML in debug_artifacts.",
    )
    return parser


def resolve_target_url(cli_url: str | None) -> tuple[str, list[str]]:
    """Obtain the target URL while preventing accidental CLI flags from being merged into it."""
    if cli_url is not None:
        return cli_url, []

    raw_prompt = input("Enter website URL to crawl: ")
    candidate_url, stray_tokens = split_url_and_stray_flags(raw_prompt)
    warnings: list[str] = []
    if stray_tokens:
        warnings.append(
            f"Ignored CLI-like tokens entered at the URL prompt ({' '.join(stray_tokens)}). "
            "Pass CLI options on the command line instead."
        )
    return candidate_url, warnings


def build_config(args: argparse.Namespace) -> PipelineConfig:
    crawler_settings = CrawlerSettings(
        page_timeout_ms=max(5_000, int(args.timeout * 1000)),
        max_retries=max(0, args.retries),
        rate_limit_delay_s=max(0.0, args.rate_limit),
        max_depth=max(0, args.max_depth),
        max_pages=max(1, args.max_pages),
        discover_sitemap=bool(args.discover_sitemap),
        respect_robots_txt=not args.no_robots,
        scan_full_page=not args.no_scroll,
        max_scroll_steps=max(1, args.max_scroll_steps),
        include_screenshot=bool(args.screenshot),
        include_pdf=bool(args.pdf),
        include_mhtml=bool(args.mhtml),
        include_raw_html=bool(args.include_raw_html),
    )
    llm_settings = LLMSettings(enabled=bool(args.enable_llm))
    if args.llm_provider:
        llm_settings.provider = args.llm_provider

    return PipelineConfig(
        crawler=crawler_settings,
        llm=llm_settings,
        output_path=Path(args.output),
        raw_output_path=Path(args.raw_output) if args.raw_output else None,
        compact_json=bool(args.compact),
        log_level=args.log_level,
    )


def print_summary(
    processed: dict,
    *,
    processed_path: Path,
    processed_bytes: int,
    raw_path: Path | None = None,
    raw_bytes: int | None = None,
) -> None:
    print("\n=== Extraction Summary ===")
    print(f"  Source URL        : {processed.get('source_url')}")
    print(f"  Final URL         : {processed.get('final_url')}")
    print(f"  HTTP Status       : {processed.get('http_status')}")
    print(f"  Crawl Status      : {processed.get('crawl_status')}")
    print(f"  Extraction Method : {processed.get('extraction_method')}")
    print(f"  Extracted Entities: {len(processed.get('extracted_entities') or [])}")
    print(f"  Useful APIs       : {len(processed.get('useful_api_responses') or [])}")
    print(f"  Internal Links    : {len(processed.get('relevant_internal_links') or [])}")
    if "pages_crawled" in processed:
        print(f"  Pages Crawled     : {processed['pages_crawled']}")
    print(f"  Processed Output  : {processed_path} ({processed_bytes:,} bytes)")
    if raw_path is not None and raw_bytes is not None:
        ratio = (1.0 - (processed_bytes / raw_bytes)) * 100.0 if raw_bytes > 0 else 0.0
        print(f"  Raw Output        : {raw_path} ({raw_bytes:,} bytes, {ratio:.1f}% size reduction)")
    if processed.get("warnings"):
        print("  Warnings:")
        for w in processed["warnings"]:
            print(f"    - {w}")
    if processed.get("errors"):
        print("  Errors:")
        for e in processed["errors"]:
            print(f"    - {e}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    logger = configure_logging(args.log_level)

    try:
        target_url, prompt_warnings = resolve_target_url(args.url)
    except (URLValidationError, EOFError, KeyboardInterrupt) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    config = build_config(args)
    pipeline = WebCrawlerPipeline(config)

    logger.info("Starting extraction pipeline for %s", target_url)
    processed, raw_data = asyncio.run(pipeline.crawl(target_url))

    if prompt_warnings:
        processed["warnings"] = list(dict.fromkeys(prompt_warnings + (processed.get("warnings") or [])))

    processed_path, processed_bytes = save_processed_output(
        processed,
        config.output_path,
        compact=config.compact_json,
    )

    raw_path: Path | None = None
    raw_bytes: int | None = None
    if raw_data is not None and config.raw_output_path is not None:
        raw_path, raw_bytes = save_raw_output(raw_data, config.raw_output_path)

    print_summary(
        processed,
        processed_path=processed_path,
        processed_bytes=processed_bytes,
        raw_path=raw_path,
        raw_bytes=raw_bytes,
    )

    crawl_status = processed.get("crawl_status")
    if crawl_status not in (CrawlStatus.SUCCESS.value, CrawlStatus.PARTIAL_SUCCESS.value):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
