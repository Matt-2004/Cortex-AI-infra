"""Single-command end-to-end runner: Crawl URL -> Ingest & Index -> Interactive Recommendations."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

from dotenv import load_dotenv

from .config import CrawlerSettings, PipelineConfig, configure_logging
from .crawler import WebCrawlerPipeline
from .recommendation.config import EmbeddingConfig, RecommendationConfig, RerankerConfig
from .recommendation.pipeline import RecommendationPipeline
from .response_validator import CrawlStatus
from .storage import save_processed_output
from .url_validator import URLValidationError, split_url_and_stray_flags


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_all.py",
        description="One-step Crawl4AI extraction + Universal Multi-Domain Recommendation CLI.",
    )
    parser.add_argument(
        "url",
        nargs="?",
        help="Website URL to crawl (if omitted, prompts interactively).",
    )
    parser.add_argument(
        "-q",
        "--query",
        default=None,
        help="Optional single recommendation query (if omitted, starts an interactive query loop).",
    )
    parser.add_argument(
        "--website-id",
        default=None,
        help="Optional custom website_id (auto-derived from domain if omitted).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of recommendations to return (default: 5).",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=0,
        help="Optional BFS crawl depth (default: 0 = single page).",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=1,
        help="Maximum pages to crawl (default: 1).",
    )
    parser.add_argument(
        "--crawl-output",
        default="output.json",
        help="File path to save crawled JSON (default: output.json).",
    )
    parser.add_argument(
        "--rec-output",
        default="recommendations.json",
        help="File path to save the latest recommendation JSON (default: recommendations.json).",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Use offline hash embeddings + lexical reranker for instant local testing (no API/model download).",
    )
    parser.add_argument(
        "--no-rerank",
        action="store_true",
        help="Skip cross-encoder reranking (use hybrid RRF only).",
    )
    parser.add_argument(
        "--log-level",
        default="WARNING",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: WARNING for clean CLI output).",
    )
    return parser


def _print_recommendations(resp_dict: dict[str, Any]) -> None:
    recs = resp_dict.get("recommendations") or []
    print(
        f"\nFound {len(recs)} recommendation(s) "
        f"[mode={resp_dict.get('retrieval_method')}, "
        f"embed={resp_dict.get('embedding_model_version')}, "
        f"reranker={resp_dict.get('reranker_model') or 'none'}, "
        f"latency={resp_dict.get('latency_ms')}ms]"
    )

    if not recs:
        if resp_dict.get("message"):
            print(f"  {resp_dict['message']}")
        suggestions = resp_dict.get("suggested_relaxations") or []
        if suggestions:
            print("  Suggested constraint relaxations:")
            for s in suggestions:
                print(f"    - {s}")
        return

    for idx, item in enumerate(recs, start=1):
        price = item.get("price")
        if isinstance(price, dict):
            if price.get("is_free"):
                price_str = "Free"
            else:
                cur = f" {price['currency']}" if price.get("currency") else ""
                price_str = f"{price['amount']}{cur}"
        else:
            price_str = "N/A"

        print(f"\n  {idx}. {item['name']} ({item['entity_type']})")
        print(f"     Score      : {item['ranking_score']}  |  Price: {price_str}")
        if item.get("category"):
            print(f"     Category   : {item['category']}")
        attrs = item.get("relevant_attributes") or {}
        highlights = [
            f"{k}={attrs[k]}"
            for k in ("difficulty", "provider", "location", "rating", "review_count")
            if k in attrs and attrs[k] is not None
        ]
        if highlights:
            print(f"     Attributes : {', '.join(highlights)}")
        print(f"     Why        : {item['explanation']}")
        if item.get("source_url"):
            print(f"     URL        : {item['source_url']}")


async def _run_pipeline(args: argparse.Namespace) -> int:
    # 1. Resolve target URL safely
    if args.url:
        target_url = args.url
    else:
        try:
            raw_input = input("Enter website URL to crawl: ")
            target_url, stray = split_url_and_stray_flags(raw_input)
            if stray:
                print(f"Note: ignored stray CLI flags at prompt: {' '.join(stray)}")
        except (URLValidationError, EOFError, KeyboardInterrupt) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2

    # 2. Crawl website
    print(f"\n[1/3] Crawling {target_url} ...")
    crawl_cfg = PipelineConfig(
        crawler=CrawlerSettings(
            max_depth=max(0, args.max_depth),
            max_pages=max(1, args.max_pages),
        ),
        output_path=Path(args.crawl_output),
        log_level=args.log_level,
    )
    crawled, _ = await WebCrawlerPipeline(crawl_cfg).crawl(target_url)
    crawl_path, crawl_bytes = save_processed_output(crawled, crawl_cfg.output_path)

    status = crawled.get("crawl_status")
    print(
        f"      Status: {status} (HTTP {crawled.get('http_status')}) | "
        f"Extracted entities: {len(crawled.get('extracted_entities') or [])} | "
        f"Saved: {crawl_path.name} ({crawl_bytes:,} bytes)"
    )
    if status not in (CrawlStatus.SUCCESS.value, CrawlStatus.PARTIAL_SUCCESS.value):
        for err in crawled.get("errors") or []:
            print(f"      Error: {err}", file=sys.stderr)
        return 1

    # 3. Configure & ingest into recommendation pipeline
    print("\n[2/3] Normalizing, indexing, and embedding entities ...")
    if args.fast:
        rec_cfg = RecommendationConfig(
            embedding=EmbeddingConfig(backend="hash"),
            reranker=RerankerConfig(enabled=not args.no_rerank, backend="lexical"),
        )
    else:
        rec_cfg = RecommendationConfig(
            embedding=EmbeddingConfig(),  # Defaults to voyage-4 (512-dim), falls back gracefully if VOYAGE_API_KEY unset
            reranker=RerankerConfig(enabled=not args.no_rerank),  # Defaults to BAAI/bge-reranker-v2-m3
        )

    rec_pipeline = RecommendationPipeline(config=rec_cfg)
    ing = rec_pipeline.ingest(crawled, website_id=args.website_id)
    print(
        f"      Website ID: {ing.website_id} | "
        f"Indexed: {ing.entities_ingested + ing.entities_updated + ing.entities_unchanged} entities | "
        f"Types: {ing.detected_entity_types} | "
        f"Embeddings: {rec_pipeline.embedding_service.model_name} "
        f"(generated={ing.embeddings_generated}, cached={ing.embeddings_cached})"
    )
    if ing.entities_ingested + ing.entities_updated + ing.entities_unchanged == 0:
        print("      No recommendable entities were found on this page.", file=sys.stderr)
        return 1

    retrieval_mode = "hybrid_rrf" if args.no_rerank else "hybrid_rerank"
    rec_out_path = Path(args.rec_output)

    async def _execute_query(q: str) -> None:
        resp = await rec_pipeline.recommend(
            q,
            website_id=ing.website_id,
            top_k=args.top_k,
            retrieval_mode=retrieval_mode,
        )
        resp_dict = resp.model_dump(mode="json")
        rec_out_path.write_text(json.dumps(resp_dict, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        _print_recommendations(resp_dict)
        print(f"\n  (Saved JSON to {rec_out_path.resolve()})")

    # 4. Single query or interactive loop
    print("\n[3/3] Ready for recommendations!")
    if args.query:
        await _execute_query(args.query)
        return 0

    print("      Type a recommendation query in any language (or 'exit' to quit).")
    while True:
        try:
            user_q = input("\nQuery> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not user_q:
            continue
        if user_q.lower() in ("exit", "quit", "q"):
            break
        await _execute_query(user_q)

    return 0


def main(argv: Sequence[str] | None = None) -> int:
    # Load local .env or parent repo .env if present (never logs secrets)
    for env_candidate in (Path(".env"), Path("../.env")):
        if env_candidate.exists():
            load_dotenv(env_candidate, override=False)
            break

    args = _build_parser().parse_args(argv)
    configure_logging(args.log_level)
    return asyncio.run(_run_pipeline(args))


if __name__ == "__main__":
    raise SystemExit(main())
