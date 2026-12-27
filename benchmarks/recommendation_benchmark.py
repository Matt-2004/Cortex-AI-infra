"""CLI runner for the universal multi-domain recommendation benchmark."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from web_crawl.recommendation.config import EmbeddingConfig, RecommendationConfig, RerankerConfig
from web_crawl.recommendation.evaluation.benchmark import run_benchmark


def main() -> int:
    parser = argparse.ArgumentParser(description="Run multi-domain recommendation benchmark.")
    parser.add_argument(
        "--embed-backend",
        default="auto",
        choices=["auto", "voyage", "sentence_transformers", "hash"],
        help="Embedding backend (default: auto).",
    )
    parser.add_argument(
        "--embed-model",
        default="voyage-4",
        help="Embedding model name (default: voyage-4).",
    )
    parser.add_argument(
        "--reranker-backend",
        default="auto",
        choices=["auto", "cross_encoder", "lexical", "none"],
        help="Cross-encoder backend (default: auto).",
    )
    parser.add_argument(
        "--reranker-model",
        default="BAAI/bge-reranker-v2-m3",
        help="HuggingFace cross-encoder model name (default: BAAI/bge-reranker-v2-m3).",
    )
    parser.add_argument(
        "--fitlab-json",
        default="tests/fixtures/fitlab_courses_processed.json",
        help="Path to processed FitLab JSON (default: tests/fixtures/fitlab_courses_processed.json).",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Optional JSON file path to save full benchmark report.",
    )
    args = parser.parse_args()

    cfg = RecommendationConfig(
        embedding=EmbeddingConfig(
            model_name=args.embed_model,
            model_version=f"{args.embed_model.split('/')[-1]}-v1",
            backend=args.embed_backend,
        ),
        reranker=RerankerConfig(
            model_name=args.reranker_model,
            backend=args.reranker_backend,
        ),
    )

    fitlab_path = Path(args.fitlab_json)
    report = asyncio.run(
        run_benchmark(
            config=cfg,
            fitlab_json_path=fitlab_path if fitlab_path.exists() else None,
        )
    )

    print(f"\nEmbedding Model : {report['embedding_model']} ({report['embedding_version']})")
    print(f"Reranker Model  : {report['reranker_model']}")
    print(f"Indexed Entities: {report['total_indexed_entities']} across {report['websites_indexed']}")
    print(f"Entity Types    : {report['entity_types_indexed']}\n")
    print(f"{'Mode':<16} {'P@3':>7} {'R@3':>7} {'NDCG@3':>8} {'MRR':>7} {'Hit@3':>7} {'CVR':>6} {'Cov':>6} {'Empty':>6} {'p50ms':>7}")
    print("-" * 88)
    for mode, stats in report["modes"].items():
        print(
            f"{mode:<16} "
            f"{stats['precision@3']:>7.4f} "
            f"{stats['recall@3']:>7.4f} "
            f"{stats['ndcg@3']:>8.4f} "
            f"{stats['mrr']:>7.4f} "
            f"{stats['hit_rate@3']:>7.4f} "
            f"{stats['constraint_violation_rate']:>6.4f} "
            f"{stats['catalog_coverage']:>6.4f} "
            f"{stats['empty_set_handling']:>6} "
            f"{stats['latency']['p50_ms']:>7.2f}"
        )

    if args.output:
        out_path = Path(args.output)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nSaved full benchmark report to {out_path.resolve()}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
