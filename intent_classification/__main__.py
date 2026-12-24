"""Standalone CLI entrypoint for `python -m intent_classification`."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .pipeline import IntentClassifierConfig, IntentClassifierPipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m intent_classification",
        description="Run the 5-stage multilingual intent classifier on a query.",
    )
    parser.add_argument("query", help="User query in English, Thai, Chinese, or Burmese.")
    parser.add_argument("--model-path", default=os.getenv("INTENT_MODEL_PATH"))
    parser.add_argument("--labels-path", default=os.getenv("INTENT_LABELS_PATH"))
    parser.add_argument("--threshold", type=float, default=float(os.getenv("INTENT_CONFIDENCE_THRESHOLD", "0.80")))
    parser.add_argument("--device", default=os.getenv("INTENT_MODEL_DEVICE", "cpu"))
    args = parser.parse_args(argv)

    cfg = IntentClassifierConfig(
        confidence_threshold=args.threshold,
        device=args.device,
        voyage_api_key=os.getenv("VOYAGE_API_KEY"),
        voyage_model=os.getenv("VOYAGE_MODEL", "voyage-4"),
        voyage_dim=int(os.getenv("EMBED_DIM", "512")),
        groq_api_key=os.getenv("GROQ_API_KEY"),
        groq_model=os.getenv("GROQ_INTENT_MODEL") or os.getenv("GROQ_LLM_MODEL") or "openai/gpt-oss-20b",
    )
    if args.model_path:
        cfg.model_path = Path(args.model_path)
    if args.labels_path:
        cfg.labels_path = Path(args.labels_path)

    pipeline = IntentClassifierPipeline(cfg)
    try:
        pipeline.load()
        result = pipeline.classify(args.query)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        pipeline.close()


if __name__ == "__main__":
    raise SystemExit(main())
