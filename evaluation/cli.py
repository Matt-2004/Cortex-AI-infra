"""Command-line interface for the Cortex AI Evaluation Framework.

Examples:
    python -m evaluation.cli run --component intent
    python -m evaluation.cli run --component crawling
    python -m evaluation.cli run --component retrieval
    python -m evaluation.cli run --component rag
    python -m evaluation.cli run --component recommendation
    python -m evaluation.cli run --component all
    python -m evaluation.cli benchmark --component retrieval
    python -m evaluation.cli compare --baseline v1 --candidate v2
    python -m evaluation.cli validate-datasets
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import sys
from pathlib import Path

from app.core import config as app_config
from evaluation.benchmarks.runner import run_component_benchmark
from evaluation.config import DEFAULT_DATASETS_DIR, DEFAULT_REPORTS_DIR, EvalConfig, RegressionRule
from evaluation.reports.formatter import format_report_json, format_report_markdown
from evaluation.runners.orchestrator import ALL_COMPONENTS, EvaluationOrchestrator, load_report
from evaluation.runners.regression import compare_reports
from evaluation.schemas.dataset import EvalComponent, load_dataset, validate_dataset


def _parse_components(raw: str) -> list[EvalComponent]:
    cleaned = (raw or "all").strip().lower()
    if cleaned == "all":
        return list(ALL_COMPONENTS)
    parts = [p.strip() for p in cleaned.split(",") if p.strip()]
    return [EvalComponent(p) for p in parts]


def _load_regression_rules(path: str | None) -> list[RegressionRule]:
    if not path:
        return []
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    items = raw.get("rules", raw) if isinstance(raw, dict) else raw
    return [RegressionRule.model_validate(item) for item in items]


def _load_training_texts() -> set[str]:
    csv_path = app_config.INTENT_TRAINING_CSV_PATH
    if not csv_path.is_file():
        return set()
    texts: set[str] = set()
    try:
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                t = (row.get("text") or "").strip()
                if t:
                    texts.add(t)
    except OSError:
        return set()
    return texts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m evaluation.cli",
        description="Cortex AI Evaluation Framework CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ── run ─────────────────────────────────────────────────────────────────
    p_run = sub.add_parser("run", help="Run component or end-to-end evaluations.")
    p_run.add_argument(
        "--component",
        default="all",
        help="Component(s): intent, crawling, retrieval, rag, recommendation, agentic, end_to_end, cache, performance, or all (comma-separated allowed).",
    )
    p_run.add_argument("--dataset", default=None, help="Explicit dataset JSON/JSONL file path (single component).")
    p_run.add_argument("--datasets-dir", default=str(DEFAULT_DATASETS_DIR))
    p_run.add_argument("--reports-dir", default=str(DEFAULT_REPORTS_DIR))
    p_run.add_argument("--run-id", default=None, help="Optional custom report run ID (e.g. v1).")
    p_run.add_argument("--concurrency", type=int, default=4)
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--max-cases", type=int, default=None)
    p_run.add_argument("--max-cost-usd", type=float, default=2.0)
    p_run.add_argument("--max-tokens", type=int, default=250_000)
    p_run.add_argument("--output-format", choices=["json", "markdown", "html", "all"], default="all")
    p_run.add_argument("--use-live-models", action="store_true", help="Allow live Voyage/Groq API calls.")
    p_run.add_argument("--enable-judge", action="store_true", help="Enable LLM-as-a-Judge scoring.")
    p_run.add_argument("--judge-model", default=None)
    p_run.add_argument("--baseline", default=None, help="Optional baseline report path or run_id for regression check.")
    p_run.add_argument("--thresholds", default=None, help="Optional JSON file containing RegressionRule list.")
    p_run.add_argument("--dry-run", action="store_true", help="Validate datasets and configuration without running models.")
    p_run.add_argument("--no-save", action="store_true", help="Do not write report artifacts to disk.")

    # ── benchmark ───────────────────────────────────────────────────────────
    p_bench = sub.add_parser("benchmark", help="Run multi-configuration comparative benchmarks.")
    p_bench.add_argument(
        "--component",
        required=True,
        choices=["intent", "crawling", "retrieval", "recommendation"],
    )
    p_bench.add_argument("--datasets-dir", default=str(DEFAULT_DATASETS_DIR))
    p_bench.add_argument("--max-cases", type=int, default=None)
    p_bench.add_argument("--output", default=None, help="Optional JSON output file path.")

    # ── compare ─────────────────────────────────────────────────────────────
    p_cmp = sub.add_parser("compare", help="Compare baseline and candidate reports for regressions.")
    p_cmp.add_argument("--baseline", required=True, help="Baseline report JSON path or run_id.")
    p_cmp.add_argument("--candidate", required=True, help="Candidate report JSON path or run_id.")
    p_cmp.add_argument("--reports-dir", default=str(DEFAULT_REPORTS_DIR))
    p_cmp.add_argument("--thresholds", default=None, help="Optional JSON file containing RegressionRule list.")
    p_cmp.add_argument("--max-drop", type=float, default=0.05)
    p_cmp.add_argument("--max-increase", type=float, default=0.05)

    # ── validate-datasets ───────────────────────────────────────────────────
    p_val = sub.add_parser("validate-datasets", help="Validate all versioned datasets and check train/eval leakage.")
    p_val.add_argument("--datasets-dir", default=str(DEFAULT_DATASETS_DIR))

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "validate-datasets":
        ds_dir = Path(args.datasets_dir)
        training_texts = _load_training_texts()
        all_ok = True
        results = []
        for path in sorted(ds_dir.glob("*/*.json")):
            manifest = load_dataset(path)
            res = validate_dataset(
                manifest,
                training_texts=training_texts if manifest.component == EvalComponent.INTENT else None,
            )
            results.append(res.model_dump())
            if not res.valid:
                all_ok = False
        print(json.dumps({"valid": all_ok, "datasets": results}, indent=2, ensure_ascii=False))
        return 0 if all_ok else 2

    if args.command == "compare":
        reports_dir = Path(args.reports_dir)
        base = load_report(args.baseline, reports_dir)
        cand = load_report(args.candidate, reports_dir)
        rules = _load_regression_rules(args.thresholds)
        summary = compare_reports(
            base,
            cand,
            rules=rules,
            default_max_drop=args.max_drop,
            default_max_increase=args.max_increase,
        )
        print(json.dumps(summary.model_dump(mode="json"), indent=2, ensure_ascii=False))
        return 0 if summary.passed else 1

    if args.command == "benchmark":
        cfg = EvalConfig(
            datasets_dir=Path(args.datasets_dir),
            max_cases=args.max_cases,
        )
        out = asyncio.run(run_component_benchmark(EvalComponent(args.component), cfg))
        rendered = json.dumps(out, indent=2, ensure_ascii=False)
        if args.output:
            Path(args.output).write_text(rendered, encoding="utf-8")
        print(rendered)
        return 0

    if args.command == "run":
        components = _parse_components(args.component)
        rules = _load_regression_rules(args.thresholds)
        cfg = EvalConfig(
            datasets_dir=Path(args.datasets_dir),
            reports_dir=Path(args.reports_dir),
            seed=args.seed,
            max_concurrency=args.concurrency,
            max_cases=args.max_cases,
            dry_run=args.dry_run,
            use_live_models=args.use_live_models,
            output_format=args.output_format,
            regression_rules=rules,
        )
        cfg.cost_limits.max_estimated_cost_usd = args.max_cost_usd
        cfg.cost_limits.max_total_tokens = args.max_tokens
        cfg.judge.enabled = bool(args.enable_judge)
        if args.judge_model:
            cfg.judge.model = args.judge_model

        dataset_overrides = {}
        if args.dataset:
            if len(components) != 1:
                parser.error("--dataset can only be used with a single --component")
            dataset_overrides[components[0]] = load_dataset(Path(args.dataset))

        baseline_report = load_report(args.baseline, cfg.reports_dir) if args.baseline else None
        orch = EvaluationOrchestrator(cfg)
        report, written = asyncio.run(
            orch.run(
                components=components,
                dataset_overrides=dataset_overrides,
                baseline_report=baseline_report,
                run_id=args.run_id,
                save_artifacts=not args.no_save,
            )
        )

        if args.output_format == "json":
            print(format_report_json(report))
        else:
            print(format_report_markdown(report))
            if written:
                print("Saved report artifacts:")
                for fmt, p in written.items():
                    print(f"  - {fmt}: {p}")

        if report.regression is not None and not report.regression.passed:
            return 1
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
