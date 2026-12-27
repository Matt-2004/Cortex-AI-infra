"""JSON, Markdown, and HTML evaluation report formatters."""

from __future__ import annotations

import html
import json
from pathlib import Path

from evaluation.schemas.report import EvalReport, MetricStatus


def format_report_json(report: EvalReport) -> str:
    return json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False)


def format_report_markdown(report: EvalReport) -> str:
    lines: list[str] = [
        f"# Cortex AI Evaluation Report (`{report.run_id}`)",
        "",
        f"- **Timestamp:** `{report.timestamp}`",
        f"- **Git Commit:** `{report.git_commit}`",
        f"- **Total Tokens:** `{report.total_tokens_and_cost.total_tokens}` ({report.total_tokens_and_cost.status.value})",
        f"- **Estimated Cost:** `${report.total_tokens_and_cost.estimated_cost_usd:.6f}` ({report.total_tokens_and_cost.status.value})",
        f"- **Overall Latency:** P50 `{report.total_latency.p50_ms} ms` | P95 `{report.total_latency.p95_ms} ms` | P99 `{report.total_latency.p99_ms} ms`",
        "",
    ]

    if report.model_versions:
        lines.append("## Model & Prompt Versions")
        for k, v in report.model_versions.items():
            lines.append(f"- Model `{k}`: `{v}`")
        for k, v in report.prompt_versions.items():
            lines.append(f"- Prompt `{k}`: `{v}`")
        lines.append("")

    if report.regression is not None:
        reg = report.regression
        badge = "PASSED" if reg.passed else "FAILED"
        lines.extend(
            [
                f"## Baseline Comparison ({badge})",
                f"- Baseline: `{reg.baseline_run_id}` → Candidate: `{reg.candidate_run_id}`",
                f"- Critical Failures: `{reg.critical_failures}` | Advisory Warnings: `{reg.warnings}`",
                "",
                "| Component | Metric | Baseline | Candidate | Delta | Status | Notes |",
                "|---|---|---:|---:|---:|---|---|",
            ]
        )
        for chk in reg.checks:
            b_s = f"{chk.baseline_value:.4f}" if chk.baseline_value is not None else "n/a"
            c_s = f"{chk.candidate_value:.4f}" if chk.candidate_value is not None else "n/a"
            d_s = f"{chk.delta:+.4f}" if chk.delta is not None else "n/a"
            st = "PASS" if chk.passed else ("CRITICAL FAIL" if chk.critical else "WARN")
            lines.append(f"| {chk.component} | `{chk.metric}` | {b_s} | {c_s} | {d_s} | {st} | {chk.reason or ''} |")
        lines.append("")

    lines.append("## Component Summaries")
    lines.append("")
    lines.append("| Component | Status | Sample Size | Passed | Failed | Skipped | P50 Latency (ms) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for name, comp in report.components.items():
        lines.append(
            f"| `{name}` | `{comp.status.value}` | {comp.sample_size} | {comp.passed_cases} | "
            f"{comp.failed_cases_count} | {comp.skipped_cases_count} | {comp.latency.p50_ms} |"
        )
    lines.append("")

    for name, comp in report.components.items():
        lines.append(f"### Component: `{name}` (`{comp.status.value}`)")
        if comp.blocker_reason:
            lines.append(f"> **Blocker / Note:** {comp.blocker_reason}")
        if comp.dataset_name:
            lines.append(
                f"- Dataset: `{comp.dataset_name}` (v`{comp.dataset_version}`) | Sources: `{comp.dataset_sources}`"
            )
        lines.append("")
        if comp.metrics:
            lines.append("| Metric | Value | Provenance | Unit / Notes |")
            lines.append("|---|---:|---|---|")
            for m_name, entry in comp.metrics.items():
                val_str = f"{entry.value:.4f}" if entry.value is not None else "n/a"
                note = " ".join(x for x in (entry.unit, entry.reason) if x)
                lines.append(f"| `{m_name}` | {val_str} | `{entry.status.value}` | {note} |")
            lines.append("")

        if comp.failed_cases:
            lines.append(f"#### Failed Cases ({len(comp.failed_cases)})")
            for fc in comp.failed_cases[:10]:
                lines.append(f"- **`{fc.case_id}`** ({fc.category or 'general'}): {fc.failure_reason or fc.error or 'Failed'}")
            lines.append("")

    return "\n".join(lines).strip() + "\n"


def format_report_html(report: EvalReport) -> str:
    md_escaped = html.escape(format_report_markdown(report))
    rows = []
    for name, comp in report.components.items():
        badge_color = {
            MetricStatus.MEASURED: "#16a34a",
            MetricStatus.ESTIMATED: "#d97706",
            MetricStatus.SKIPPED: "#64748b",
            MetricStatus.UNAVAILABLE: "#dc2626",
        }.get(comp.status, "#334155")
        rows.append(
            f"<tr><td><code>{html.escape(name)}</code></td>"
            f"<td><span style='color:{badge_color};font-weight:700'>{html.escape(comp.status.value)}</span></td>"
            f"<td>{comp.sample_size}</td><td>{comp.passed_cases}</td>"
            f"<td>{comp.failed_cases_count}</td><td>{comp.latency.p50_ms} ms</td></tr>"
        )
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>Cortex AI Evaluation Report — {html.escape(report.run_id)}</title>"
        "<style>body{font-family:system-ui,sans-serif;max-width:1080px;margin:2rem auto;padding:0 1rem;color:#0f172a;}"
        "table{border-collapse:collapse;width:100%;margin:1rem 0;}th,td{border:1px solid #cbd5e1;padding:8px 10px;text-align:left;}"
        "th{background:#f8fafc;}pre{background:#f8fafc;border:1px solid #e2e8f0;padding:1rem;overflow-x:auto;}</style>"
        f"</head><body><h1>Cortex AI Evaluation Report ({html.escape(report.run_id)})</h1>"
        f"<p>Timestamp: <code>{html.escape(report.timestamp)}</code> | Git: <code>{html.escape(report.git_commit)}</code></p>"
        "<table><thead><tr><th>Component</th><th>Status</th><th>Samples</th><th>Passed</th><th>Failed</th><th>P50 Latency</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
        f"<h2>Full Markdown Breakdown</h2><pre>{md_escaped}</pre></body></html>"
    )


def save_report(
    report: EvalReport,
    output_dir: Path,
    *,
    output_format: str = "all",
    name_prefix: str | None = None,
) -> dict[str, Path]:
    """Persist report artifacts in JSON, Markdown, and/or HTML formats."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = name_prefix or report.run_id
    written: dict[str, Path] = {}

    if output_format in ("json", "all"):
        p = output_dir / f"{stem}.json"
        p.write_text(format_report_json(report), encoding="utf-8")
        written["json"] = p
    if output_format in ("markdown", "all"):
        p = output_dir / f"{stem}.md"
        p.write_text(format_report_markdown(report), encoding="utf-8")
        written["markdown"] = p
    if output_format in ("html", "all"):
        p = output_dir / f"{stem}.html"
        p.write_text(format_report_html(report), encoding="utf-8")
        written["html"] = p
    return written
