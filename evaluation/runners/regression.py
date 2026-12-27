"""Baseline vs candidate comparison and configurable regression detection."""

from __future__ import annotations

from typing import Sequence

from evaluation.config import RegressionRule
from evaluation.schemas.report import EvalReport, RegressionCheckResult, RegressionSummary

# Lower-is-better metric suffixes used for automatic direction inference when no explicit rule is given
_LOWER_IS_BETTER_TOKENS = (
    "latency",
    "error",
    "rate_invalid",
    "invalid_",
    "hallucination",
    "incorrect_",
    "stale_",
    "timeout",
    "ece",
    "duplicate_",
    "unauthorized_",
    "cost",
    "memory",
)


def _infer_direction(metric_key: str) -> str:
    low = metric_key.lower()
    if any(tok in low for tok in _LOWER_IS_BETTER_TOKENS):
        return "lower_is_better"
    return "higher_is_better"


def compare_reports(
    baseline: EvalReport,
    candidate: EvalReport,
    *,
    rules: Sequence[RegressionRule] = (),
    default_max_drop: float = 0.05,
    default_max_increase: float = 0.05,
) -> RegressionSummary:
    """Compare measured metrics across two EvalReports and detect regressions."""
    base_flat = baseline.flat_measured_metrics()
    cand_flat = candidate.flat_measured_metrics()
    rule_by_key = {r.metric: r for r in rules}

    all_keys = sorted(set(base_flat.keys()) | set(cand_flat.keys()) | set(rule_by_key.keys()))
    checks: list[RegressionCheckResult] = []
    critical_failures = 0
    warnings = 0

    for full_key in all_keys:
        if "." in full_key:
            comp, m_name = full_key.split(".", 1)
        else:
            comp, m_name = "global", full_key

        b_val = base_flat.get(full_key)
        c_val = cand_flat.get(full_key)
        delta = round(c_val - b_val, 6) if (b_val is not None and c_val is not None) else None

        rule = rule_by_key.get(full_key) or rule_by_key.get(m_name)
        direction = rule.direction if rule else _infer_direction(m_name)
        is_critical = rule.critical if rule else False

        passed = True
        reason: str | None = None

        if rule is not None:
            if c_val is None:
                passed = False
                reason = f"Metric '{full_key}' is missing/unavailable in candidate report."
            else:
                if rule.min_value is not None and c_val < rule.min_value:
                    passed = False
                    reason = f"{c_val:.4f} < min_value {rule.min_value:.4f}"
                elif rule.max_value is not None and c_val > rule.max_value:
                    passed = False
                    reason = f"{c_val:.4f} > max_value {rule.max_value:.4f}"
                elif delta is not None:
                    if direction == "higher_is_better" and rule.max_drop is not None and (-delta) > rule.max_drop:
                        passed = False
                        reason = f"Dropped by {-delta:.4f} (allowed max_drop={rule.max_drop:.4f})"
                    elif direction == "lower_is_better" and rule.max_increase is not None and delta > rule.max_increase:
                        passed = False
                        reason = f"Increased by {delta:.4f} (allowed max_increase={rule.max_increase:.4f})"
        elif delta is not None:
            # Advisory comparison against default tolerance when no explicit gate rule is configured
            if direction == "higher_is_better" and (-delta) > default_max_drop:
                passed = False
                reason = f"Dropped by {-delta:.4f} vs baseline {b_val:.4f}"
            elif direction == "lower_is_better" and delta > default_max_increase and "ms" not in m_name and "rps" not in m_name:
                passed = False
                reason = f"Increased by {delta:.4f} vs baseline {b_val:.4f}"

        if not passed:
            if is_critical:
                critical_failures += 1
            else:
                warnings += 1

        checks.append(
            RegressionCheckResult(
                component=comp,
                metric=m_name,
                baseline_value=b_val,
                candidate_value=c_val,
                delta=delta,
                passed=passed,
                critical=is_critical,
                reason=reason,
            )
        )

    return RegressionSummary(
        baseline_run_id=baseline.run_id,
        candidate_run_id=candidate.run_id,
        passed=(critical_failures == 0),
        critical_failures=critical_failures,
        warnings=warnings,
        checks=checks,
    )
