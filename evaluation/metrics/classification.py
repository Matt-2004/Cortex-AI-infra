"""Classification metrics for Intent Evaluation (Scikit-learn with exact pure-Python fallback)."""

from __future__ import annotations

from typing import Any, Sequence


def expected_calibration_error(
    confidences: Sequence[float],
    correct: Sequence[bool],
    *,
    num_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) in [0.0, 1.0] (lower is better)."""
    n = len(confidences)
    if n == 0 or len(correct) != n:
        return 0.0
    bins: list[list[tuple[float, float]]] = [[] for _ in range(max(1, num_bins))]
    for conf, ok in zip(confidences, correct):
        c = max(0.0, min(1.0, float(conf)))
        idx = min(num_bins - 1, int(c * num_bins))
        bins[idx].append((c, 1.0 if ok else 0.0))

    ece = 0.0
    for bucket in bins:
        if not bucket:
            continue
        avg_conf = sum(c for c, _ in bucket) / len(bucket)
        avg_acc = sum(a for _, a in bucket) / len(bucket)
        ece += (len(bucket) / n) * abs(avg_acc - avg_conf)
    return round(ece, 4)


def _compute_pure_python(
    y_true: list[str],
    y_pred: list[str],
    labels: list[str],
) -> dict[str, Any]:
    label_to_idx = {lbl: i for i, lbl in enumerate(labels)}
    size = len(labels)
    cm = [[0 for _ in range(size)] for _ in range(size)]
    for t, p in zip(y_true, y_pred):
        if t in label_to_idx and p in label_to_idx:
            cm[label_to_idx[t]][label_to_idx[p]] += 1

    total = len(y_true)
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    accuracy = (correct / total) if total else 0.0

    per_class: dict[str, dict[str, float]] = {}
    supports: list[int] = []
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []

    for i, lbl in enumerate(labels):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(size) if r != i)
        fn = sum(cm[i][c] for c in range(size) if c != i)
        support = tp + fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[lbl] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": float(support),
        }
        supports.append(support)
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)

    present_indices = [i for i, s in enumerate(supports) if s > 0]
    denom = len(present_indices) or 1
    macro_p = sum(precisions[i] for i in present_indices) / denom
    macro_r = sum(recalls[i] for i in present_indices) / denom
    macro_f1 = sum(f1s[i] for i in present_indices) / denom

    total_support = sum(supports) or 1
    weighted_f1 = sum(f1s[i] * supports[i] for i in range(size)) / total_support

    return {
        "backend": "pure_python",
        "accuracy": round(accuracy, 4),
        "precision_macro": round(macro_p, 4),
        "recall_macro": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": per_class,
        "labels": labels,
        "confusion_matrix": cm,
    }


def compute_classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    *,
    labels: Sequence[str] | None = None,
    confidences: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Compute standard multi-class classification metrics using scikit-learn when available."""
    yt = [str(v) for v in y_true]
    yp = [str(v) for v in y_pred]
    if labels is not None:
        ordered_labels = list(dict.fromkeys(str(x) for x in labels))
        for val in yt + yp:
            if val not in ordered_labels:
                ordered_labels.append(val)
    else:
        ordered_labels = sorted(set(yt) | set(yp))

    if not yt:
        return {
            "backend": "empty",
            "accuracy": 0.0,
            "precision_macro": 0.0,
            "recall_macro": 0.0,
            "macro_f1": 0.0,
            "weighted_f1": 0.0,
            "per_class": {},
            "labels": ordered_labels,
            "confusion_matrix": [],
            "ece": 0.0,
            "incorrect_routing_rate": 0.0,
        }

    result: dict[str, Any]
    try:
        from sklearn.metrics import (
            accuracy_score,
            confusion_matrix,
            precision_recall_fscore_support,
        )

        acc = float(accuracy_score(yt, yp))
        p_arr, r_arr, f1_arr, sup_arr = precision_recall_fscore_support(
            yt, yp, labels=ordered_labels, zero_division=0
        )
        present = [i for i, s in enumerate(sup_arr) if int(s) > 0]
        macro_p = float(sum(p_arr[i] for i in present) / len(present)) if present else 0.0
        macro_r = float(sum(r_arr[i] for i in present) / len(present)) if present else 0.0
        macro_f1 = float(sum(f1_arr[i] for i in present) / len(present)) if present else 0.0
        _, _, weighted_f1, _ = precision_recall_fscore_support(
            yt, yp, labels=ordered_labels, average="weighted", zero_division=0
        )
        cm = confusion_matrix(yt, yp, labels=ordered_labels).tolist()
        per_class = {
            lbl: {
                "precision": round(float(p_arr[i]), 4),
                "recall": round(float(r_arr[i]), 4),
                "f1": round(float(f1_arr[i]), 4),
                "support": float(sup_arr[i]),
            }
            for i, lbl in enumerate(ordered_labels)
        }
        result = {
            "backend": "scikit-learn",
            "accuracy": round(acc, 4),
            "precision_macro": round(macro_p, 4),
            "recall_macro": round(macro_r, 4),
            "macro_f1": round(macro_f1, 4),
            "weighted_f1": round(float(weighted_f1), 4),
            "per_class": per_class,
            "labels": ordered_labels,
            "confusion_matrix": cm,
        }
    except ImportError:
        result = _compute_pure_python(yt, yp, ordered_labels)

    correct_flags = [t == p for t, p in zip(yt, yp)]
    result["incorrect_routing_rate"] = round(1.0 - result["accuracy"], 4)
    if confidences is not None and len(confidences) == len(yt):
        result["ece"] = expected_calibration_error(confidences, correct_flags)
    else:
        result["ece"] = None
    return result
