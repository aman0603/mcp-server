"""Document classification metrics: accuracy, precision, recall, macro-F1, confusion matrix."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


def compute_classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: list[str] | None = None,
) -> dict[str, Any]:
    """Compute accuracy, macro/weighted precision/recall/F1, and confusion matrix."""
    if not y_true or len(y_true) != len(y_pred):
        return {
            "accuracy": 0.0,
            "macro_precision": 0.0,
            "macro_recall": 0.0,
            "macro_f1": 0.0,
            "labels": labels or [],
            "confusion_matrix": [],
            "per_class": {},
        }

    resolved_labels = labels or sorted(set(y_true) | set(y_pred))
    acc = float(accuracy_score(y_true, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=resolved_labels, average="macro", zero_division=0
    )
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true, y_pred, labels=resolved_labels, average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=resolved_labels).tolist()

    per_class = {
        label: {
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "f1": round(float(f1), 4),
            "support": int(sup),
        }
        for label, p, r, f1, sup in zip(
            resolved_labels, p_cls, r_cls, f1_cls, sup_cls, strict=True
        )
    }

    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "labels": resolved_labels,
        "confusion_matrix": cm,
        "per_class": per_class,
    }
