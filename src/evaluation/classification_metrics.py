"""Binary classification metrics with explicit unavailable-value handling."""
from __future__ import annotations

from typing import Any
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_recall_fscore_support,
                             precision_score, recall_score, roc_auc_score)


def calculate_binary_metrics(y_true, y_pred, scores=None) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = map(int, cm.ravel())
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], average=None, zero_division=0)
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "per_class": {"no_recorded_alarm_trip": {"precision": float(precision[0]), "recall": float(recall[0]),
                                                       "f1": float(f1[0]), "support": int(support[0])},
                      "recorded_alarm_trip": {"precision": float(precision[1]), "recall": float(recall[1]),
                                               "f1": float(f1[1]), "support": int(support[1])}},
        "confusion_matrix_labels_0_1": cm.tolist(),
        "true_negative": tn, "false_positive": fp, "false_negative": fn, "true_positive": tp,
        "specificity": None if tn + fp == 0 else float(tn / (tn + fp)),
    }
    if scores is not None and len(np.unique(y_true)) == 2:
        scores = np.asarray(scores)
        result["roc_auc"] = float(roc_auc_score(y_true, scores))
        result["pr_auc_average_precision"] = float(average_precision_score(y_true, scores))
    else:
        result["roc_auc"] = None
        result["pr_auc_average_precision"] = None
    return result
