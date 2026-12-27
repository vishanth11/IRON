"""Configured prediction abstention policies and selective evaluation."""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


def evaluate_abstention_policy(
    y_true,
    probabilities: np.ndarray,
    *,
    min_confidence: float = 0.60,
    max_entropy: float | None = None,
    ood_mask: np.ndarray | None = None,
    incomplete_mask: np.ndarray | None = None,
    entropies: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate coverage and selective classification performance under configured policy gates.

    Note: Policy thresholds are operational configurations, not experimentally validated
    reliability cutoffs unless calibrated on adequate positive validation support.
    """
    yt = np.asarray(y_true, dtype=int)
    probs = np.asarray(probabilities, dtype=float)
    if probs.ndim != 2 or len(probs) != len(yt) or not len(yt):
        raise ValueError("Aligned nonempty labels and 2D probabilities required")
    if not 0.0 <= min_confidence <= 1.0:
        raise ValueError("min_confidence must be in [0, 1]")

    n = len(yt)
    max_p = np.max(probs, axis=1)
    abstain = max_p < min_confidence
    reasons = np.where(abstain, "low_model_score", "accepted")

    if max_entropy is not None and entropies is not None:
        ent = np.asarray(entropies, dtype=float)
        ent_mask = ent > max_entropy
        reasons = np.where(ent_mask & ~abstain, "uncertainty_elevated", reasons)
        abstain = abstain | ent_mask
    if ood_mask is not None:
        om = np.asarray(ood_mask, dtype=bool)
        reasons = np.where(om, "out_of_distribution", reasons)
        abstain = abstain | om
    if incomplete_mask is not None:
        im = np.asarray(incomplete_mask, dtype=bool)
        reasons = np.where(im, "sensor_data_incomplete", reasons)
        abstain = abstain | im

    accepted = ~abstain
    coverage = float(np.mean(accepted))
    preds = np.argmax(probs, axis=1)

    if accepted.any():
        yt_acc = yt[accepted]
        yp_acc = preds[accepted]
        sel_acc = float(accuracy_score(yt_acc, yp_acc))
        sel_macro_f1 = float(f1_score(yt_acc, yp_acc, average="macro", zero_division=0))
        sel_bal_acc = (
            float(balanced_accuracy_score(yt_acc, yp_acc))
            if len(np.unique(yt_acc)) == 2
            else None
        )
    else:
        sel_acc = None
        sel_macro_f1 = None
        sel_bal_acc = None

    reason_counts = {
        str(k): int(np.sum(reasons == k))
        for k in np.unique(reasons)
    }
    return {
        "n_total": int(n),
        "n_accepted": int(np.sum(accepted)),
        "n_abstained": int(np.sum(abstain)),
        "coverage": coverage,
        "abstention_rate": float(1.0 - coverage),
        "selective_accuracy": sel_acc,
        "selective_macro_f1": sel_macro_f1,
        "selective_balanced_accuracy": sel_bal_acc,
        "accepted_positives": int(np.sum(yt[accepted] == 1)) if accepted.any() else 0,
        "abstained_positives": int(np.sum(yt[abstain] == 1)) if abstain.any() else 0,
        "reason_counts": reason_counts,
        "policy_note": "Configured operational policy; not experimentally validated on sparse positives.",
    }
