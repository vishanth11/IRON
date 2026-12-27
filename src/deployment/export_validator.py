"""Numerical consistency and classification agreement validation across exported variants."""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score


def compare_prediction_outputs(
    *,
    variant_name: str,
    ref_preds: np.ndarray,
    ref_probs: np.ndarray,
    cand_preds: np.ndarray,
    cand_probs: np.ndarray,
    y_true: np.ndarray | None = None,
    prob_atol: float = 1e-4,
) -> dict[str, Any]:
    """Measure tensor shape match, class agreement, numerical error, and downstream metrics."""
    rp = np.asarray(ref_preds, dtype=int)
    cp = np.asarray(cand_preds, dtype=int)
    rprob = np.asarray(ref_probs, dtype=float)
    cprob = np.asarray(cand_probs, dtype=float)

    if rp.shape != cp.shape or rprob.shape != cprob.shape:
        raise ValueError(
            f"{variant_name}: shape mismatch preds {cp.shape}!={rp.shape} or probs {cprob.shape}!={rprob.shape}"
        )

    abs_diff = np.abs(rprob - cprob)
    max_abs = float(np.max(abs_diff))
    mean_abs = float(np.mean(abs_diff))
    denom = np.maximum(np.abs(rprob), 1e-8)
    max_rel = float(np.max(abs_diff / denom))
    agreement = float(np.mean(rp == cp))

    per_class_agree = {}
    for cls in sorted(set(rp.tolist())):
        mask = rp == cls
        per_class_agree[str(cls)] = float(np.mean(cp[mask] == cls))

    out: dict[str, Any] = {
        "variant": variant_name,
        "samples_compared": int(len(rp)),
        "output_prob_shape": list(cprob.shape),
        "prediction_agreement": agreement,
        "per_class_agreement": per_class_agree,
        "max_abs_prob_error": max_abs,
        "mean_abs_prob_error": mean_abs,
        "max_relative_error": max_rel,
        "within_tolerance": bool(max_abs <= prob_atol and agreement >= 0.999),
        "tolerance_atol": float(prob_atol),
    }

    if y_true is not None:
        yt = np.asarray(y_true, dtype=int)
        out["macro_f1"] = float(f1_score(yt, cp, average="macro", zero_division=0))
        out["balanced_accuracy"] = float(balanced_accuracy_score(yt, cp)) if len(np.unique(yt)) == 2 else None
        out["positive_recall"] = float(recall_score(yt, cp, pos_label=1, zero_division=0))
        out["negative_recall"] = float(recall_score(yt, cp, pos_label=0, zero_division=0))
    return out
