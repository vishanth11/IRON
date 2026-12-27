"""Evaluation metrics for predictive uncertainty and calibration diagnostics."""
from __future__ import annotations

from typing import Any

import numpy as np


def evaluate_uncertainty_separation(
    y_true,
    y_pred,
    entropies,
    disagreement=None,
) -> dict[str, Any]:
    """Compare entropy and disagreement on correct vs misclassified predictions."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    ent = np.asarray(entropies, dtype=float)
    if not (len(yt) == len(yp) == len(ent)) or not len(yt):
        raise ValueError("Aligned nonempty arrays required")

    correct = yt == yp
    incorrect = ~correct
    out: dict[str, Any] = {
        "n_total": int(len(yt)),
        "n_correct": int(correct.sum()),
        "n_incorrect": int(incorrect.sum()),
        "mean_entropy_all": float(np.mean(ent)),
        "mean_entropy_correct": float(np.mean(ent[correct])) if correct.any() else None,
        "mean_entropy_incorrect": float(np.mean(ent[incorrect])) if incorrect.any() else None,
        "max_entropy_observed": float(np.max(ent)),
    }
    if disagreement is not None:
        dis = np.asarray(disagreement, dtype=float)
        if len(dis) != len(yt):
            raise ValueError("disagreement length mismatch")
        out["mean_disagreement_all"] = float(np.mean(dis))
        out["mean_disagreement_correct"] = float(np.mean(dis[correct])) if correct.any() else None
        out["mean_disagreement_incorrect"] = float(np.mean(dis[incorrect])) if incorrect.any() else None
    return out
