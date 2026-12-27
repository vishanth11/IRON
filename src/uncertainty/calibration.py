"""Validation-only probability calibration and reliability metrics."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss


def expected_calibration_error(y, p, bins: int = 10) -> float:
    """Compute binned Expected Calibration Error (ECE) on valid [0, 1] probabilities."""
    y_arr = np.asarray(y, dtype=int)
    p_arr = np.asarray(p, dtype=float)
    if len(y_arr) != len(p_arr) or not len(y_arr) or not np.isfinite(p_arr).all() or ((p_arr < 0) | (p_arr > 1)).any():
        raise ValueError("Invalid calibration inputs")
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p_arr >= lo) & ((p_arr < hi) if hi < 1.0 else (p_arr <= hi))
        if mask.any():
            total += float(mask.mean()) * abs(float(y_arr[mask].mean()) - float(p_arr[mask].mean()))
    return float(total)


def reliability_curve_bins(y, p, *, bins: int = 10) -> pd.DataFrame:
    """Return bin-level predicted probability vs observed positive fraction."""
    y_arr = np.asarray(y, dtype=int)
    p_arr = np.asarray(p, dtype=float)
    if len(y_arr) != len(p_arr) or not len(y_arr) or not np.isfinite(p_arr).all():
        raise ValueError("Invalid reliability curve inputs")
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows: list[dict[str, Any]] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p_arr >= lo) & ((p_arr < hi) if hi < 1.0 else (p_arr <= hi))
        if mask.any():
            rows.append(
                {
                    "bin_lower": float(lo),
                    "bin_upper": float(hi),
                    "count": int(mask.sum()),
                    "positive_count": int(y_arr[mask].sum()),
                    "mean_predicted_prob": float(p_arr[mask].mean()),
                    "observed_positive_fraction": float(y_arr[mask].mean()),
                }
            )
    return pd.DataFrame(rows)


def calibration_summary(y, p) -> dict[str, Any]:
    """Summarize Brier score and 10-bin ECE without claiming calibrated confidence."""
    y_arr = np.asarray(y, dtype=int)
    p_arr = np.asarray(p, dtype=float)
    if len(y_arr) != len(p_arr) or not len(y_arr) or not np.isfinite(p_arr).all():
        raise ValueError("Invalid calibration summary inputs")
    return {
        "brier_score": float(brier_score_loss(y_arr, p_arr)),
        "expected_calibration_error_10_bins": expected_calibration_error(y_arr, p_arr, bins=10),
        "n": int(len(y_arr)),
        "positive_count": int(np.sum(y_arr == 1)),
    }


def fit_validation_calibrator(
    y_val,
    probs_val,
    *,
    method: str = "platt",
    min_positives: int = 10,
) -> dict[str, Any]:
    """Fit post-hoc calibration strictly on validation data when positive support suffices."""
    y_arr = np.asarray(y_val, dtype=int)
    p_arr = np.asarray(probs_val, dtype=float)
    if len(y_arr) != len(p_arr) or not len(y_arr):
        raise ValueError("Validation labels and probabilities must be aligned and nonempty")
    if method not in {"platt", "isotonic"}:
        raise ValueError("method must be 'platt' or 'isotonic'")
    if not np.isfinite(p_arr).all() or ((p_arr < 0) | (p_arr > 1)).any():
        raise ValueError("Probabilities must be finite and within [0, 1]")

    n_pos = int(np.sum(y_arr == 1))
    n_neg = int(np.sum(y_arr == 0))
    pre = calibration_summary(y_arr, p_arr)
    if n_pos < min_positives or n_neg < min_positives or len(np.unique(y_arr)) < 2:
        return {
            "status": "not_fitted_insufficient_class_support",
            "method": method,
            "min_positives_required": int(min_positives),
            "observed_positives": n_pos,
            "observed_negatives": n_neg,
            "calibrator": None,
            "pre_calibration": pre,
            "post_calibration": None,
            "calibrated_probabilities": None,
            "reason": f"Only {n_pos} positive validation examples (< {min_positives}); post-hoc calibration would overfit.",
        }

    if method == "platt":
        clipped = np.clip(p_arr, 1e-6, 1.0 - 1e-6)
        logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
        cal = LogisticRegression(C=1.0, max_iter=1000)
        cal.fit(logits, y_arr)
        calibrated = cal.predict_proba(logits)[:, 1]
    else:
        cal = IsotonicRegression(out_of_bounds="clip")
        cal.fit(p_arr, y_arr)
        calibrated = np.asarray(cal.predict(p_arr), dtype=float)

    post = calibration_summary(y_arr, calibrated)
    return {
        "status": "fitted_on_validation",
        "method": method,
        "min_positives_required": int(min_positives),
        "observed_positives": n_pos,
        "observed_negatives": n_neg,
        "calibrator": cal,
        "pre_calibration": pre,
        "post_calibration": post,
        "calibrated_probabilities": calibrated,
        "reason": None,
    }
