"""Missing-data stress scenarios and explicit policy evaluation."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.robustness_metrics import binary_robustness_metrics
from src.robustness.sensor_dropout import dropout, temporary_dropout_interval


def inject_random_missingness(
    x: pd.DataFrame,
    columns: list[str],
    *,
    rate: float,
    seed: int = 42,
) -> pd.DataFrame:
    """Inject independent missing values (NaN) at the given rate across specified columns."""
    if not columns or set(columns) - set(x.columns):
        raise ValueError("Missingness columns must exist")
    if not 0.0 <= rate <= 1.0:
        raise ValueError("rate must be in [0, 1]")
    out = x.copy()
    rng = np.random.default_rng(seed)
    for col in columns:
        mask = rng.random(len(x)) < rate
        vals = out[col].to_numpy(dtype=float).copy()
        vals[mask] = np.nan
        out[col] = vals
    return out


def apply_missing_policy(
    x: pd.DataFrame,
    *,
    policy: str,
    train_medians: pd.Series | None = None,
) -> pd.DataFrame:
    """Apply an explicit missing-data handling policy prior to inference."""
    if policy == "raw_nan":
        return x.copy()
    if policy == "median_impute":
        if train_medians is None:
            raise ValueError("train_medians required for median_impute policy")
        return x.fillna(train_medians[x.columns])
    raise ValueError(f"Unsupported missing-data policy: {policy}")


def evaluate_missing_scenario(
    model: Any,
    x_perturbed: pd.DataFrame,
    y_true: pd.Series,
    clean_pred: np.ndarray,
    clean_metrics: dict[str, Any],
    *,
    scenario_name: str,
    policy: str = "raw_nan",
    train_medians: pd.Series | None = None,
) -> dict[str, Any]:
    """Score a missing-data scenario and record explicit abstention if model rejects NaNs."""
    x_eval = apply_missing_policy(x_perturbed, policy=policy, train_medians=train_medians)
    incomplete_rows = int(x_eval.isna().any(axis=1).sum())
    try:
        preds = np.asarray(model.predict(x_eval), dtype=int)
        metrics = binary_robustness_metrics(y_true, preds, clean_metrics)
        return {
            "scenario": scenario_name,
            "missing_policy": policy,
            "incomplete_rows": incomplete_rows,
            "status": "scored" if incomplete_rows == 0 else "scored_with_native_nan_handling",
            "prediction_consistency_vs_clean": float(np.mean(preds == clean_pred)),
            "failure_reason": None,
            **metrics,
        }
    except (ValueError, TypeError) as exc:
        return {
            "scenario": scenario_name,
            "missing_policy": policy,
            "incomplete_rows": incomplete_rows,
            "status": "abstain_incomplete_input",
            "prediction_consistency_vs_clean": None,
            "failure_reason": str(exc)[:240],
        }
