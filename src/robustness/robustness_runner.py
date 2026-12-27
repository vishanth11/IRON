"""Controlled, reproducible stress-test suite across modalities and perturbation families."""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.robustness_metrics import binary_robustness_metrics
from src.robustness.missing_data_tests import evaluate_missing_scenario, inject_random_missingness
from src.robustness.noise_injection import continuous_numeric_columns, inject_noise
from src.robustness.sensor_drift import apply_drift
from src.robustness.sensor_dropout import dropout, flip_binary_indicator, temporary_dropout_interval

logger = logging.getLogger(__name__)


def run_model_stress_suite(
    model: Any,
    model_id: str,
    modality: str,
    x_train: pd.DataFrame,
    x_eval: pd.DataFrame,
    y_eval: pd.Series,
    *,
    seed: int = 4204,
) -> pd.DataFrame:
    """Run noise, drift, binary-flip, dropout, and missing-data tests on validation data."""
    if x_eval.empty or len(x_eval) != len(y_eval):
        raise ValueError("x_eval and y_eval must be nonempty and aligned")

    features = list(x_eval.columns)
    cont_cols = continuous_numeric_columns(x_train, features)
    binary_cols = [c for c in features if c not in cont_cols]
    train_medians = x_train[features].median(numeric_only=True)

    clean_pred = np.asarray(model.predict(x_eval), dtype=int)
    clean_metrics = binary_robustness_metrics(y_eval, clean_pred)

    rows: list[dict[str, Any]] = [
        {
            "model_id": model_id,
            "modality": modality,
            "category": "baseline",
            "scenario": "clean",
            "perturbation_level": 0.0,
            "seed": seed,
            "missing_policy": "none",
            "status": "scored",
            "prediction_consistency_vs_clean": 1.0,
            **clean_metrics,
        }
    ]

    if cont_cols:
        for level, kind in [(0.05, "gaussian"), (0.20, "gaussian"), (0.50, "gaussian"), (0.20, "uniform")]:
            xp = inject_noise(
                x_eval, x_train, level=level, kind=kind, seed=seed, columns=cont_cols, exclude_binary=True
            )
            preds = np.asarray(model.predict(xp), dtype=int)
            rows.append(
                {
                    "model_id": model_id,
                    "modality": modality,
                    "category": "noise",
                    "scenario": f"{kind}_{level:.2f}_sd",
                    "perturbation_level": level,
                    "seed": seed,
                    "missing_policy": "none",
                    "status": "scored",
                    "prediction_consistency_vs_clean": float(np.mean(preds == clean_pred)),
                    **binary_robustness_metrics(y_eval, preds, clean_metrics),
                }
            )

        for level, mode in [(0.10, "linear"), (0.30, "linear"), (0.50, "linear"), (0.30, "constant")]:
            xp = apply_drift(
                x_eval, x_train, end_level=level, mode=mode, columns=cont_cols, exclude_binary=True
            )
            preds = np.asarray(model.predict(xp), dtype=int)
            rows.append(
                {
                    "model_id": model_id,
                    "modality": modality,
                    "category": "drift",
                    "scenario": f"{mode}_drift_{level:.2f}_sd",
                    "perturbation_level": level,
                    "seed": seed,
                    "missing_policy": "none",
                    "status": "scored",
                    "prediction_consistency_vs_clean": float(np.mean(preds == clean_pred)),
                    **binary_robustness_metrics(y_eval, preds, clean_metrics),
                }
            )

    for bcol in binary_cols:
        for rate in [0.05, 0.20]:
            xp = flip_binary_indicator(x_eval, bcol, flip_rate=rate, seed=seed)
            preds = np.asarray(model.predict(xp), dtype=int)
            rows.append(
                {
                    "model_id": model_id,
                    "modality": modality,
                    "category": "indicator_flip",
                    "scenario": f"flip_{bcol}_{rate:.2f}",
                    "perturbation_level": rate,
                    "seed": seed,
                    "missing_policy": "none",
                    "status": "scored",
                    "prediction_consistency_vs_clean": float(np.mean(preds == clean_pred)),
                    **binary_robustness_metrics(y_eval, preds, clean_metrics),
                }
            )

    # Channel dropout & missing-data tests (both raw NaN abstention check and explicit median fallback)
    first_cont = cont_cols[0] if cont_cols else features[0]
    thermal_cols = [c for c in features if c.startswith("Overview:")]
    electrical_cols = [c for c in features if not c.startswith("Overview:")]

    dropout_targets: list[tuple[str, list[str]]] = [
        ("single_channel_dropout", [first_cont]),
        ("all_channels_dropout", features),
    ]
    if thermal_cols and electrical_cols:
        dropout_targets.append(("thermal_modality_dropout", thermal_cols))
        dropout_targets.append(("electrical_modality_dropout", electrical_cols))

    for label, cols in dropout_targets:
        raw_dropped = dropout(x_eval, cols, mode="nan")
        rows.append(
            {
                "model_id": model_id,
                "modality": modality,
                "category": "dropout",
                **evaluate_missing_scenario(
                    model, raw_dropped, y_eval, clean_pred, clean_metrics,
                    scenario_name=f"{label}__raw_nan", policy="raw_nan",
                ),
            }
        )
        med_dropped = dropout(x_eval, cols, mode="nan")
        rows.append(
            {
                "model_id": model_id,
                "modality": modality,
                "category": "dropout_median_policy",
                **evaluate_missing_scenario(
                    model, med_dropped, y_eval, clean_pred, clean_metrics,
                    scenario_name=f"{label}__median_impute", policy="median_impute", train_medians=train_medians,
                ),
            }
        )

    # Random missingness and consecutive outage interval
    rand_miss = inject_random_missingness(x_eval, features, rate=0.10, seed=seed)
    rows.append(
        {
            "model_id": model_id,
            "modality": modality,
            "category": "missing_data",
            **evaluate_missing_scenario(
                model, rand_miss, y_eval, clean_pred, clean_metrics,
                scenario_name="random_missing_10pct__raw_nan", policy="raw_nan",
            ),
        }
    )
    rows.append(
        {
            "model_id": model_id,
            "modality": modality,
            "category": "missing_data_median_policy",
            **evaluate_missing_scenario(
                model, rand_miss, y_eval, clean_pred, clean_metrics,
                scenario_name="random_missing_10pct__median_impute", policy="median_impute", train_medians=train_medians,
            ),
        }
    )

    consec_len = min(20, len(x_eval))
    consec_miss = temporary_dropout_interval(x_eval, [first_cont], start_pos=0, length=consec_len, mode="nan")
    rows.append(
        {
            "model_id": model_id,
            "modality": modality,
            "category": "missing_data",
            **evaluate_missing_scenario(
                model, consec_miss, y_eval, clean_pred, clean_metrics,
                scenario_name="consecutive_20_rows_missing__raw_nan", policy="raw_nan",
            ),
        }
    )

    logger.info("Completed %d robustness scenarios for %s", len(rows), model_id)
    return pd.DataFrame(rows)
