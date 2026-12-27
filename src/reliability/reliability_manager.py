"""Conservative operational reliability manager and Phase-5 inference interface."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

VALID_RELIABILITY_STATUSES = {
    "Prediction Available",
    "Low Reliability",
    "Sensor Data Incomplete",
    "Out-of-Distribution Input",
    "Uncertainty Elevated",
    "Insufficient Historical Data",
}


def reliability_output(
    *,
    sample_id: str,
    model_version: str,
    predicted_class: Any,
    class_probabilities: dict[str, float] | None,
    predictive_entropy: float | None = None,
    ensemble_disagreement: float | None = None,
    data_quality_status: str = "complete",
    ood_status: str = "not_assessed",
    reliability_status: str | None = None,
    uncertainty_elevated: bool = False,
    insufficient_history: bool = False,
    abstain_on_low_reliability: bool = False,
) -> dict[str, Any]:
    """Assemble the Phase-5-ready structured reliability output with explicit abstention."""
    incomplete = data_quality_status != "complete"
    is_ood = ood_status in {"out_of_distribution", "unfamiliar"}

    if reliability_status is not None:
        if reliability_status not in VALID_RELIABILITY_STATUSES:
            raise ValueError(f"Invalid reliability_status: {reliability_status}")
        status = reliability_status
    elif incomplete:
        status = "Sensor Data Incomplete"
    elif insufficient_history or class_probabilities is None:
        status = "Insufficient Historical Data"
    elif is_ood:
        status = "Out-of-Distribution Input"
    elif uncertainty_elevated:
        status = "Uncertainty Elevated"
    else:
        status = "Prediction Available"

    available = status == "Prediction Available" or (
        status in {"Low Reliability", "Uncertainty Elevated"} and not abstain_on_low_reliability
    )
    if incomplete or is_ood or insufficient_history or class_probabilities is None:
        available = False

    return {
        "sample_id": sample_id,
        "model_version": model_version,
        "predicted_class": predicted_class if available else None,
        "class_probabilities": class_probabilities if available else None,
        "predictive_entropy": predictive_entropy,
        "ensemble_disagreement": ensemble_disagreement,
        "data_quality_status": data_quality_status,
        "ood_status": ood_status,
        "reliability_status": status,
        "prediction_available": bool(available),
    }


def abstain_by_threshold(probabilities: np.ndarray, threshold: float) -> np.ndarray:
    """Return class 0/1 or -1 abstention; threshold is policy, not validated absent calibration."""
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all() or not 0 <= threshold <= 1:
        raise ValueError("Invalid binary probabilities or threshold")
    out = np.argmax(p, axis=1).astype(int)
    out[np.max(p, axis=1) < threshold] = -1
    return out


def assess_batch_reliability(
    sample_ids: list[str],
    x: pd.DataFrame,
    model: Any,
    *,
    model_version: str,
    ood_flags: np.ndarray | None = None,
    entropies: np.ndarray | None = None,
    disagreements: np.ndarray | None = None,
    entropy_threshold: float = 0.55,
    disagreement_threshold: float = 0.25,
) -> list[dict[str, Any]]:
    """Build structured reliability records for a batch of input rows."""
    if len(sample_ids) != len(x):
        raise ValueError("sample_ids length must match input rows")
    incomplete_mask = x.isna().any(axis=1).to_numpy()
    probs_all = (
        model.predict_proba(x)
        if hasattr(model, "predict_proba") and not incomplete_mask.any()
        else None
    )
    preds_all = model.predict(x) if not incomplete_mask.any() else None

    records: list[dict[str, Any]] = []
    for i, sid in enumerate(sample_ids):
        if incomplete_mask[i]:
            records.append(
                reliability_output(
                    sample_id=sid,
                    model_version=model_version,
                    predicted_class=None,
                    class_probabilities=None,
                    data_quality_status="incomplete",
                    ood_status="not_assessed",
                )
            )
            continue

        row_df = x.iloc[[i]]
        if probs_all is not None:
            p_vec = np.asarray(probs_all[i], dtype=float)
            p_dict = {"0": float(p_vec[0]), "1": float(p_vec[1])}
            pred_cls = int(preds_all[i])
        elif hasattr(model, "predict_proba"):
            p_vec = np.asarray(model.predict_proba(row_df)[0], dtype=float)
            p_dict = {"0": float(p_vec[0]), "1": float(p_vec[1])}
            pred_cls = int(model.predict(row_df)[0])
        else:
            p_dict = None
            pred_cls = int(model.predict(row_df)[0])

        ent = None if entropies is None else float(entropies[i])
        dis = None if disagreements is None else float(disagreements[i])
        is_ood = False if ood_flags is None else bool(ood_flags[i])
        unc_elevated = (ent is not None and ent > entropy_threshold) or (
            dis is not None and dis > disagreement_threshold
        )

        records.append(
            reliability_output(
                sample_id=sid,
                model_version=model_version,
                predicted_class=pred_cls,
                class_probabilities=p_dict,
                predictive_entropy=ent,
                ensemble_disagreement=dis,
                data_quality_status="complete",
                ood_status="out_of_distribution" if is_ood else "in_distribution",
                uncertainty_elevated=unc_elevated,
            )
        )
    return records
