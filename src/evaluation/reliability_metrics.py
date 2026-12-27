"""Summary metrics for operational reliability and abstention policies."""
from __future__ import annotations

from collections import Counter
from typing import Any

import pandas as pd


def summarize_reliability_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize reliability status counts and prediction availability rates."""
    if not records:
        raise ValueError("records must be nonempty")
    status_counts = Counter(str(r.get("reliability_status", "unknown")) for r in records)
    available_count = sum(1 for r in records if bool(r.get("prediction_available")))
    ood_count = sum(1 for r in records if r.get("ood_status") in {"out_of_distribution", "unfamiliar"})
    incomplete_count = sum(1 for r in records if r.get("data_quality_status") != "complete")
    total = len(records)
    return {
        "total_samples": total,
        "prediction_available_count": available_count,
        "prediction_available_rate": float(available_count / total),
        "abstained_count": total - available_count,
        "abstained_rate": float((total - available_count) / total),
        "ood_flagged_count": ood_count,
        "incomplete_count": incomplete_count,
        "status_counts": dict(status_counts),
    }


def reliability_records_to_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert structured reliability outputs into a flat tabular summary."""
    rows = []
    for r in records:
        probs = r.get("class_probabilities") or {}
        rows.append(
            {
                "sample_id": r["sample_id"],
                "model_version": r["model_version"],
                "predicted_class": r["predicted_class"],
                "prob_positive": probs.get("1"),
                "predictive_entropy": r.get("predictive_entropy"),
                "ensemble_disagreement": r.get("ensemble_disagreement"),
                "data_quality_status": r.get("data_quality_status"),
                "ood_status": r.get("ood_status"),
                "reliability_status": r.get("reliability_status"),
                "prediction_available": r.get("prediction_available"),
            }
        )
    return pd.DataFrame(rows)
