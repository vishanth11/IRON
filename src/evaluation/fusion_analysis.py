"""Paired-population modality deltas for fixed model families."""
from __future__ import annotations

import pandas as pd


def compare_modalities(results: pd.DataFrame) -> pd.DataFrame:
    required = {"model", "modality", "macro_f1", "balanced_accuracy", "false_positive", "model_size_bytes", "latency_median_ms"}
    missing = sorted(required - set(results.columns))
    if missing:
        raise ValueError(f"Comparison results missing fields: {missing}")
    rows = []
    for model, group in results.groupby("model"):
        by_modality = group.set_index("modality")
        if not {"electrical_only", "thermal_only", "multimodal"}.issubset(by_modality.index):
            continue
        individual = by_modality.loc[["electrical_only", "thermal_only"]]
        best = individual.sort_values("macro_f1", ascending=False).iloc[0]
        fused = by_modality.loc["multimodal"]
        rows.append({
            "model": model,
            "best_individual_modality": individual["macro_f1"].idxmax(),
            "best_individual_macro_f1": float(best["macro_f1"]),
            "multimodal_macro_f1": float(fused["macro_f1"]),
            "fusion_macro_f1_delta": float(fused["macro_f1"] - best["macro_f1"]),
            "best_individual_balanced_accuracy": float(best["balanced_accuracy"]),
            "multimodal_balanced_accuracy": float(fused["balanced_accuracy"]),
            "fusion_balanced_accuracy_delta": float(fused["balanced_accuracy"] - best["balanced_accuracy"]),
            "best_individual_false_positive": int(best["false_positive"]),
            "multimodal_false_positive": int(fused["false_positive"]),
            "fusion_model_size_delta_bytes": int(fused["model_size_bytes"] - best["model_size_bytes"]),
            "fusion_latency_delta_ms": float(fused["latency_median_ms"] - best["latency_median_ms"]),
        })
    return pd.DataFrame(rows)
