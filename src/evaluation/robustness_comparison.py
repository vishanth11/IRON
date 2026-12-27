"""Cross-modality and cross-model robustness comparison helpers."""
from __future__ import annotations

import pandas as pd


def compare_model_robustness(stress_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize degradation across models and modalities from stress-test outputs."""
    required = {"model_id", "modality", "category", "scenario", "status"}
    missing = sorted(required - set(stress_df.columns))
    if missing:
        raise ValueError(f"Stress results missing required columns: {missing}")

    rows = []
    for (model_id, modality), grp in stress_df.groupby(["model_id", "modality"], sort=False):
        clean_rows = grp[grp["scenario"] == "clean"]
        clean_f1 = float(clean_rows["macro_f1"].iloc[0]) if not clean_rows.empty else None
        clean_bal = float(clean_rows["balanced_accuracy"].iloc[0]) if not clean_rows.empty else None

        scored_perturb = grp[(grp["scenario"] != "clean") & (grp["status"].str.startswith("scored"))]
        abstained = grp[grp["status"] == "abstain_incomplete_input"]

        noise_rows = scored_perturb[scored_perturb["category"] == "noise"]
        drift_rows = scored_perturb[scored_perturb["category"] == "drift"]
        rows.append(
            {
                "model_id": model_id,
                "modality": modality,
                "clean_macro_f1": clean_f1,
                "clean_balanced_accuracy": clean_bal,
                "worst_noise_macro_f1": float(noise_rows["macro_f1"].min()) if not noise_rows.empty else clean_f1,
                "worst_drift_macro_f1": float(drift_rows["macro_f1"].min()) if not drift_rows.empty else clean_f1,
                "min_consistency_scored": float(scored_perturb["prediction_consistency_vs_clean"].min())
                if not scored_perturb.empty
                else None,
                "abstained_dropout_scenarios": int(len(abstained)),
                "scored_perturbation_scenarios": int(len(scored_perturb)),
            }
        )
    return pd.DataFrame(rows)
