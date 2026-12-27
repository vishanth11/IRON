"""Artifact-backed data loaders and interactive helpers for the IRON dashboard."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.acquisition.dataset_adapter import EXPECTED_FILES, expected_file_status
from src.interpretability.local_explanations import explain_prediction
from src.reliability.reliability_manager import reliability_output
from src.robustness.noise_injection import continuous_numeric_columns, inject_noise
from src.robustness.sensor_drift import apply_drift
from src.robustness.sensor_dropout import dropout
from src.evaluation.robustness_metrics import binary_robustness_metrics
from src.uncertainty.entropy import predictive_entropy


def _read_json(path: Path) -> dict[str, Any] | list[Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    return pd.read_csv(path)


def get_dataset_overview(root: str | Path = ".") -> dict[str, Any]:
    """Return actual raw-file status, sizes, and paired modality counts."""
    r = Path(root)
    raw_dir = r / "data" / "raw" / "distributed_transformer_monitoring"
    file_status = expected_file_status(raw_dir)
    file_sizes = {
        name: (raw_dir / name).stat().st_size if (raw_dir / name).is_file() else 0
        for name in EXPECTED_FILES
    }
    manifest = _read_json(r / "reports" / "paired_population_manifest.json")
    quality = _read_json(r / "reports" / "dataset_quality.json")
    schema = _read_json(r / "reports" / "dataset_schema.json")

    electrical_available = all(file_status.get(f) == "available" for f in [
        "CurrentVoltage.csv", "Power.csv", "PowerFactor.csv", "TotalPower.csv"
    ])
    thermal_available = file_status.get("Overview.csv") == "available"
    paired_count = manifest.get("paired_population_rows", 0) if isinstance(manifest, dict) else 0

    return {
        "file_status": file_status,
        "file_sizes_bytes": file_sizes,
        "electrical_status": "Available" if electrical_available else "Missing",
        "thermal_status": "Available" if thermal_available else "Missing",
        "paired_multimodal_records": int(paired_count),
        "manifest": manifest,
        "quality": quality,
        "schema": schema,
    }


def get_phase3_artifacts(root: str | Path = ".") -> dict[str, Any]:
    """Load Phase 3 experiment registry, model comparison, fusion comparison, and metadata."""
    r = Path(root)
    exp = r / "reports" / "experiments"
    return {
        "registry": _read_csv(exp / "experiment_registry.csv"),
        "model_comparison": _read_csv(exp / "model_comparison.csv"),
        "fusion_comparison": _read_csv(exp / "fusion_comparison.csv"),
        "training_history": _read_csv(exp / "training_history.csv"),
        "metadata": _read_json(exp / "experiment_metadata.json"),
        "final_test": _read_json(exp / "final_test_metrics.json"),
        "selected_models": sorted(p.name for p in (r / "models" / "selected").glob("*"))
        if (r / "models" / "selected").is_dir()
        else [],
    }


def get_phase4_artifacts(root: str | Path = ".") -> dict[str, Any]:
    """Load Phase 4 explainability, robustness, uncertainty, shift, OOD, and reliability outputs."""
    r = Path(root)
    p4 = r / "reports" / "phase4"
    return {
        "summary": _read_json(p4 / "phase4_summary.json"),
        "registry": _read_csv(p4 / "phase4_experiment_registry.csv"),
        "perm_thermal": _read_csv(p4 / "explainability" / "thermal_logistic_permutation.csv"),
        "coef_thermal": _read_csv(p4 / "explainability" / "thermal_logistic_coefficients.csv"),
        "perm_multimodal": _read_csv(p4 / "explainability" / "multimodal_logistic_permutation.csv"),
        "shap_multimodal": _read_csv(p4 / "explainability" / "multimodal_logistic_exact_linear_shap.csv"),
        "grouped_multimodal": _read_csv(p4 / "explainability" / "multimodal_grouped_permutation.csv"),
        "high_corr_pairs": _read_csv(p4 / "explainability" / "high_correlation_pairs_abs_0_90.csv"),
        "stress_results": _read_csv(p4 / "robustness" / "validation_stress_results.csv"),
        "robustness_comparison": _read_csv(p4 / "robustness" / "robustness_comparison_summary.csv"),
        "calibration_summary": _read_json(p4 / "uncertainty" / "calibration_summary.json"),
        "calibration_table": _read_csv(p4 / "uncertainty" / "model_calibration_and_entropy_summary.csv"),
        "uncertainty_rows": _read_csv(p4 / "uncertainty" / "validation_probability_and_ensemble_analysis.csv"),
        "prob_vs_error": _read_csv(p4 / "uncertainty" / "probability_vs_error_bins.csv"),
        "shift_train_val": _read_csv(p4 / "distribution_shift" / "train_vs_validation_feature_shift.csv"),
        "ood_summary": _read_json(p4 / "ood_detection" / "summary.json"),
        "ood_rows": _read_csv(p4 / "ood_detection" / "validation_thermal_ood_scores.csv"),
        "reliability_rows": _read_csv(p4 / "statistical_analysis" / "validation_reliability_outputs.csv"),
        "reliability_summary": _read_json(p4 / "statistical_analysis" / "validation_reliability_summary.json"),
        "bootstrap_summary": _read_json(p4 / "statistical_analysis" / "temporal_block_bootstrap_summary.json"),
    }


def get_phase6_artifacts(root: str | Path = ".") -> dict[str, Any]:
    """Load Phase 6 edge export consistency, benchmark results, and deployment manifest."""
    r = Path(root)
    p6 = r / "reports" / "phase6"
    return {
        "benchmarks": _read_csv(p6 / "benchmark_results.csv"),
        "summary": _read_json(p6 / "phase6_summary.json"),
        "consistency": _read_json(r / "reports" / "phase6_export_consistency.json"),
        "deployment_manifest": _read_json(r / "models" / "exported" / "deployment_manifest.json"),
    }


def explain_validation_sample(
    sample_id: str,
    *,
    model_id: str = "thermal_only__logistic_regression__seed42",
    root: str | Path = ".",
) -> dict[str, Any]:
    """Explain an actual validation sample using a saved checkpoint (never fabricated inputs)."""
    r = Path(root)
    manifest = _read_json(r / "reports" / "paired_population_manifest.json")
    if not isinstance(manifest, dict):
        raise FileNotFoundError("paired_population_manifest.json not found")
    df = pd.read_csv(r / manifest["processed_file"], parse_dates=["DeviceTimeStamp"])
    df = df[df["quality_eligible"].astype(bool)].copy()
    train = df[df["split"].eq("train")]
    val = df[df["split"].eq("validation")]
    row_df = val[val["sample_id"].astype(str) == str(sample_id)]
    if row_df.empty:
        raise ValueError(f"Sample ID '{sample_id}' not found in validation split")

    meta = _read_json(r / "models" / "metadata" / f"{model_id}.json")
    if not isinstance(meta, dict):
        raise FileNotFoundError(f"Metadata for model '{model_id}' not found")
    features = meta["feature_list"]
    model = joblib.load(r / "models" / "checkpoints" / f"{model_id}.joblib")

    row = row_df.iloc[[0]]
    expl = explain_prediction(
        model,
        row[features].astype(float),
        train[features].astype(float),
        model_version=model_id,
        sample_id=str(sample_id),
        timestamp=str(row["DeviceTimeStamp"].iloc[0]),
    )
    expl["actual_label"] = int(row[manifest["target_column"]].iloc[0])

    # Assemble structured Phase-5-compatible reliability record if available
    p4_rel = _read_csv(r / "reports" / "phase4" / "statistical_analysis" / "validation_reliability_outputs.csv")
    if p4_rel is not None and str(sample_id) in set(p4_rel["sample_id"].astype(str)):
        rel_match = p4_rel[p4_rel["sample_id"].astype(str) == str(sample_id)].iloc[0].to_dict()
        expl["reliability_record"] = rel_match
    else:
        probs = model.predict_proba(row[features].astype(float))[0] if hasattr(model, "predict_proba") else None
        p_dict = None if probs is None else {"0": float(probs[0]), "1": float(probs[1])}
        ent = None if probs is None else float(predictive_entropy(probs.reshape(1, -1))[0])
        expl["reliability_record"] = reliability_output(
            sample_id=str(sample_id),
            model_version=model_id,
            predicted_class=expl["predicted_class"],
            class_probabilities=p_dict,
            predictive_entropy=ent,
            data_quality_status="complete",
        )
    return expl


def run_interactive_perturbation(
    *,
    model_id: str = "thermal_only__logistic_regression__seed42",
    perturbation_type: str = "gaussian_noise",
    level: float = 0.20,
    seed: int = 4204,
    root: str | Path = ".",
) -> dict[str, Any]:
    """Run a reproducible validation stress perturbation for the Robustness Lab."""
    r = Path(root)
    manifest = _read_json(r / "reports" / "paired_population_manifest.json")
    if not isinstance(manifest, dict):
        raise FileNotFoundError("paired_population_manifest.json not found")
    df = pd.read_csv(r / manifest["processed_file"], parse_dates=["DeviceTimeStamp"])
    df = df[df["quality_eligible"].astype(bool)].copy()
    train = df[df["split"].eq("train")]
    val = df[df["split"].eq("validation")]
    target = manifest["target_column"]

    meta = _read_json(r / "models" / "metadata" / f"{model_id}.json")
    if not isinstance(meta, dict):
        raise FileNotFoundError(f"Metadata for '{model_id}' not found")
    features = meta["feature_list"]
    model = joblib.load(r / "models" / "checkpoints" / f"{model_id}.joblib")

    xt = train[features].astype(float)
    xv = val[features].astype(float)
    yv = val[target].astype(int)
    clean_pred = model.predict(xv)
    clean_metrics = binary_robustness_metrics(yv, clean_pred)

    cont_cols = continuous_numeric_columns(xt, features)
    if perturbation_type == "gaussian_noise":
        xp = inject_noise(xv, xt, level=level, kind="gaussian", seed=seed, columns=cont_cols, exclude_binary=True)
    elif perturbation_type == "uniform_noise":
        xp = inject_noise(xv, xt, level=level, kind="uniform", seed=seed, columns=cont_cols, exclude_binary=True)
    elif perturbation_type == "linear_drift":
        xp = apply_drift(xv, xt, end_level=level, mode="linear", columns=cont_cols, exclude_binary=True)
    elif perturbation_type == "single_channel_dropout_nan":
        xp = dropout(xv, [cont_cols[0] if cont_cols else features[0]], mode="nan")
    else:
        raise ValueError(f"Unsupported perturbation_type: {perturbation_type}")

    try:
        pert_pred = model.predict(xp)
        pert_metrics = binary_robustness_metrics(yv, pert_pred, clean_metrics)
        consistency = float((pert_pred == clean_pred).mean())
        status = "scored"
        error = None
    except (ValueError, TypeError) as exc:
        pert_metrics = None
        consistency = None
        status = "abstain_incomplete_input"
        error = str(exc)

    return {
        "model_id": model_id,
        "perturbation_type": perturbation_type,
        "level": level,
        "seed": seed,
        "note": "Controlled stress-test perturbation on validation inputs; NOT actual sensor telemetry.",
        "status": status,
        "clean_metrics": clean_metrics,
        "perturbed_metrics": pert_metrics,
        "prediction_consistency_vs_clean": consistency,
        "error": error,
    }
