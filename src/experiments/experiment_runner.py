"""Run fixed classical modality comparisons on the paired temporal population."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import statistics
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.utils.class_weight import compute_sample_weight

from src.evaluation.classification_metrics import calculate_binary_metrics
from src.evaluation.fusion_analysis import compare_modalities
from src.models.baseline_models import MODEL_CONFIGS, build_estimator, requires_class_sample_weight


MODEL_NAMES = ["dummy_most_frequent", "logistic_regression", "random_forest",
               "hist_gradient_boosting", "linear_svm"]
MODALITIES = ["electrical_only", "thermal_only", "multimodal"]
SEED = 42


def _score(model, x):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(x)
    return None


def _latencies_ms(model, x_one, repeats: int = 100) -> list[float]:
    model.predict(x_one)  # warm-up, excluded from measurements
    times = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        model.predict(x_one)
        times.append((time.perf_counter_ns() - start) / 1e6)
    return times


def _json_dump(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _markdown_table(frame: pd.DataFrame) -> str:
    columns = [str(column) for column in frame.columns]
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for row in frame.itertuples(index=False, name=None):
        cells = [str(value).replace("|", "\\|").replace("\n", " ") for value in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def run_experiments(processed_csv: str | Path = "data/processed/distributed_transformer_paired.csv",
                    manifest_path: str | Path = "reports/paired_population_manifest.json",
                    report_dir: str | Path = "reports/experiments",
                    model_dir: str | Path = "models") -> dict:
    source = Path(processed_csv)
    if not source.is_file():
        raise FileNotFoundError(f"Prepared paired dataset is missing: {source}")
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    df = pd.read_csv(source, parse_dates=["DeviceTimeStamp"])
    if "quality_eligible" not in df or "split" not in df:
        raise ValueError("Paired dataset lacks quality eligibility or split assignment")
    df = df.loc[df["quality_eligible"].astype(bool) & df["split"].isin(["train", "validation", "test"])].copy()
    target = "recorded_oti_alarm_or_trip"
    if df[target].isna().any() or set(df[target].unique()) - {0, 1}:
        raise ValueError("Target must be a complete binary label")
    modality_features = {
        "electrical_only": manifest["electrical_features"],
        "thermal_only": manifest["thermal_condition_features"],
        "multimodal": manifest["electrical_features"] + manifest["thermal_condition_features"],
    }
    all_features = set(sum(modality_features.values(), []))
    forbidden = {"Overview:OTI_A", "Overview:OTI_T", "Overview:OTI", "Overview:MOG_A", "DeviceTimeStamp"}
    if all_features & forbidden:
        raise ValueError(f"Forbidden target/proxy/metadata fields in features: {sorted(all_features & forbidden)}")
    for feature in all_features:
        if feature not in df:
            raise ValueError(f"Configured feature is missing from processed data: {feature}")
        if df[feature].isna().any():
            raise ValueError(f"Missing feature values remain after quality filtering: {feature}")

    x_sets = {modality: df[features].astype(float) for modality, features in modality_features.items()}
    y_sets = {split: df.loc[df["split"].eq(split), target].astype(int) for split in ["train", "validation", "test"]}
    id_sets = {split: set(df.loc[df["split"].eq(split), "sample_id"]) for split in y_sets}
    if not (id_sets["train"].isdisjoint(id_sets["validation"]) and
            id_sets["train"].isdisjoint(id_sets["test"]) and
            id_sets["validation"].isdisjoint(id_sets["test"])):
        raise ValueError("Sample IDs overlap across temporal splits")

    output = Path(report_dir)
    output.mkdir(parents=True, exist_ok=True)
    figure_dir = output / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    for sub in ["checkpoints", "metadata", "selected"]:
        (Path(model_dir) / sub).mkdir(parents=True, exist_ok=True)

    registry_rows, prediction_rows, history_rows = [], [], []
    test_metric_rows = []
    experiment_metadata = {
        "dataset_version": manifest.get("dataset_source"),
        "target": target,
        "target_semantics": manifest.get("target_negative_label"),
        "random_seed": SEED,
        "fixed_model_configs": MODEL_CONFIGS,
        "split_summary": manifest["split_summary"],
        "test_used_for_selection": False,
        "primary_comparison_population": "same quality-filtered sample IDs across all modalities",
        "environment": {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                        "platform": platform.platform(), "cpu": platform.processor(),
                        "logical_cpu_count": os.cpu_count()},
    }
    model_objects = {}
    for modality in MODALITIES:
        features = modality_features[modality]
        for model_name in MODEL_NAMES:
            experiment_id = f"{modality}__{model_name}__seed{SEED}"
            estimator = build_estimator(model_name, random_seed=SEED)
            train_mask = df["split"].eq("train")
            val_mask = df["split"].eq("validation")
            test_mask = df["split"].eq("test")
            x_train = x_sets[modality].loc[train_mask]
            x_val = x_sets[modality].loc[val_mask]
            x_test = x_sets[modality].loc[test_mask]
            y_train, y_val, y_test = y_sets["train"], y_sets["validation"], y_sets["test"]
            started = time.perf_counter()
            fit_kwargs = {}
            if requires_class_sample_weight(model_name):
                fit_kwargs["sample_weight"] = compute_sample_weight("balanced", y_train)
            estimator.fit(x_train, y_train, **fit_kwargs)
            train_seconds = time.perf_counter() - started
            val_pred = estimator.predict(x_val)
            val_score = _score(estimator, x_val)
            val_metrics = calculate_binary_metrics(y_val, val_pred, val_score)
            checkpoint_path = Path(model_dir) / "checkpoints" / f"{experiment_id}.joblib"
            joblib.dump(estimator, checkpoint_path)
            size_bytes = checkpoint_path.stat().st_size
            latency_samples = _latencies_ms(estimator, x_test.iloc[[0]], repeats=100)
            latency_median = float(statistics.median(latency_samples))
            latency_p95 = float(np.percentile(latency_samples, 95))
            test_pred = estimator.predict(x_test)
            test_score = _score(estimator, x_test)
            test_metrics = calculate_binary_metrics(y_test, test_pred, test_score)
            model_objects[(modality, model_name)] = estimator
            meta = {
                "experiment_id": experiment_id,
                "dataset_version": manifest.get("dataset_source"),
                "input_modality": modality,
                "feature_list": features,
                "target": target,
                "target_mapping": {"0": "no recorded OTI alarm or trip", "1": "recorded OTI alarm or trip"},
                "train_sample_ids": df.loc[train_mask, "sample_id"].tolist(),
                "validation_sample_ids": df.loc[val_mask, "sample_id"].tolist(),
                "test_sample_ids": df.loc[test_mask, "sample_id"].tolist(),
                "model_configuration": MODEL_CONFIGS[model_name],
                "random_seed": SEED,
                "training_rows": int(train_mask.sum()),
                "training_positive_count": int(y_train.sum()),
                "training_seconds": train_seconds,
                "model_size_bytes": size_bytes,
                "single_row_inference_latency_ms_median": latency_median,
                "single_row_inference_latency_ms_p95": latency_p95,
                "validation_metrics": val_metrics,
                "test_metrics": test_metrics,
                "checkpoint": str(checkpoint_path),
                "trained_at_utc": datetime.now(timezone.utc).isoformat(),
                "scaler_policy": "inside sklearn Pipeline, fit on training rows only" if model_name in
                                 {"logistic_regression", "linear_svm"} else "not applicable",
                "calibration": "not performed; scores are not called calibrated confidence",
            }
            _json_dump(Path(model_dir) / "metadata" / f"{experiment_id}.json", meta)
            registry_rows.append({"experiment_id": experiment_id, "model": model_name, "modality": modality,
                                  "target": target, "train_rows": int(train_mask.sum()),
                                  "train_positive": int(y_train.sum()), "validation_macro_f1": val_metrics["macro_f1"],
                                  "test_macro_f1": test_metrics["macro_f1"],
                                  "checkpoint": str(checkpoint_path), "model_size_bytes": size_bytes,
                                  "training_seconds": train_seconds, "latency_median_ms": latency_median,
                                  "latency_p95_ms": latency_p95})
            row = {"experiment_id": experiment_id, "model": model_name, "modality": modality,
                   "train_rows": int(train_mask.sum()), "validation_rows": int(val_mask.sum()),
                   "test_rows": int(test_mask.sum()), "training_seconds": train_seconds,
                   "model_size_bytes": size_bytes, "latency_median_ms": latency_median,
                   "latency_p95_ms": latency_p95, **{f"validation_{k}": v for k, v in val_metrics.items()
                                                     if isinstance(v, (int, float)) or v is None},
                   **{f"test_{k}": v for k, v in test_metrics.items()
                      if isinstance(v, (int, float)) or v is None}}
            test_metric_rows.append(row)
            history_rows.append({"experiment_id": experiment_id, "model": model_name, "modality": modality,
                                 "train_seconds": train_seconds, "train_positive": int(y_train.sum()),
                                 "validation_positive": int(y_val.sum()), "test_positive": int(y_test.sum())})
            ids = df.loc[test_mask, "sample_id"].tolist()
            score_values = [None] * len(ids) if test_score is None else np.asarray(test_score).tolist()
            for sid, actual, predicted, score in zip(ids, y_test.tolist(), test_pred.tolist(), score_values):
                prediction_rows.append({"sample_id": sid, "experiment_id": experiment_id,
                                        "model": model_name, "modality": modality,
                                        "actual": int(actual), "predicted": int(predicted),
                                        "model_score": None if score is None else float(score)})
            if model_name == "logistic_regression":
                fig, ax = plt.subplots(figsize=(4.8, 4.2))
                ConfusionMatrixDisplay.from_predictions(y_test, test_pred, labels=[0, 1],
                    display_labels=["No recorded alarm/trip", "Recorded alarm/trip"], ax=ax,
                    colorbar=False, values_format="d")
                ax.set_title(f"{modality} — Logistic Regression\n{experiment_id}")
                fig.tight_layout()
                fig.savefig(figure_dir / f"confusion_{modality}_logistic_regression.png", dpi=160)
                plt.close(fig)
            if model_name in {"logistic_regression", "random_forest", "hist_gradient_boosting", "linear_svm"}:
                base = estimator.named_steps["model"] if hasattr(estimator, "named_steps") else estimator
                if model_name == "logistic_regression" and hasattr(base, "coef_"):
                    values = np.abs(base.coef_[0])
                    importance_type = "absolute standardized coefficient"
                elif hasattr(base, "feature_importances_"):
                    values = base.feature_importances_
                    importance_type = "model feature importance; association, not causation"
                else:
                    values = None
                    importance_type = "unavailable"
                if values is not None:
                    importance = pd.DataFrame({"feature": features, "importance": values})
                    importance.sort_values("importance", ascending=False).to_csv(
                        output / f"importance_{modality}_{model_name}.csv", index=False)

    registry = pd.DataFrame(registry_rows)
    registry.to_csv(output / "experiment_registry.csv", index=False)
    metrics_df = pd.DataFrame(test_metric_rows)
    metrics_df.to_csv(output / "model_comparison.csv", index=False)
    pd.DataFrame(history_rows).to_csv(output / "training_history.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(output / "predictions.csv", index=False)
    test_comparable = metrics_df[["model", "modality", "test_macro_f1", "test_balanced_accuracy",
                                  "test_false_positive", "model_size_bytes", "latency_median_ms"]].rename(columns={
        "test_macro_f1": "macro_f1", "test_balanced_accuracy": "balanced_accuracy",
        "test_false_positive": "false_positive"})
    fusion = compare_modalities(test_comparable)
    fusion.to_csv(output / "fusion_comparison.csv", index=False)
    _json_dump(output / "experiment_metadata.json", experiment_metadata)
    final = {"status": "fixed_configuration_test_comparison_completed",
             "selection_status": "not_selected_validation_contains_only_three_positive_examples",
             "test_used_for_selection": False,
             "population_sample_ids": df.loc[df["split"].eq("test"), "sample_id"].tolist(),
             "metrics": test_metric_rows,
             "fusion_comparison": fusion.to_dict(orient="records"),
             "limitations": ["Only one monitoring source; no independent transformer/session groups.",
                             "Only 23 positive training and 3 positive validation observations.",
                             "Observed test metrics are descriptive and do not establish broad generalization.",
                             "Class scores are not calibrated probabilities."]}
    _json_dump(output / "final_test_metrics.json", final)
    _write_reports(output, registry, metrics_df, fusion, final, manifest)
    return final


def _write_reports(output: Path, registry: pd.DataFrame, results: pd.DataFrame,
                   fusion: pd.DataFrame, final: dict, manifest: dict) -> None:
    (output / "model_comparison.md").write_text(
        "# Model comparison\n\nAll fixed configurations use the same quality-filtered paired sample IDs and chronological splits. "
        "The test was evaluated once after configurations were fixed; no test-driven tuning or model selection was done.\n\n" +
        _markdown_table(results) + "\n", encoding="utf-8")
    (output / "multimodal_fusion_results.md").write_text(
        "# Multimodal fusion results\n\n" +
        "Target: recorded OTI alarm/trip state at the same minute. Negative means no recorded alarm/trip, not normal operation. "
        "Results use the identical chronological test sample IDs for all modalities. The score differences below are descriptive; "
        "there are 30 positive test observations and no independent transformer/session groups.\n\n" +
        (_markdown_table(fusion) if not fusion.empty else "No complete modality comparisons.") +
        "\n\nNo statistical significance claim is made. Model-score deltas are not evidence of a physical causal mechanism.\n",
        encoding="utf-8")
    (output / "ablation_results.md").write_text(
        "# Modality ablation\n\nThe three controlled modality ablations are electrical-only, thermal/condition-only, and multimodal. "
        "They share the same paired population, target, temporal boundaries, and quality filter. Detailed fixed-model results are in `model_comparison.csv`. "
        "Raw waveform and deep sequence ablations were not run because this source is minute-stamped telemetry, not high-resolution waveform data, "
        "and the positive training support is too small.\n", encoding="utf-8")
    (output / "model_selection.md").write_text(
        "# Model selection\n\nNo final best model is selected. The validation period contains only three positive examples, which is insufficient for a reliable model-family or threshold choice. "
        "The test comparison is descriptive over fixed model configurations and is not used to select a winner. Logistic regression is the predeclared compact linear reference; "
        "it is not labeled the best model.\n", encoding="utf-8")
    (output / "computational_benchmarks.md").write_text(
        "# Computational benchmarks\n\nMeasurements are from this development machine only. Model size is the serialized joblib artifact size. "
        "Single-row latency is median and p95 over 100 warmed repeated `predict` calls, excluding model load. It includes any fitted sklearn preprocessing pipeline. "
        "No Raspberry Pi, ESP32, STM32, or edge-device performance is claimed. See `model_comparison.csv` and experiment metadata.\n",
        encoding="utf-8")
    (output / "final_test_protocol.md").write_text(
        "# Final test protocol\n\nThe paired timeline is split chronologically: train through 2019-07-15, validation 2019-07-16 through 2019-08-15, "
        "test from 2019-08-16 through the final record. Features are contemporaneous row telemetry; no future values or overlapping windows are used. "
        "Scaler pipelines fit on training rows only. Class weights are derived from training labels. Fixed model configurations were recorded before scoring. "
        "Test metrics are reported for comparison and are not used for tuning or winner selection.\n", encoding="utf-8")


if __name__ == "__main__":
    result = run_experiments()
    print(json.dumps({"status": result["status"], "models": len(result["metrics"]),
                      "fusion_rows": len(result["fusion_comparison"])}, indent=2))
