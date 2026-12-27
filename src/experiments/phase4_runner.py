"""Comprehensive Phase 4 runner: explainability, robustness, uncertainty, shift, OOD, and reliability.

Operates strictly on training and validation splits (test_labels_used=False) to preserve
Phase 3 test-set integrity. Covariate-only distribution shift against unlabeled test inputs
is clearly separated and never accesses test labels or alters model selection.
"""
from __future__ import annotations

import json
import logging
import platform
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluation.reliability_metrics import reliability_records_to_frame, summarize_reliability_records
from src.evaluation.robustness_comparison import compare_model_robustness
from src.evaluation.robustness_metrics import binary_robustness_metrics
from src.evaluation.statistical_analysis import block_bootstrap_binary_metrics
from src.evaluation.uncertainty_evaluation import evaluate_uncertainty_separation
from src.interpretability.feature_importance import coefficient_analysis, native_importance
from src.interpretability.grouped_importance import analyze_feature_correlations, grouped_permutation_importance
from src.interpretability.local_explanations import explain_prediction
from src.interpretability.permutation_importance import (
    class_specific_permutation_importance,
    compute_permutation_importance,
)
from src.interpretability.shap_explainer import explain_with_shap
from src.reliability.distribution_shift import compare_segments, rolling_segment_shift
from src.reliability.ood_detection import (
    fit_mahalanobis_detector,
    fit_ood_detector,
    score_mahalanobis,
    score_ood,
)
from src.reliability.prediction_abstention import evaluate_abstention_policy
from src.reliability.reliability_manager import assess_batch_reliability, reliability_output
from src.robustness.noise_injection import inject_noise
from src.robustness.robustness_runner import run_model_stress_suite
from src.uncertainty.calibration import (
    calibration_summary,
    fit_validation_calibrator,
    reliability_curve_bins,
)
from src.uncertainty.ensemble_uncertainty import fit_bootstrap_ensemble, predict_ensemble_uncertainty
from src.uncertainty.entropy import normalized_entropy, predictive_entropy
from src.uncertainty.mc_dropout import MCDropoutMLP, mc_dropout_predict
from src.uncertainty.probability_analysis import probability_vs_error_bins

LOG = logging.getLogger(__name__)
SEED = 4204


def _save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _plot_explainability(
    exp_dir: Path,
    perm_df: pd.DataFrame,
    shap_summary: pd.DataFrame,
    grouped_df: pd.DataFrame,
    class_perm_df: pd.DataFrame,
    local_df: pd.DataFrame,
    corr_matrix: pd.DataFrame,
    sample_id: str,
) -> None:
    # 1. Global permutation importance
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    top = perm_df.head(12).sort_values("importance_mean")
    ax.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"])
    ax.set_xlabel("Macro-F1 loss after permutation (validation)")
    ax.set_title("Global Permutation Importance — thermal_only__logistic_regression__seed42")
    fig.tight_layout()
    fig.savefig(exp_dir / "global_permutation_importance.png", dpi=160)
    plt.close(fig)

    # 2. Exact Linear Shapley summary (multimodal logistic regression)
    if not shap_summary.empty:
        fig, ax = plt.subplots(figsize=(8.0, 5.0))
        top_s = shap_summary.head(15).sort_values("mean_abs_shap_margin")
        ax.barh(top_s["feature"], top_s["mean_abs_shap_margin"])
        ax.set_xlabel("Mean |Shapley value| (log-odds margin)")
        ax.set_title("Exact Linear Shapley Summary (Top 15) — multimodal__logistic_regression__seed42")
        fig.tight_layout()
        fig.savefig(exp_dir / "exact_linear_shapley_summary.png", dpi=160)
        plt.close(fig)

    # 3. Electrical vs Thermal grouped contribution
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.barh(grouped_df["group"], grouped_df["importance_mean"], xerr=grouped_df["importance_std"])
    ax.axvline(0.0, color="black", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Joint group permutation Macro-F1 loss")
    ax.set_title("Grouped Modality Contribution — multimodal__logistic_regression__seed42")
    fig.tight_layout()
    fig.savefig(exp_dir / "electrical_vs_thermal_contribution.png", dpi=160)
    plt.close(fig)

    # 4. Class-specific permutation importance
    if not class_perm_df.empty:
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        piv = class_perm_df.pivot(index="feature", columns="target_class", values="recall_loss_mean")
        piv.columns = [f"Class {c} recall loss" for c in piv.columns]
        piv.plot(kind="barh", ax=ax)
        ax.set_xlabel("Class recall drop under permutation")
        ax.set_title("Class-Specific Importance — thermal_only__logistic_regression__seed42")
        fig.tight_layout()
        fig.savefig(exp_dir / "class_specific_importance.png", dpi=160)
        plt.close(fig)

    # 5. Local explanation waterfall-style bar chart
    if not local_df.empty:
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        top_l = local_df.head(12).iloc[::-1]
        colors = ["#c0392b" if v > 0 else "#2980b9" for v in top_l["attribution"]]
        ax.barh(top_l["feature"], top_l["attribution"], color=colors)
        ax.axvline(0.0, color="black", linestyle="--", linewidth=0.8)
        ax.set_xlabel("Linear Shapley contribution (margin units)")
        ax.set_title(f"Local Explanation (sample {sample_id})")
        fig.tight_layout()
        fig.savefig(exp_dir / "local_explanation_waterfall.png", dpi=160)
        plt.close(fig)

    # 6. Correlation heatmap (compact 45x45 overview)
    fig, ax = plt.subplots(figsize=(9.0, 8.0))
    im = ax.imshow(corr_matrix.to_numpy(dtype=float), cmap="coolwarm", vmin=-1.0, vmax=1.0)
    ax.set_title("Spearman Feature Correlation Matrix (45 Multimodal Features)")
    ax.set_xlabel("Feature index")
    ax.set_ylabel("Feature index")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Spearman rho")
    fig.tight_layout()
    fig.savefig(exp_dir / "feature_correlation_heatmap.png", dpi=160)
    plt.close(fig)


def _plot_robustness(rob_dir: Path, stress_df: pd.DataFrame, comp_df: pd.DataFrame) -> None:
    # 1. Noise vs Macro-F1 across models
    noise_df = stress_df[stress_df["category"].isin(["baseline", "noise"]) & stress_df["status"].eq("scored")].copy()
    noise_df = noise_df[noise_df["scenario"].str.contains("clean|gaussian")]
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for mid, grp in noise_df.groupby("model_id"):
        g = grp.sort_values("perturbation_level")
        ax.plot(g["perturbation_level"], g["macro_f1"], marker="o", label=mid)
    ax.set_xlabel("Gaussian noise scale (fraction of training SD, continuous channels only)")
    ax.set_ylabel("Validation Macro-F1")
    ax.set_title("Measurement Noise Sensitivity (Validation Set, n=2,216)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(rob_dir / "noise_vs_performance.png", dpi=160)
    plt.close(fig)

    # 2. Drift vs Macro-F1 across models
    drift_df = stress_df[stress_df["category"].isin(["baseline", "drift"]) & stress_df["status"].eq("scored")].copy()
    drift_df = drift_df[drift_df["scenario"].str.contains("clean|linear")]
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for mid, grp in drift_df.groupby("model_id"):
        g = grp.sort_values("perturbation_level")
        ax.plot(g["perturbation_level"], g["macro_f1"], marker="s", label=mid)
    ax.set_xlabel("Linear drift end magnitude (training SD)")
    ax.set_ylabel("Validation Macro-F1")
    ax.set_title("Linear Sensor Drift Sensitivity (Validation Set, n=2,216)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(rob_dir / "drift_vs_performance.png", dpi=160)
    plt.close(fig)

    # 3. Prediction consistency under median-imputed dropout & missingness
    drop_med = stress_df[stress_df["category"].isin(["dropout_median_policy", "missing_data_median_policy"])].copy()
    if not drop_med.empty:
        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        piv = drop_med.pivot_table(
            index="scenario", columns="model_id", values="prediction_consistency_vs_clean", aggfunc="mean"
        )
        piv.plot(kind="bar", ax=ax)
        ax.set_ylabel("Prediction consistency vs clean")
        ax.set_title("Prediction Consistency Under Explicit Median-Imputed Sensor Loss")
        ax.tick_params(axis="x", rotation=25)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(rob_dir / "sensor_dropout_comparison.png", dpi=160)
        plt.close(fig)

    # 4. Modality comparison bar chart (clean vs worst noise/drift)
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    plot_cols = ["clean_macro_f1", "worst_noise_macro_f1", "worst_drift_macro_f1"]
    comp_df.set_index("model_id")[plot_cols].plot(kind="bar", ax=ax)
    ax.set_ylabel("Validation Macro-F1")
    ax.set_title("Cross-Model & Cross-Modality Robustness Summary (Validation)")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(rob_dir / "modality_robustness_comparison.png", dpi=160)
    plt.close(fig)


def _plot_uncertainty(
    unc_dir: Path,
    y_val: np.ndarray,
    p_val: np.ndarray,
    ent_val: np.ndarray,
    disagreement: np.ndarray,
    prob_err_df: pd.DataFrame,
) -> None:
    # 1. Reliability diagram (uncalibrated)
    bins_df = reliability_curve_bins(y_val, p_val, bins=10)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot([0, 1], [0, 1], "k--", label="Ideal calibration")
    if not bins_df.empty:
        ax.scatter(bins_df["mean_predicted_prob"], bins_df["observed_positive_fraction"], s=50, label="Validation bins")
    ax.set_xlabel("Mean predicted class probability (uncalibrated)")
    ax.set_ylabel("Observed positive fraction")
    ax.set_title("Uncalibrated Reliability Diagram (Validation n=2,216, pos=3)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(unc_dir / "reliability_diagram_uncalibrated.png", dpi=160)
    plt.close(fig)

    # 2. Probability histogram
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.hist(p_val, bins=25, edgecolor="black")
    ax.set_xlabel("Predicted positive-class probability (uncalibrated)")
    ax.set_ylabel("Sample count")
    ax.set_title("Validation Predicted Probability Distribution — thermal_only__logistic_regression")
    fig.tight_layout()
    fig.savefig(unc_dir / "probability_histogram.png", dpi=160)
    plt.close(fig)

    # 3. Entropy distribution
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.hist(ent_val, bins=25, edgecolor="black", color="#e67e22")
    ax.set_xlabel("Predictive entropy (nats)")
    ax.set_ylabel("Sample count")
    ax.set_title("Validation Predictive Entropy Distribution")
    fig.tight_layout()
    fig.savefig(unc_dir / "entropy_distribution.png", dpi=160)
    plt.close(fig)

    # 4. Confidence vs error rate
    if not prob_err_df.empty:
        fig, ax = plt.subplots(figsize=(6.5, 4.0))
        ax.plot(prob_err_df["mean_max_model_score"], prob_err_df["empirical_error_rate"], marker="o")
        ax.set_xlabel("Mean max model score (uncalibrated)")
        ax.set_ylabel("Empirical validation error rate")
        ax.set_title("Model Score vs Error Rate (Validation)")
        fig.tight_layout()
        fig.savefig(unc_dir / "confidence_vs_error_rate.png", dpi=160)
        plt.close(fig)

    # 5. Ensemble disagreement distribution
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.hist(disagreement, bins=11, edgecolor="black", color="#8e44ad")
    ax.set_xlabel("Ensemble member disagreement rate")
    ax.set_ylabel("Sample count")
    ax.set_title("10-Member Bootstrap Ensemble Disagreement (Validation)")
    fig.tight_layout()
    fig.savefig(unc_dir / "ensemble_disagreement_distribution.png", dpi=160)
    plt.close(fig)


def run_phase4(root: str | Path = ".") -> dict[str, Any]:
    """Execute the complete Phase 4 pipeline strictly using train and validation splits."""
    started_all = time.perf_counter()
    root_path = Path(root)
    out = root_path / "reports" / "phase4"
    subdirs = [
        "explainability",
        "robustness",
        "uncertainty",
        "distribution_shift",
        "ood_detection",
        "statistical_analysis",
    ]
    for sub in subdirs:
        (out / sub).mkdir(parents=True, exist_ok=True)

    manifest = json.loads((root_path / "reports/paired_population_manifest.json").read_text(encoding="utf-8"))
    df = pd.read_csv(root_path / manifest["processed_file"], parse_dates=["DeviceTimeStamp"])
    df = df[df["quality_eligible"].astype(bool)].copy()
    target = manifest["target_column"]

    train = df[df["split"].eq("train")].copy()
    val = df[df["split"].eq("validation")].copy()
    test_features_only = df[df["split"].eq("test")].copy()  # Labels NOT accessed in Phase 4!

    modalities = {
        "electrical_only": manifest["electrical_features"],
        "thermal_only": manifest["thermal_condition_features"],
        "multimodal": manifest["electrical_features"] + manifest["thermal_condition_features"],
    }

    ckpt_dir = root_path / "models" / "checkpoints"
    models_to_audit = [
        ("thermal_only__logistic_regression__seed42", "thermal_only"),
        ("thermal_only__linear_svm__seed42", "thermal_only"),
        ("thermal_only__random_forest__seed42", "thermal_only"),
        ("thermal_only__hist_gradient_boosting__seed42", "thermal_only"),
        ("electrical_only__logistic_regression__seed42", "electrical_only"),
        ("multimodal__logistic_regression__seed42", "multimodal"),
        ("multimodal__random_forest__seed42", "multimodal"),
        ("multimodal__hist_gradient_boosting__seed42", "multimodal"),
    ]
    loaded_models = {
        mid: (joblib.load(ckpt_dir / f"{mid}.joblib"), mod)
        for mid, mod in models_to_audit
    }

    ref_id = "thermal_only__logistic_regression__seed42"
    ref_model, ref_mod = loaded_models[ref_id]
    ref_features = modalities[ref_mod]
    xt_ref = train[ref_features].astype(float)
    xv_ref = val[ref_features].astype(float)
    yv = val[target].astype(int)
    yt = train[target].astype(int)

    experiment_meta = {
        "experiment_id": "phase4_validation_reliability_suite_seed4204",
        "dataset_version": manifest["dataset_source"],
        "reference_model_version": ref_id,
        "selected_checkpoint": str(ckpt_dir / f"{ref_id}.joblib"),
        "selection_status": "No Phase 3 winner selected (3 positive validation rows); thermal_only__logistic_regression__seed42 is the fixed compact linear reference.",
        "evaluation_split": "validation",
        "validation_rows": int(len(val)),
        "validation_positives": int(yv.sum()),
        "test_labels_used": False,
        "test_predictions_altered": False,
        "random_seed": SEED,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu": platform.processor(),
        },
    }

    # ------------------------------------------------------------------
    # 1. EXPLAINABLE AI & CORRELATED FEATURE ANALYSIS
    # ------------------------------------------------------------------
    exp_dir = out / "explainability"
    perm_ref = compute_permutation_importance(ref_model, xv_ref, yv, scoring="f1_macro", repeats=20, seed=SEED)
    perm_ref.to_csv(exp_dir / "thermal_logistic_permutation.csv", index=False)

    class_perm_ref = class_specific_permutation_importance(ref_model, xv_ref, yv, repeats=20, seed=SEED)
    class_perm_ref.to_csv(exp_dir / "thermal_logistic_class_specific_permutation.csv", index=False)

    coef_ref = coefficient_analysis(ref_model, ref_features)
    coef_ref.to_csv(exp_dir / "thermal_logistic_coefficients.csv", index=False)

    # Also compute permutation & native importance for multimodal and electrical references
    mm_features = modalities["multimodal"]
    mm_model, _ = loaded_models["multimodal__logistic_regression__seed42"]
    mm_rf_model, _ = loaded_models["multimodal__random_forest__seed42"]
    el_features = modalities["electrical_only"]
    el_model, _ = loaded_models["electrical_only__logistic_regression__seed42"]

    perm_mm = compute_permutation_importance(mm_model, val[mm_features].astype(float), yv, repeats=15, seed=SEED)
    perm_mm.to_csv(exp_dir / "multimodal_logistic_permutation.csv", index=False)
    perm_el = compute_permutation_importance(el_model, val[el_features].astype(float), yv, repeats=15, seed=SEED)
    perm_el.to_csv(exp_dir / "electrical_logistic_permutation.csv", index=False)
    native_importance(mm_rf_model, mm_features).to_csv(exp_dir / "multimodal_rf_native_importance.csv", index=False)

    # SHAP / exact linear Shapley + explicit tree compatibility check
    shap_ref = explain_with_shap(ref_model, xv_ref, xt_ref, max_background=200, seed=SEED)
    shap_mm = explain_with_shap(mm_model, val[mm_features].astype(float), train[mm_features].astype(float), max_background=200, seed=SEED)
    shap_rf = explain_with_shap(mm_rf_model, val[mm_features].astype(float), train[mm_features].astype(float), max_background=200, seed=SEED)
    shap_ref["summary"].to_csv(exp_dir / "thermal_logistic_exact_linear_shap.csv", index=False)
    shap_mm["summary"].to_csv(exp_dir / "multimodal_logistic_exact_linear_shap.csv", index=False)
    _save_json(
        exp_dir / "shap_audit.json",
        {
            "thermal_logistic": {k: v for k, v in shap_ref.items() if k not in {"values", "summary"}},
            "multimodal_logistic": {k: v for k, v in shap_mm.items() if k not in {"values", "summary"}},
            "multimodal_random_forest": {k: v for k, v in shap_rf.items() if k not in {"values", "summary"}},
        },
    )

    # Local explanations for representative validation samples (highest-score pos, lowest-score neg, highest-score FP)
    p_val_ref = ref_model.predict_proba(xv_ref)[:, 1]
    val_reset = val.reset_index(drop=True)
    pos_positions = np.where(yv.to_numpy() == 1)[0]
    neg_positions = np.where(yv.to_numpy() == 0)[0]
    fp_positions = np.where((yv.to_numpy() == 0) & (ref_model.predict(xv_ref) == 1))[0]

    local_targets = [
        ("highest_score_positive", int(pos_positions[np.argmax(p_val_ref[pos_positions])])),
        ("lowest_score_negative", int(neg_positions[np.argmin(p_val_ref[neg_positions])])),
    ]
    if len(fp_positions):
        local_targets.append(("highest_score_false_positive", int(fp_positions[np.argmax(p_val_ref[fp_positions])])))

    local_records = []
    local_primary_df = pd.DataFrame()
    local_primary_sid = ""
    for tag, idx_pos in local_targets:
        srow = val_reset.iloc[idx_pos]
        sid = str(srow["sample_id"])
        ts = str(srow["DeviceTimeStamp"])
        exp_local_ref = explain_prediction(
            ref_model, srow[ref_features].astype(float).to_frame().T, xt_ref,
            model_version=ref_id, sample_id=sid, timestamp=ts,
        )
        exp_local_mm = explain_prediction(
            mm_model, srow[mm_features].astype(float).to_frame().T, train[mm_features].astype(float),
            model_version="multimodal__logistic_regression__seed42", sample_id=sid, timestamp=ts,
        )
        exp_local_mm["contributions"].to_csv(exp_dir / f"local_{tag}_multimodal_logistic.csv", index=False)
        exp_local_ref["contributions"].to_csv(exp_dir / f"local_{tag}_thermal_logistic.csv", index=False)
        if tag == "highest_score_positive":
            local_primary_df = exp_local_mm["contributions"]
            local_primary_sid = sid
        local_records.append(
            {
                "case": tag,
                "sample_id": sid,
                "timestamp": ts,
                "actual_label": int(srow[target]),
                "thermal_logistic": {k: v for k, v in exp_local_ref.items() if k != "contributions"},
                "multimodal_logistic": {k: v for k, v in exp_local_mm.items() if k != "contributions"},
            }
        )
    _save_json(exp_dir / "local_explanations_summary.json", local_records)

    # Correlation & grouped modality / cluster attribution (computed on train+validation ONLY)
    train_val_mm = pd.concat([train[mm_features], val[mm_features]], ignore_index=True).astype(float)
    corr_res = analyze_feature_correlations(train_val_mm, method="spearman", threshold=0.90)
    corr_res["correlation_matrix"].to_csv(exp_dir / "feature_spearman_correlation.csv")
    corr_res["high_correlation_pairs"].to_csv(exp_dir / "high_correlation_pairs_abs_0_90.csv", index=False)

    grouped_mm_lr = grouped_permutation_importance(
        mm_model, val[mm_features].astype(float), yv,
        {"electrical": el_features, "thermal": ref_features},
        repeats=30, seed=SEED, metric="macro_f1",
    )
    grouped_mm_bal = grouped_permutation_importance(
        mm_model, val[mm_features].astype(float), yv,
        {"electrical": el_features, "thermal": ref_features},
        repeats=30, seed=SEED, metric="balanced_accuracy",
    )
    grouped_all = pd.concat([grouped_mm_lr, grouped_mm_bal], ignore_index=True)
    grouped_all.to_csv(exp_dir / "multimodal_grouped_permutation.csv", index=False)

    cluster_groups = {
        f"cluster_{idx:02d}_{cols[0][:14]}": cols
        for idx, cols in enumerate(corr_res["clusters"])
    }
    grouped_clusters = grouped_permutation_importance(
        mm_model, val[mm_features].astype(float), yv, cluster_groups, repeats=15, seed=SEED, metric="balanced_accuracy"
    )
    grouped_clusters.to_csv(exp_dir / "multimodal_correlation_cluster_importance.csv", index=False)

    _plot_explainability(
        exp_dir, perm_ref, shap_mm["summary"], grouped_mm_lr,
        class_perm_ref, local_primary_df, corr_res["correlation_matrix"], local_primary_sid,
    )

    # ------------------------------------------------------------------
    # 2. ROBUSTNESS & MISSING-DATA STRESS TESTING
    # ------------------------------------------------------------------
    rob_dir = out / "robustness"
    stress_frames = []
    for mid, (mobj, mod) in loaded_models.items():
        feats = modalities[mod]
        stress_frames.append(
            run_model_stress_suite(
                mobj, mid, mod, train[feats].astype(float), val[feats].astype(float), yv, seed=SEED
            )
        )
    all_stress = pd.concat(stress_frames, ignore_index=True)
    all_stress.to_csv(rob_dir / "validation_stress_results.csv", index=False)
    rob_comp = compare_model_robustness(all_stress)
    rob_comp.to_csv(rob_dir / "robustness_comparison_summary.csv", index=False)
    _plot_robustness(rob_dir, all_stress, rob_comp)

    # ------------------------------------------------------------------
    # 3. UNCERTAINTY QUANTIFICATION & CALIBRATION
    # ------------------------------------------------------------------
    unc_dir = out / "uncertainty"
    prob_models = [
        ("thermal_only__logistic_regression__seed42", "thermal_only"),
        ("thermal_only__random_forest__seed42", "thermal_only"),
        ("thermal_only__hist_gradient_boosting__seed42", "thermal_only"),
        ("electrical_only__logistic_regression__seed42", "electrical_only"),
        ("multimodal__logistic_regression__seed42", "multimodal"),
    ]
    cal_rows = []
    for mid, mod in prob_models:
        mobj, _ = loaded_models[mid]
        xv_m = val[modalities[mod]].astype(float)
        probs = mobj.predict_proba(xv_m)
        preds = mobj.predict(xv_m)
        ent = predictive_entropy(probs)
        csum = calibration_summary(yv, probs[:, 1])
        cal_attempt = fit_validation_calibrator(yv, probs[:, 1], method="platt", min_positives=10)
        sep = evaluate_uncertainty_separation(yv, preds, ent)
        cal_rows.append(
            {
                "model_id": mid,
                "modality": mod,
                "brier_score_uncalibrated": csum["brier_score"],
                "ece_10_bins_uncalibrated": csum["expected_calibration_error_10_bins"],
                "calibration_fit_status": cal_attempt["status"],
                "mean_entropy_correct_nats": sep["mean_entropy_correct"],
                "mean_entropy_incorrect_nats": sep["mean_entropy_incorrect"],
                "validation_positives": int(yv.sum()),
            }
        )
    pd.DataFrame(cal_rows).to_csv(unc_dir / "model_calibration_and_entropy_summary.csv", index=False)

    # Reference model detailed probability + 10-member bootstrap ensemble
    ens_thermal = fit_bootstrap_ensemble("logistic_regression", xt_ref, yt, n_members=10, seed=SEED)
    ens_val_df = predict_ensemble_uncertainty(ens_thermal, xv_ref)
    ens_mm = fit_bootstrap_ensemble("logistic_regression", train[mm_features].astype(float), yt, n_members=10, seed=SEED)
    ens_mm_df = predict_ensemble_uncertainty(ens_mm, val[mm_features].astype(float))

    probs_ref_mat = ref_model.predict_proba(xv_ref)
    preds_ref = ref_model.predict(xv_ref)
    ent_ref = predictive_entropy(probs_ref_mat)
    norm_ent_ref = normalized_entropy(probs_ref_mat)

    unc_table = pd.DataFrame(
        {
            "sample_id": val["sample_id"].to_numpy(),
            "timestamp": val["DeviceTimeStamp"].astype(str).to_numpy(),
            "actual": yv.to_numpy(),
            "predicted": preds_ref,
            "model_probability_positive_uncalibrated": probs_ref_mat[:, 1],
            "predictive_entropy_nats": ent_ref,
            "normalized_entropy": norm_ent_ref,
            "ensemble_mean_prob_positive": ens_val_df["mean_prob_positive"].to_numpy(),
            "ensemble_prob_std": ens_val_df["prob_std_positive"].to_numpy(),
            "ensemble_epistemic_mi_nats": ens_val_df["epistemic_mutual_information_nats"].to_numpy(),
            "ensemble_disagreement_rate": ens_val_df["ensemble_disagreement_rate"].to_numpy(),
        }
    )
    unc_table.to_csv(unc_dir / "validation_probability_and_ensemble_analysis.csv", index=False)

    prob_err = probability_vs_error_bins(yv, preds_ref, probs_ref_mat, bins=10)
    prob_err.to_csv(unc_dir / "probability_vs_error_bins.csv", index=False)

    ref_cal_attempt = fit_validation_calibrator(yv, probs_ref_mat[:, 1], method="platt", min_positives=10)
    ref_sep = evaluate_uncertainty_separation(
        yv, preds_ref, ent_ref, disagreement=ens_val_df["ensemble_disagreement_rate"].to_numpy()
    )

    # Verify MC Dropout interface separately (diagnostic only; DL not trained on primary 23-pos set)
    mc_demo_model = MCDropoutMLP(input_dim=len(ref_features), hidden_dim=16, dropout_rate=0.25)
    mc_check = mc_dropout_predict(mc_demo_model, xv_ref.iloc[:16].to_numpy(dtype=np.float32), n_passes=10, seed=SEED)

    _save_json(
        unc_dir / "calibration_summary.json",
        {
            "reference_model": ref_id,
            "calibration_status": ref_cal_attempt["status"],
            "calibration_reason": ref_cal_attempt["reason"],
            "uncalibrated_metrics": ref_cal_attempt["pre_calibration"],
            "uncertainty_separation": ref_sep,
            "thermal_ensemble_mean_disagreement": float(ens_val_df["ensemble_disagreement_rate"].mean()),
            "multimodal_ensemble_mean_disagreement": float(ens_mm_df["ensemble_disagreement_rate"].mean()),
            "mc_dropout_interface_verified": {
                "active_dropout_layers": int(mc_check["active_dropout_layers"]),
                "max_stochastic_pass_diff": float(mc_check["max_stochastic_pass_diff"]),
                "note": "Interface verification only on untrained weights; deep learning not justified on 23 positive training rows.",
            },
        },
    )
    _plot_uncertainty(
        unc_dir, yv.to_numpy(), probs_ref_mat[:, 1], ent_ref,
        ens_val_df["ensemble_disagreement_rate"].to_numpy(), prob_err,
    )

    # ------------------------------------------------------------------
    # 4. TEMPORAL DISTRIBUTION SHIFT
    # ------------------------------------------------------------------
    shift_dir = out / "distribution_shift"
    shift_train_val = compare_segments(train[mm_features].astype(float), val[mm_features].astype(float))
    shift_train_val.to_csv(shift_dir / "train_vs_validation_feature_shift.csv", index=False)

    # Unlabeled feature-only covariate shift vs test period (labels NEVER accessed)
    shift_train_test_cov = compare_segments(
        train[mm_features].astype(float), test_features_only[mm_features].astype(float)
    )
    shift_train_test_cov.to_csv(shift_dir / "train_vs_test_covariate_only_shift.csv", index=False)

    rolling_tv = rolling_segment_shift(
        pd.concat([train, val], ignore_index=True), mm_features, "DeviceTimeStamp", n_segments=4
    )
    rolling_tv.to_csv(shift_dir / "rolling_train_val_segment_shift.csv", index=False)

    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    top_sh = shift_train_val.head(15).sort_values("psi")
    ax.barh(top_sh["feature"], top_sh["psi"])
    ax.axvline(0.25, color="red", linestyle="--", label="PSI = 0.25 heuristic threshold")
    ax.set_xlabel("Population Stability Index (PSI)")
    ax.set_title("Top 15 Shifted Features: Train vs Validation (Covariate Shift != Fault)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(shift_dir / "top_shifted_features_psi.png", dpi=160)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 5. OUT-OF-DISTRIBUTION (OOD) DETECTION
    # ------------------------------------------------------------------
    ood_dir = out / "ood_detection"
    if_thermal = fit_ood_detector(xt_ref, seed=SEED)
    mah_thermal = fit_mahalanobis_detector(xt_ref, quantile=0.99, reg=1e-3)
    if_mm = fit_ood_detector(train[mm_features].astype(float), seed=SEED)
    mah_mm = fit_mahalanobis_detector(train[mm_features].astype(float), quantile=0.99, reg=1e-3)

    ood_val_th = score_ood(if_thermal, xv_ref).join(score_mahalanobis(mah_thermal, xv_ref))
    ood_val_th.insert(0, "sample_id", val["sample_id"].to_numpy())
    ood_val_th.insert(1, "actual_label_audit_only", yv.to_numpy())
    ood_val_th.to_csv(ood_dir / "validation_thermal_ood_scores.csv", index=False)

    ood_val_mm = score_ood(if_mm, val[mm_features].astype(float)).join(
        score_mahalanobis(mah_mm, val[mm_features].astype(float))
    )
    ood_val_mm.insert(0, "sample_id", val["sample_id"].to_numpy())
    ood_val_mm.to_csv(ood_dir / "validation_multimodal_ood_scores.csv", index=False)

    # Evaluate OOD detector separation under controlled stress perturbations (strictly labeled stress-test)
    cont_ref = [c for c in ref_features if c != "Overview:WTI"]
    xv_stress = inject_noise(xv_ref, xt_ref, level=2.0, kind="gaussian", seed=SEED, columns=cont_ref, exclude_binary=True)
    ood_stress_th = score_ood(if_thermal, xv_stress).join(score_mahalanobis(mah_thermal, xv_stress))

    ood_summary = {
        "thermal_isolation_forest": {
            "validation_rows": int(len(ood_val_th)),
            "flagged_count": int(ood_val_th["is_unfamiliar"].sum()),
            "flagged_fraction": float(ood_val_th["is_unfamiliar"].mean()),
            "stress_2sd_flagged_fraction": float(ood_stress_th["is_unfamiliar"].mean()),
        },
        "thermal_mahalanobis": {
            "threshold_99pct_train": float(mah_thermal["threshold"]),
            "flagged_count": int(ood_val_th["is_unfamiliar_mahalanobis"].sum()),
            "flagged_fraction": float(ood_val_th["is_unfamiliar_mahalanobis"].mean()),
            "stress_2sd_flagged_fraction": float(ood_stress_th["is_unfamiliar_mahalanobis"].mean()),
        },
        "multimodal_isolation_forest": {
            "validation_rows": int(len(ood_val_mm)),
            "flagged_count": int(ood_val_mm["is_unfamiliar"].sum()),
            "flagged_fraction": float(ood_val_mm["is_unfamiliar"].mean()),
        },
        "multimodal_mahalanobis": {
            "threshold_99pct_train": float(mah_mm["threshold"]),
            "flagged_count": int(ood_val_mm["is_unfamiliar_mahalanobis"].sum()),
            "flagged_fraction": float(ood_val_mm["is_unfamiliar_mahalanobis"].mean()),
        },
        "limitation": "OOD/novelty detection is not fault detection; synthetic stress inputs do not prove real-world generalization.",
    }
    _save_json(ood_dir / "summary.json", ood_summary)

    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.hist(ood_val_th["anomaly_score"], bins=25, alpha=0.7, label="Clean validation", edgecolor="black")
    ax.hist(ood_stress_th["anomaly_score"], bins=25, alpha=0.5, label="Controlled 2.0-SD stress", edgecolor="black")
    ax.set_xlabel("IsolationForest anomaly score")
    ax.set_ylabel("Sample count")
    ax.set_title("Thermal OOD Anomaly Scores: Clean Validation vs Controlled Stress")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ood_dir / "ood_score_distribution.png", dpi=160)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 6. RELIABILITY POLICY, ABSTENTION & STATISTICAL BLOCK ANALYSIS
    # ------------------------------------------------------------------
    stat_dir = out / "statistical_analysis"
    val_days = val["DeviceTimeStamp"].dt.date.astype(str).to_numpy()
    stat_ref = block_bootstrap_binary_metrics(yv, preds_ref, val_days, n_bootstrap=500, seed=SEED)
    stat_mm = block_bootstrap_binary_metrics(
        yv, mm_model.predict(val[mm_features].astype(float)), val_days, n_bootstrap=500, seed=SEED
    )
    stat_el = block_bootstrap_binary_metrics(
        yv, el_model.predict(val[el_features].astype(float)), val_days, n_bootstrap=500, seed=SEED
    )
    _save_json(
        stat_dir / "temporal_block_bootstrap_summary.json",
        {
            "thermal_only__logistic_regression__seed42": stat_ref,
            "electrical_only__logistic_regression__seed42": stat_el,
            "multimodal__logistic_regression__seed42": stat_mm,
        },
    )

    abst_policies = []
    for conf_thresh in [0.50, 0.70, 0.90]:
        pol = evaluate_abstention_policy(
            yv, probs_ref_mat, min_confidence=conf_thresh,
            ood_mask=ood_val_th["is_unfamiliar"].to_numpy(),
            entropies=ent_ref, max_entropy=0.55,
        )
        pol["min_confidence"] = conf_thresh
        abst_policies.append(pol)
    _save_json(stat_dir / "abstention_policy_tradeoffs.json", abst_policies)

    batch_records = assess_batch_reliability(
        val["sample_id"].astype(str).tolist(),
        xv_ref,
        ref_model,
        model_version=ref_id,
        ood_flags=ood_val_th["is_unfamiliar"].to_numpy(),
        entropies=ent_ref,
        disagreements=ens_val_df["ensemble_disagreement_rate"].to_numpy(),
    )
    batch_summary = summarize_reliability_records(batch_records)
    reliability_records_to_frame(batch_records).to_csv(stat_dir / "validation_reliability_outputs.csv", index=False)
    _save_json(stat_dir / "validation_reliability_summary.json", batch_summary)

    # Top-level registry & summary
    total_runtime = time.perf_counter() - started_all
    reg_df = pd.DataFrame(
        [
            {
                "experiment_id": experiment_meta["experiment_id"],
                "dataset_version": experiment_meta["dataset_version"],
                "model_version": ref_id,
                "modality": ref_mod,
                "split": "validation",
                "seed": SEED,
                "validation_rows": len(val),
                "validation_positives": int(yv.sum()),
                "test_labels_used": False,
                "runtime_seconds": total_runtime,
            }
        ]
    )
    reg_df.to_csv(out / "phase4_experiment_registry.csv", index=False)

    example_idx = int(np.argmax(p_val_ref))
    example_record = batch_records[example_idx]
    clean_ref_metrics = binary_robustness_metrics(yv, preds_ref)

    summary_payload = {
        "experiment": experiment_meta,
        "clean_validation_metrics_reference": clean_ref_metrics,
        "top_permutation_features_thermal": perm_ref.to_dict(orient="records"),
        "top_permutation_features_multimodal": perm_mm.head(10).to_dict(orient="records"),
        "grouped_modality_importance_multimodal": grouped_all.to_dict(orient="records"),
        "high_correlation_pairs_count_0_90": int(len(corr_res["high_correlation_pairs"])),
        "multicollinearity_clusters": corr_res["n_multifeature_clusters"],
        "robustness_comparison": rob_comp.to_dict(orient="records"),
        "calibration_and_uncertainty": cal_rows,
        "top_shifted_features_train_vs_val": shift_train_val.head(10).to_dict(orient="records"),
        "ood_summary": ood_summary,
        "temporal_block_bootstrap": stat_ref,
        "validation_reliability_summary": batch_summary,
        "example_phase5_inference_output": example_record,
        "limitations": [
            "No Phase 3 winner was selected; models/selected/ remains empty due to only 3 validation positives.",
            "Validation contains only 3 positive observations across 2 calendar days, preventing reliable Platt/Isotonic calibration or statistical significance claims.",
            "Overview:WTI is strictly binary {0, 1}; continuous noise/drift was restricted to numeric channels ATI/OLI and electrical telemetry.",
            "Optional `shap` library is not installed; exact interventional linear Shapley was computed for linear models, and tree SHAP is reported as unavailable_dependency.",
            "All stress tests are synthetic perturbations on recorded telemetry and do not prove real-world field generalization.",
        ],
    }
    _save_json(out / "phase4_summary.json", summary_payload)
    _write_phase4_reliability_report(out / "phase4_reliability_report.md", summary_payload)
    return summary_payload


def _write_phase4_reliability_report(path: Path, s: dict[str, Any]) -> None:
    lines = [
        "# Phase 4 Reliability Report",
        "",
        f"**Reference Model:** `{s['experiment']['reference_model_version']}`  ",
        f"**Selection Status:** {s['experiment']['selection_status']}  ",
        f"**Evaluation Split:** `validation` (`n={s['experiment']['validation_rows']}`, positives=`{s['experiment']['validation_positives']}`)  ",
        f"**Test Labels Used:** `{s['experiment']['test_labels_used']}`",
        "",
        "## Key Measured Findings",
        f"- **Clean validation (reference):** Macro-F1 = `{s['clean_validation_metrics_reference']['macro_f1']:.4f}`, "
        f"Balanced Accuracy = `{s['clean_validation_metrics_reference']['balanced_accuracy']:.4f}`, "
        f"FP = `{s['clean_validation_metrics_reference']['fp']}`, TP = `{s['clean_validation_metrics_reference']['tp']}`.",
        f"- **Correlated inputs:** `{s['high_correlation_pairs_count_0_90']}` feature pairs have `|Spearman rho| >= 0.90` across `{s['multicollinearity_clusters']}` multi-feature clusters.",
        f"- **OOD flags (IsolationForest on validation):** `{s['ood_summary']['thermal_isolation_forest']['flagged_count']}` / `{s['ood_summary']['thermal_isolation_forest']['validation_rows']}` (`{s['ood_summary']['thermal_isolation_forest']['flagged_fraction']:.2%}`) thermal rows; `{s['ood_summary']['multimodal_isolation_forest']['flagged_count']}` multimodal rows.",
        f"- **Reliability manager summary:** `{s['validation_reliability_summary']['status_counts']}`",
        "",
        "## Limitations",
        *[f"- {item}" for item in s["limitations"]],
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    res = run_phase4()
    print(json.dumps({"status": "completed", "validation_rows": res["experiment"]["validation_rows"],
                      "reliability_statuses": res["validation_reliability_summary"]["status_counts"]}, indent=2))
