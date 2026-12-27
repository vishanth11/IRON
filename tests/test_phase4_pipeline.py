"""Comprehensive unit and integration tests for Phase 4 modules and artifacts."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.dashboard.data_access import (
    explain_validation_sample,
    get_dataset_overview,
    get_phase3_artifacts,
    get_phase4_artifacts,
    run_interactive_perturbation,
)
from src.evaluation.reliability_metrics import summarize_reliability_records
from src.evaluation.robustness_comparison import compare_model_robustness
from src.evaluation.robustness_metrics import binary_robustness_metrics
from src.evaluation.statistical_analysis import block_bootstrap_binary_metrics
from src.evaluation.uncertainty_evaluation import evaluate_uncertainty_separation
from src.interpretability.feature_importance import coefficient_analysis, native_importance
from src.interpretability.grouped_importance import analyze_feature_correlations, grouped_permutation_importance
from src.interpretability.local_explanations import explain_linear_row, explain_prediction
from src.interpretability.permutation_importance import (
    class_specific_permutation_importance,
    compute_permutation_importance,
)
from src.interpretability.shap_explainer import exact_linear_shapley, explain_with_shap
from src.reliability.distribution_shift import compare_segments, rolling_segment_shift
from src.reliability.ood_detection import (
    fit_mahalanobis_detector,
    fit_ood_detector,
    score_mahalanobis,
    score_ood,
)
from src.reliability.prediction_abstention import evaluate_abstention_policy
from src.reliability.reliability_manager import (
    assess_batch_reliability,
    reliability_output,
)
from src.robustness.missing_data_tests import evaluate_missing_scenario, inject_random_missingness
from src.robustness.noise_injection import continuous_numeric_columns, inject_noise
from src.robustness.robustness_runner import run_model_stress_suite
from src.robustness.sensor_drift import apply_drift
from src.robustness.sensor_dropout import dropout, flip_binary_indicator, temporary_dropout_interval
from src.uncertainty.calibration import (
    calibration_summary,
    expected_calibration_error,
    fit_validation_calibrator,
)
from src.uncertainty.ensemble_uncertainty import fit_bootstrap_ensemble, predict_ensemble_uncertainty
from src.uncertainty.entropy import normalized_entropy, predictive_entropy, probability_margin
from src.uncertainty.mc_dropout import MCDropoutMLP, mc_dropout_predict
from src.uncertainty.probability_analysis import probability_vs_error_bins


def _synthetic_binary_data(n: int = 80, seed: int = 42):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0.0, 1.0, n)
    x2 = 0.98 * x1 + rng.normal(0.0, 0.05, n)  # strongly correlated with x1
    b1 = (rng.random(n) > 0.7).astype(float)
    const = np.zeros(n, dtype=float)
    y = ((x1 + 0.5 * b1) > 0.4).astype(int)
    x = pd.DataFrame({"x1": x1, "x2": x2, "b1": b1, "const": const})
    return x, pd.Series(y)


def _fit_lr(x: pd.DataFrame, y: pd.Series):
    pipe = Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=1000, random_state=42))])
    pipe.fit(x, y)
    return pipe


def test_explainability_global_shap_local_and_grouped():
    x, y = _synthetic_binary_data(80)
    lr = _fit_lr(x, y)
    rf = RandomForestClassifier(n_estimators=20, random_state=42).fit(x, y)

    perm = compute_permutation_importance(lr, x, y, repeats=5, seed=42)
    assert list(perm["feature"]) and len(perm) == 4

    cperm = class_specific_permutation_importance(lr, x, y, repeats=3, seed=42)
    assert set(cperm["target_class"]) == {0, 1}

    nat = native_importance(lr, list(x.columns))
    assert len(nat) == 4
    coefs = coefficient_analysis(lr, list(x.columns))
    assert "causal_disclaimer" in coefs.columns

    # Exact linear Shapley dimensions and additivity
    shap_lin = exact_linear_shapley(lr, x.iloc[:10], x)
    assert shap_lin["values"].shape == (10, 4)
    assert shap_lin["max_additivity_error"] < 1e-10

    # Unsupported tree SHAP falls back explicitly without fabricating values
    shap_tree = explain_with_shap(rf, x.iloc[:5], x)
    assert shap_tree["status"] in {"computed", "unavailable_dependency"}

    # Local explanations for linear and tree models
    local_lin = explain_linear_row(lr, x.iloc[[0]])
    assert len(local_lin) == 4
    local_rf = explain_prediction(rf, x.iloc[[0]], x, model_version="rf_test", sample_id="s0")
    assert local_rf["sample_id"] == "s0"
    assert len(local_rf["contributions"]) == 4

    # Unsupported explanation edge cases
    dummy = DummyClassifier(strategy="most_frequent").fit(x, y)
    with pytest.raises(NotImplementedError):
        explain_linear_row(dummy, x.iloc[[0]])
    with pytest.raises(ValueError, match="Background DataFrame"):
        explain_prediction(rf, x.iloc[[0]], None, model_version="rf_test", sample_id="s0")

    # Correlation clustering & grouped permutation importance
    corr_res = analyze_feature_correlations(x, method="spearman", threshold=0.90)
    assert corr_res["n_multifeature_clusters"] >= 1
    grp = grouped_permutation_importance(lr, x, y, {"g_corr": ["x1", "x2"], "g_bin": ["b1"]}, repeats=5, seed=42)
    assert set(grp["group"]) == {"g_corr", "g_bin"}


def test_robustness_noise_drift_dropout_and_missing_data():
    x, y = _synthetic_binary_data(80)
    lr = _fit_lr(x, y)

    # Binary indicators excluded from continuous noise and drift
    cont = continuous_numeric_columns(x, ["x1", "x2", "b1"])
    assert "b1" not in cont
    noisy_a = inject_noise(x, x, level=0.2, kind="gaussian", seed=7, exclude_binary=True)
    noisy_b = inject_noise(x, x, level=0.2, kind="gaussian", seed=7, exclude_binary=True)
    pd.testing.assert_frame_equal(noisy_a, noisy_b)
    assert (noisy_a["b1"] == x["b1"]).all()

    drifted = apply_drift(x, x, end_level=0.3, mode="linear", exclude_binary=True)
    assert (drifted["b1"] == x["b1"]).all()
    assert drifted["x1"].iloc[-1] != x["x1"].iloc[-1]

    flipped = flip_binary_indicator(x, "b1", flip_rate=0.5, seed=42)
    assert set(flipped["b1"].unique()).issubset({0.0, 1.0})

    dropped = dropout(x, ["x1"], mode="nan")
    assert dropped["x1"].isna().all()
    temp_drop = temporary_dropout_interval(x, ["x1"], start_pos=2, length=5, mode="nan")
    assert int(temp_drop["x1"].isna().sum()) == 5

    clean_pred = lr.predict(x)
    clean_metrics = binary_robustness_metrics(y, clean_pred)
    miss_res = evaluate_missing_scenario(
        lr, dropped, y, clean_pred, clean_metrics, scenario_name="drop_x1", policy="raw_nan"
    )
    assert miss_res["status"] == "abstain_incomplete_input"

    rand_miss = inject_random_missingness(x, ["x1"], rate=0.2, seed=42)
    assert int(rand_miss["x1"].isna().sum()) > 0

    stress_df = run_model_stress_suite(lr, "lr_test", "multimodal", x, x, y, seed=42)
    comp = compare_model_robustness(stress_df)
    assert comp["abstained_dropout_scenarios"].iloc[0] >= 2


def test_uncertainty_calibration_entropy_ensemble_and_mc_dropout():
    x, y = _synthetic_binary_data(120)
    lr = _fit_lr(x, y)
    probs = lr.predict_proba(x)

    # Zero probability edge case & NaN guard
    ent_zero = predictive_entropy(np.array([[1.0, 0.0], [0.5, 0.5]]))
    assert ent_zero[0] == pytest.approx(0.0)
    assert ent_zero[1] == pytest.approx(np.log(2.0))
    with pytest.raises(ValueError):
        predictive_entropy(np.array([[np.nan, 0.5]]))

    norm_ent = normalized_entropy(probs)
    assert ((norm_ent >= 0.0) & (norm_ent <= 1.0)).all()
    assert len(probability_margin(probs)) == len(x)

    # Calibration summary & insufficient-positive guard vs adequate Platt fit
    csum = calibration_summary(y, probs[:, 1])
    assert 0.0 <= csum["brier_score"] <= 1.0
    assert 0.0 <= expected_calibration_error(y, probs[:, 1]) <= 1.0

    guard = fit_validation_calibrator(np.array([0, 0, 0, 1, 1]), np.array([0.1, 0.2, 0.3, 0.8, 0.9]), min_positives=10)
    assert guard["status"] == "not_fitted_insufficient_class_support"

    fitted = fit_validation_calibrator(y, probs[:, 1], method="platt", min_positives=5)
    assert fitted["status"] == "fitted_on_validation"
    assert fitted["calibrated_probabilities"].shape == (len(y),)

    # Single-class edge case in calibration guard
    single_cls = fit_validation_calibrator(np.zeros(20, dtype=int), np.full(20, 0.1), min_positives=5)
    assert single_cls["status"] == "not_fitted_insufficient_class_support"

    # Ensemble disagreement & reproducibility
    ens = fit_bootstrap_ensemble("logistic_regression", x, y, n_members=5, seed=42)
    ens_u1 = predict_ensemble_uncertainty(ens, x)
    ens_u2 = predict_ensemble_uncertainty(ens, x)
    pd.testing.assert_frame_equal(ens_u1, ens_u2)
    assert "ensemble_disagreement_rate" in ens_u1.columns

    sep = evaluate_uncertainty_separation(y, lr.predict(x), predictive_entropy(probs), ens_u1["ensemble_disagreement_rate"])
    assert sep["n_total"] == len(y)
    assert not probability_vs_error_bins(y, lr.predict(x), probs).empty

    # MC Dropout stochastic pass verification
    net = MCDropoutMLP(input_dim=4, hidden_dim=16, dropout_rate=0.3)
    mc1 = mc_dropout_predict(net, x.iloc[:12].to_numpy(dtype=np.float32), n_passes=12, seed=99)
    mc2 = mc_dropout_predict(net, x.iloc[:12].to_numpy(dtype=np.float32), n_passes=12, seed=99)
    assert mc1["active_dropout_layers"] == 2
    assert mc1["max_stochastic_pass_diff"] > 0.0
    np.testing.assert_allclose(mc1["mean_probabilities"], mc2["mean_probabilities"])


def test_distribution_shift_ood_abstention_reliability_and_bootstrap():
    x, y = _synthetic_binary_data(100)
    lr = _fit_lr(x, y)

    shifted = x.copy()
    shifted["x1"] = shifted["x1"] + 3.0
    shift_df = compare_segments(x, shifted)
    assert shift_df.iloc[0]["feature"] == "x1"
    assert shift_df.iloc[0]["psi"] > 0.5

    x_ts = x.copy()
    x_ts["ts"] = pd.date_range("2025-01-01", periods=len(x), freq="15min")
    rolling = rolling_segment_shift(x_ts, ["x1", "x2"], "ts", n_segments=3)
    assert len(rolling) == 2

    # OOD detectors flag far-out points
    if_det = fit_ood_detector(x, seed=42)
    mah_det = fit_mahalanobis_detector(x, quantile=0.95)
    far = x.iloc[:5].copy() + 25.0
    assert bool(score_ood(if_det, far)["is_unfamiliar"].all())
    assert bool(score_mahalanobis(mah_det, far)["is_unfamiliar_mahalanobis"].all())

    # Structured Phase 5 reliability interface & abstention
    out_ok = reliability_output(
        sample_id="id1", model_version="v1", predicted_class=1,
        class_probabilities={"0": 0.1, "1": 0.9}, predictive_entropy=0.32,
        data_quality_status="complete", ood_status="in_distribution",
    )
    assert set(out_ok.keys()) == {
        "sample_id", "model_version", "predicted_class", "class_probabilities",
        "predictive_entropy", "ensemble_disagreement", "data_quality_status",
        "ood_status", "reliability_status", "prediction_available",
    }
    assert out_ok["prediction_available"] is True

    out_ood = reliability_output(
        sample_id="id2", model_version="v1", predicted_class=1,
        class_probabilities={"0": 0.1, "1": 0.9}, ood_status="out_of_distribution",
    )
    assert out_ood["prediction_available"] is False
    assert out_ood["predicted_class"] is None
    assert out_ood["reliability_status"] == "Out-of-Distribution Input"

    x_inc = x.iloc[:4].copy()
    x_inc.iloc[0, 0] = np.nan
    batch = assess_batch_reliability(["a", "b", "c", "d"], x_inc, lr, model_version="v1")
    assert batch[0]["reliability_status"] == "Sensor Data Incomplete"
    assert batch[0]["prediction_available"] is False
    summ = summarize_reliability_records(batch)
    assert summ["incomplete_count"] == 1

    pol = evaluate_abstention_policy(y, lr.predict_proba(x), min_confidence=0.8)
    assert 0.0 <= pol["coverage"] <= 1.0

    # Insufficient temporal blocks guard
    blocks = np.repeat(np.arange(10), 10)
    y_sparse = np.zeros(100, dtype=int)
    y_sparse[0] = 1
    boot = block_bootstrap_binary_metrics(y_sparse, y_sparse, blocks, n_bootstrap=20, min_positive_blocks=5)
    assert boot["inference_status"] == "descriptive_only_insufficient_positive_blocks"
    assert boot["statistical_significance_claimed"] is False


def test_phase4_saved_artifacts_and_dashboard_integration():
    p4_summary = Path("reports/phase4/phase4_summary.json")
    if not p4_summary.is_file():
        pytest.skip("Phase 4 outputs not generated")

    ov = get_dataset_overview(".")
    assert ov["paired_multimodal_records"] == 17647
    p3 = get_phase3_artifacts(".")
    assert len(p3["registry"]) == 15
    p4 = get_phase4_artifacts(".")
    assert p4["summary"]["experiment"]["test_labels_used"] is False

    # Actual validation sample explanation & reproducible perturbation via dashboard backend
    sample_id = str(p4["uncertainty_rows"]["sample_id"].iloc[0])
    expl = explain_validation_sample(sample_id, model_id="thermal_only__logistic_regression__seed42", root=".")
    assert expl["sample_id"] == sample_id
    assert len(expl["contributions"]) == 3

    pert1 = run_interactive_perturbation(perturbation_type="gaussian_noise", level=0.20, seed=4204, root=".")
    pert2 = run_interactive_perturbation(perturbation_type="gaussian_noise", level=0.20, seed=4204, root=".")
    assert pert1["status"] == "scored"
    assert pert1["perturbed_metrics"]["macro_f1"] == pytest.approx(pert2["perturbed_metrics"]["macro_f1"])

    pert_nan = run_interactive_perturbation(perturbation_type="single_channel_dropout_nan", root=".")
    assert pert_nan["status"] == "abstain_incomplete_input"
