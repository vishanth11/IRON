"""Tests for Phase 3 experiment artifacts, modality consistency, leakage guards, and reproducibility."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.evaluation.classification_metrics import calculate_binary_metrics
from src.evaluation.fusion_analysis import compare_modalities
from src.models.baseline_models import MODEL_CONFIGS, build_estimator


def test_phase3_model_factory_builds_all_configured_families():
    x = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0], "b": [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]})
    y = pd.Series([0, 0, 0, 1, 1, 1])
    for name in MODEL_CONFIGS:
        est = build_estimator(name, random_seed=42)
        est.fit(x, y)
        preds = est.predict(x)
        assert preds.shape == (len(x),)
        assert set(np.unique(preds)).issubset({0, 1})


def test_binary_metrics_and_fusion_comparison():
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 0, 1]
    m = calculate_binary_metrics(y_true, y_pred, [0.1, 0.6, 0.4, 0.9])
    assert m["accuracy"] == pytest.approx(0.5)
    assert m["balanced_accuracy"] == pytest.approx(0.5)
    assert m["true_positive"] == 1
    assert m["false_positive"] == 1

    rows = pd.DataFrame([
        {"model": "lr", "modality": "electrical_only", "macro_f1": 0.5, "balanced_accuracy": 0.5, "false_positive": 1, "model_size_bytes": 100, "latency_median_ms": 1.0},
        {"model": "lr", "modality": "thermal_only", "macro_f1": 0.8, "balanced_accuracy": 0.75, "false_positive": 0, "model_size_bytes": 80, "latency_median_ms": 0.5},
        {"model": "lr", "modality": "multimodal", "macro_f1": 0.7, "balanced_accuracy": 0.7, "false_positive": 1, "model_size_bytes": 150, "latency_median_ms": 1.2},
    ])
    comp = compare_modalities(rows)
    assert comp["best_individual_modality"].iloc[0] == "thermal_only"
    assert comp["fusion_macro_f1_delta"].iloc[0] == pytest.approx(-0.1)


def test_phase3_saved_artifacts_preserve_paired_population_and_reload():
    reg_path = Path("reports/experiments/experiment_registry.csv")
    if not reg_path.is_file():
        pytest.skip("Phase 3 experiment registry not generated")
    registry = pd.read_csv(reg_path)
    assert len(registry) == 15
    assert set(registry["modality"]) == {"electrical_only", "thermal_only", "multimodal"}

    meta_files = sorted(Path("models/metadata").glob("*.json"))
    assert len(meta_files) == 15
    expected_test_ids = None
    for mf in meta_files:
        meta = json.loads(mf.read_text(encoding="utf-8"))
        train_ids = set(meta["train_sample_ids"])
        val_ids = set(meta["validation_sample_ids"])
        test_ids = set(meta["test_sample_ids"])
        assert train_ids.isdisjoint(val_ids)
        assert train_ids.isdisjoint(test_ids)
        assert val_ids.isdisjoint(test_ids)
        if expected_test_ids is None:
            expected_test_ids = test_ids
        else:
            assert test_ids == expected_test_ids

        features = meta["feature_list"]
        assert "Overview:OTI_A" not in features
        assert "Overview:OTI_T" not in features
        assert "Overview:OTI" not in features
        if meta["input_modality"] == "electrical_only":
            assert not any(f.startswith("Overview:") for f in features)
        elif meta["input_modality"] == "thermal_only":
            assert all(f.startswith("Overview:") for f in features)

    ckpt = Path("models/checkpoints/thermal_only__logistic_regression__seed42.joblib")
    model = joblib.load(ckpt)
    sample = pd.DataFrame([{"Overview:WTI": 0.0, "Overview:ATI": 25.0, "Overview:OLI": 70.0}])
    probs = model.predict_proba(sample)
    assert probs.shape == (1, 2)
    assert np.isclose(probs.sum(), 1.0)
