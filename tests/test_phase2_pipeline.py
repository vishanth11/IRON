import pandas as pd
import pytest

from src.acquisition.dataset_adapter import expected_file_status
from src.acquisition.data_integrator import audit_bundle, integrate_asof, integrate_exact
from src.acquisition.timestamp_manager import timestamp_diagnostics
from src.dataset.dataset_builder import build_window_table, paired_sample_ids
from src.dataset.dataset_splitter import chronological_split
from src.dataset.leakage_audit import audit_feature_label_dependencies, validate_no_target_features
from src.dataset.window_generator import generate_windows
from src.features.temporal_features import temporal_features
from src.preprocessing.electrical import process_electrical
from src.preprocessing.quality_control import quality_flags
from src.preprocessing.thermal import process_thermal


def test_expected_file_status_marks_missing_without_fallback(tmp_path):
    assert set(expected_file_status(tmp_path).values()) == {"missing"}


def test_timestamp_diagnostics_handles_duplicates_and_irregular_intervals():
    frame = pd.DataFrame({"ts": ["2025-01-01T00:00Z", "2025-01-01T00:01Z", "2025-01-01T00:01Z"]})
    result = timestamp_diagnostics(frame, "ts")
    assert result["duplicate_timestamps"] == 1
    assert result["interval_seconds"]["median"] == 30


def test_exact_integration_is_outer_and_rejects_duplicate_timestamps():
    a = pd.DataFrame({"ts": ["2025-01-01T00:00Z", "2025-01-01T00:01Z"], "x": [1, 2]})
    b = pd.DataFrame({"ts": ["2025-01-01T00:01Z", "2025-01-01T00:02Z"], "y": [3, 4]})
    out = integrate_exact({"a": a, "b": b}, "ts")
    assert len(out) == 3
    assert int(out["missing_data_flag"].sum()) == 2
    with pytest.raises(ValueError, match="duplicate"):
        integrate_exact({"a": pd.concat([a, a.iloc[[0]]])}, "ts")


def test_asof_integration_preserves_time_delta_and_marks_stale():
    a = pd.DataFrame({"ts": pd.to_datetime(["2025-01-01T00:02Z", "2025-01-01T00:10Z"]), "v": [1, 2]})
    b = pd.DataFrame({"ts": pd.to_datetime(["2025-01-01T00:01Z"]), "temp": [20]})
    out = integrate_asof({"a": a, "b": b}, "ts", "2min")
    assert out["b:stale"].tolist() == [False, True]
    assert out["b:time_difference_seconds"].iloc[0] == -60


def test_processing_separates_numeric_thermal_and_indicator_semantics():
    frame = pd.DataFrame({"amps": [1, 2, 3], "temp": [20.0, 22.0, 23.0], "alarm": [0, 1, 1]})
    electrical = process_electrical(frame, ["amps"])
    thermal = process_thermal(frame, continuous_columns=["temp"], indicator_columns=["alarm"])
    assert "amps__diff" in electrical
    assert "temp__slope_per_observation" in thermal
    assert "alarm__changed" in thermal
    assert "alarm__slope_per_observation" not in thermal


def test_temporal_features_are_past_only_and_split_is_chronological():
    frame = pd.DataFrame({"ts": range(10), "x": range(10)})
    features = temporal_features(frame, ["x"], lags=(1,), windows=(3,))
    assert features["x__lag_1"].iloc[4] == 3
    splits = chronological_split(frame, "ts", gap=1)
    assert splits["train"]["ts"].max() < splits["validation"]["ts"].min()
    assert splits["validation"]["ts"].max() < splits["test"]["ts"].min()


def test_sample_ids_and_paired_subset_are_consistent():
    frame = pd.DataFrame({"ts": ["a", "b"], "e": [1, 2], "t": [10, None], "y": [0, 1]})
    built = build_window_table(frame, timestamp_column="ts", target_column="y")
    assert len(set(built.sample_id)) == 2
    assert paired_sample_ids(built, ["e"], ["t"]) == [built.sample_id.iloc[0]]


def test_window_generation_and_target_leakage_guard():
    frame = pd.DataFrame({"ts": range(5), "x": range(5), "alarm": [0, 0, 1, 1, 0]})
    windows = generate_windows(frame, timestamp_column="ts", feature_columns=["x"],
                               target_column="alarm", lookback=2)
    assert len(windows) == 4
    assert windows["features"].iloc[0] == [[0], [1]]
    report = audit_feature_label_dependencies(frame, "alarm", ["x"], ["alarm"])
    assert report["status"] == "no_direct_dependency_found"
    with pytest.raises(ValueError, match="leakage"):
        validate_no_target_features(frame, "alarm", ["alarm"])


def test_quality_flags_and_audit_are_data_derived():
    frame = pd.DataFrame({"ts": ["2025-01-01T00:00Z"], "x": [None]})
    flagged = quality_flags(frame, ["x"])
    assert bool(flagged["missing_data_flag"].iloc[0])
    audit = audit_bundle({"x.csv": frame}, "ts")
    assert audit["files"]["x.csv"]["rows"] == 1
