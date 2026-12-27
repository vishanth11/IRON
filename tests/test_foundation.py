import pandas as pd
import pytest

from src.acquisition.data_adapter import apply_column_mapping
from src.acquisition.data_validator import inspect_dataset
from src.acquisition.file_loader import load_dataset


def test_csv_loader(tmp_path):
    path = tmp_path / "recording.csv"
    path.write_text("timestamp,current_a\n2025-01-01T00:00:00Z,1.2\n", encoding="utf-8")
    frame = load_dataset(path)
    assert list(frame.columns) == ["timestamp", "current_a"]
    assert len(frame) == 1


def test_validator_reports_timestamp_and_missing_values():
    frame = pd.DataFrame({"timestamp": ["2025-01-01T00:00:00Z", "bad"], "x": [1.0, None]})
    report = inspect_dataset(frame)
    assert report["status"] == "valid"
    assert report["timestamp"]["invalid_count"] == 1
    assert report["missing_values"] == {"x": 1}


def test_mapping_requires_existing_unique_columns():
    frame = pd.DataFrame({"Ia": [1], "Ib": [2]})
    assert list(apply_column_mapping(frame, {"Ia": "current_a"}).columns) == ["current_a", "Ib"]
    with pytest.raises(ValueError):
        apply_column_mapping(frame, {"missing": "current_a"})
    with pytest.raises(ValueError):
        apply_column_mapping(frame, {"Ia": "current", "Ib": "current"})
