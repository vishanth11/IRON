"""Phase 8 end-to-end integration, system failure, and regression tests."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.acquisition.dataset_adapter import expected_file_status
from src.dashboard.data_access import (
    get_dataset_overview,
    get_phase3_artifacts,
    get_phase4_artifacts,
    get_phase6_artifacts,
)
from src.dashboard.hardware_bridge import HardwareDashboardBridge
from src.dashboard.monitoring_bridge import MonitoringBridge
from src.monitoring.database import MonitoringDatabase
from src.runtime.hardware_pipeline import HardwareAcquisitionPipeline
from src.runtime.model_loader import ModelLoadError
from src.runtime.replay_controller import ReplayController


def test_end_to_end_replay_restart_and_persistence(tmp_path: Path):
    paired = Path("data/processed/distributed_transformer_paired.csv")
    if not paired.is_file():
        pytest.skip("Primary paired dataset missing")

    db_path = tmp_path / "phase8_system.db"
    ctrl1 = ReplayController(db_path=db_path, root=".")
    st = ctrl1.start(paired, max_records=10, fast_mode=True)
    sid = st["session_id"]
    ctrl1.step_forward(4)
    ctrl1.stop()
    ctrl1.close()

    # Simulated service restart: new controller opens same SQLite DB and reads persisted history
    ctrl2 = ReplayController(db_path=db_path, root=".")
    try:
        sessions = ctrl2.db.get_sessions()
        assert len(sessions) == 1
        assert sessions[0]["session_id"] == sid
        assert sessions[0]["session_status"] == "STOPPED"
        assert len(ctrl2.db.get_predictions(session_id=sid)) == 4
    finally:
        ctrl2.close()


def test_system_failure_modes_missing_data_and_bad_model(tmp_path: Path):
    # Missing dataset directory cleanly stays in dataset-not-loaded state
    status = expected_file_status(tmp_path / "empty_raw")
    assert set(status.values()) == {"missing"}

    ctrl = ReplayController(db_path=tmp_path / "fail.db", root=".")
    try:
        with pytest.raises(ModelLoadError):
            ctrl.start("data/processed/distributed_transformer_paired.csv", model_id="does_not_exist")
        assert ctrl.status()["state"] == "ERROR"
    finally:
        ctrl.close()


def test_regression_and_dashboard_artifact_consistency():
    ov = get_dataset_overview(".")
    assert ov["paired_multimodal_records"] == 17647
    p3 = get_phase3_artifacts(".")
    assert len(p3["registry"]) == 15
    assert p3["selected_models"] == []

    p4 = get_phase4_artifacts(".")
    assert p4["summary"]["experiment"]["test_labels_used"] is False

    p6 = get_phase6_artifacts(".")
    assert p6["consistency"]["onnx_export_status"] == "unavailable_dependency"
    assert all(v["prediction_agreement"] == 1.0 for v in p6["consistency"]["variants"])

    # Database schema v2 tables verified
    db = MonitoringDatabase(":memory:")
    try:
        tables = {r["name"] for r in db.query("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"replay_sessions", "predictions", "alerts", "sensor_events", "system_events", "replay_snapshots", "hardware_measurements", "hardware_health_events"}.issubset(tables)
    finally:
        db.close()
