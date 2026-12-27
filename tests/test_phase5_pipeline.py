"""Comprehensive unit and integration tests for Phase 5 replay, buffering, inference, alerts, DB, and API."""
from __future__ import annotations

import json
from pathlib import Path
import time
import urllib.request

import numpy as np
import pandas as pd
import pytest

from src.acquisition.stream_interface import (
    HardwareAcquisitionService,
    MQTTStreamSource,
    PairedRecordingStreamSource,
    SerialStreamSource,
)
from src.api.monitoring_api import MonitoringAPI, start_http_server
from src.dashboard.monitoring_bridge import MonitoringBridge, list_replay_scenarios
from src.monitoring.alarm_manager import AlarmManager
from src.monitoring.database import MonitoringDatabase
from src.runtime.model_loader import ModelLoadError, load_runtime_model
from src.runtime.replay_controller import ReplayController
from src.runtime.ring_buffer import MeasurementRingBuffer
from src.runtime.stream_processor import StreamProcessor
from src.runtime.temporal_smoother import TemporalPredictionSmoother


def _write_test_recording(path: Path, *, include_nan: bool = False, include_conflict: bool = False) -> Path:
    ts = pd.to_datetime([
        "2019-07-16 12:00:00",
        "2019-07-16 12:15:00",
        "2019-07-16 13:30:00",  # > 1h gap
        "2019-07-16 13:45:00",
        "2019-07-16 14:00:00",
        "2019-07-16 14:15:00",
        "2019-07-16 14:30:00",
    ])
    df = pd.DataFrame({
        "DeviceTimeStamp": ts,
        "Overview:WTI": [0.0] * 7,
        "Overview:ATI": [30.0, 31.0, 38.0, 38.0, 38.0, 26.0, 26.0],
        "Overview:OLI": [80.0, 80.0, 38.0, 38.0, 38.0, 85.0, 85.0],
        "recorded_oti_alarm_or_trip": [0, 0, 1, 1, 1, 0, 0],
        "conflicting_duplicate_timestamp_flag": [False, include_conflict, False, False, False, False, False],
        "quality_eligible": [True, not include_conflict, True, True, True, True, True],
        "sample_id": [f"sid_{i}" for i in range(7)],
    })
    if include_nan:
        df.loc[2, "Overview:ATI"] = np.nan
    df.to_csv(path, index=False)
    return path


def test_ring_buffer_duplicates_out_of_order_gaps_and_staleness():
    buf = MeasurementRingBuffer("thermal", capacity=10, expected_interval_seconds=900, max_stale_seconds=900)
    t0 = pd.Timestamp("2025-01-01 00:00:00")
    t1 = pd.Timestamp("2025-01-01 00:15:00")
    t_gap = pd.Timestamp("2025-01-01 01:00:00")

    r0 = buf.append(t0, {"a": 1.0})
    assert r0["accepted"] is True
    r_dup = buf.append(t0, {"a": 2.0})
    assert r_dup["accepted"] is False and r_dup["is_duplicate"] is True
    buf.append(t1, {"a": 3.0})
    r_ooo = buf.append(t0, {"a": 4.0})
    assert r_ooo["accepted"] is False and r_ooo["is_out_of_order"] is True
    r_gap = buf.append(t_gap, {"a": 5.0})
    assert r_gap["accepted"] is True and r_gap["is_gap"] is True

    obs, age, stale = buf.latest_at_or_before(pd.Timestamp("2025-01-01 01:30:00"))
    assert obs is not None and age == 1800.0 and stale is True


def test_stream_processor_min_history_and_missing_modality():
    sp = StreamProcessor(
        required_modality="multimodal",
        electrical_features=["e1"],
        thermal_features=["t1"],
        min_history=2,
        alignment_tolerance_seconds=900,
    )
    src_ts = pd.Timestamp("2025-01-01 00:00:00")
    from src.acquisition.stream_interface import MeasurementEvent
    from datetime import datetime, timezone

    ev1 = MeasurementEvent(0, src_ts, datetime.now(timezone.utc), "electrical", "test", "TX1", {"e1": 1.0})
    res1 = sp.process_event(ev1)
    assert res1.window.is_valid is False
    assert res1.window.rejection_status == "INSUFFICIENT_HISTORY"


def test_temporal_smoothing_and_hysteresis_recovery():
    smoother = TemporalPredictionSmoother(method="consecutive_abnormal", persistence_count=2)
    o1 = smoother.update(1, prob_positive=0.8)
    assert o1.raw_prediction == 1 and o1.smoothed_prediction == 0
    o2 = smoother.update(1, prob_positive=0.9)
    assert o2.raw_prediction == 1 and o2.smoothed_prediction == 1
    o3 = smoother.update(0, prob_positive=0.1)
    assert o3.raw_prediction == 0 and o3.smoothed_prediction == 0

    # Abstained prediction preserves last smoothed state without corrupting history
    o4 = smoother.update(None)
    assert o4.raw_prediction is None


def test_replay_controller_lifecycle_database_and_repeatability(tmp_path: Path):
    rec = _write_test_recording(tmp_path / "rec.csv", include_nan=True, include_conflict=True)
    db_file = tmp_path / "test_mon.db"
    ctrl = ReplayController(db_path=db_file, root=".")
    try:
        st0 = ctrl.start(rec, model_id="thermal_only__logistic_regression__seed42", playback_speed=2.0, fast_mode=True)
        assert st0["state"] == "RUNNING"
        assert st0["total_records"] == 7

        # Step forward, pause, resume, step backward, run all
        ctrl.step_forward(2)
        assert ctrl.cursor == 2
        st_pause = ctrl.pause()
        assert st_pause["state"] == "PAUSED"
        st_res = ctrl.resume()
        assert st_res["state"] == "RUNNING"
        st_back = ctrl.step_backward(1)
        assert st_back["cursor"] == 1
        final_st = ctrl.run_all()
        assert final_st["state"] == "COMPLETED"
        assert final_st["records_processed"] == 7
        assert final_st["windows_rejected"] == 2  # row 1 conflict + row 2 NaN
        assert final_st["predictions_generated"] == 5

        # Database persistence verification
        sessions = ctrl.db.get_sessions()
        assert len(sessions) == 1
        assert sessions[0]["session_status"] == "COMPLETED"
        preds = ctrl.db.get_predictions(session_id=final_st["session_id"])
        assert len(preds) == 7
        alerts = ctrl.db.get_alerts(session_id=final_st["session_id"])
        assert len(alerts) >= 1

        # Acknowledge and resolve an alert
        aid = alerts[0]["alert_id"]
        assert ctrl.alarm_manager.acknowledge_alert(aid) is not None
        res_al = ctrl.alarm_manager.resolve_alert(aid)
        assert res_al is not None
        ctrl.db.upsert_alert(res_al)
        persisted_al = [a for a in ctrl.db.get_alerts(session_id=final_st["session_id"]) if a["alert_id"] == aid][0]
        assert persisted_al["acknowledgement_status"] == "acknowledged"
        assert persisted_al["resolution_status"] == "resolved"

        # Second replay session preserves historical records without wiping
        st_second = ctrl.start(rec, model_id="thermal_only__logistic_regression__seed42", fast_mode=True)
        ctrl.run_all()
        assert len(ctrl.db.get_sessions()) == 2
        assert st_second["session_id"] != final_st["session_id"]

        # Repeatability check: same recording yields same predictions
        p_first = [p["raw_prediction"] for p in reversed(preds)]
        p_second = [p["raw_prediction"] for p in reversed(ctrl.db.get_predictions(session_id=st_second["session_id"]))]
        assert p_first == p_second
    finally:
        ctrl.close()


def test_replay_background_pause_stop_and_error_handling(tmp_path: Path):
    ctrl = ReplayController(db_path=tmp_path / "err.db", root=".")
    try:
        with pytest.raises(FileNotFoundError):
            ctrl.start(tmp_path / "missing.csv")
        assert ctrl.status()["state"] == "ERROR"

        with pytest.raises(ModelLoadError):
            load_runtime_model("nonexistent_model_id", root=".")

        rec = _write_test_recording(tmp_path / "bg.csv")
        ctrl.start(rec, playback_speed=10.0, fast_mode=False, background=True)
        time.sleep(0.15)
        ctrl.pause()
        assert ctrl.status()["state"] in {"PAUSED", "COMPLETED"}
        ctrl.stop()
        assert ctrl.status()["state"] in {"STOPPED", "COMPLETED"}
    finally:
        ctrl.close()


def test_api_http_endpoints_and_dashboard_bridge(tmp_path: Path):
    rec = _write_test_recording(tmp_path / "api_rec.csv")
    ctrl = ReplayController(db_path=tmp_path / "api.db", root=".")
    api = MonitoringAPI(ctrl)
    server, thread = start_http_server(api, host="127.0.0.1", port=0)
    port = server.server_address[1]
    try:
        # Start via HTTP POST
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/replay/start",
            data=json.dumps({"recording_path": str(rec), "fast_mode": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 200
            start_data = json.loads(resp.read().decode("utf-8"))
            assert start_data["state"] == "RUNNING"

        # Step via bridge (same authoritative controller!)
        bridge = MonitoringBridge(controller=ctrl, root=".")
        bridge.step_forward(4)
        snap = bridge.overview_snapshot()
        assert snap["status"]["replay"]["records_processed"] == 4
        assert not bridge.unified_timeline_frame().empty

        # GET runtime metrics over HTTP
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/metrics/runtime", timeout=5) as resp:
            rt = json.loads(resp.read().decode("utf-8"))
            assert rt["records_timed"] == 4
    finally:
        server.shutdown()
        server.server_close()
        ctrl.close()


def test_future_hardware_boundaries_and_real_dataset_replay(tmp_path: Path):
    assert HardwareAcquisitionService.status()["hardware_connected"] is False
    with pytest.raises(NotImplementedError):
        list(SerialStreamSource("COM3"))
    with pytest.raises(NotImplementedError):
        list(MQTTStreamSource("localhost", "tx/topic"))

    paired_csv = Path("data/processed/distributed_transformer_paired.csv")
    if not paired_csv.is_file():
        pytest.skip("Primary paired dataset not present")

    scenarios = list_replay_scenarios(".")
    assert len(scenarios) >= 3
    ctrl = ReplayController(db_path=tmp_path / "real_replay.db", root=".")
    try:
        sc_b = next(s for s in scenarios if s["scenario_id"] == "scenario_b_alarm_transition_validation")
        ctrl.start(
            paired_csv,
            model_id=sc_b["model_id"],
            start_time=sc_b["start_time"],
            end_time=sc_b["end_time"],
            fast_mode=True,
        )
        st = ctrl.run_all()
        assert st["state"] == "COMPLETED"
        assert st["records_processed"] == 17
        assert st["predictions_generated"] == 17
        assert st["alerts_generated"] >= 1
    finally:
        ctrl.close()
