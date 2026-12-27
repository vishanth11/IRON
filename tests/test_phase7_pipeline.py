"""Software and simulated-packet tests for Phase 7 ESP32 acquisition, calibration, health, and alerts.

Note: These tests verify software decoders, receivers, guards, and SQLite persistence using
explicitly labeled `synthetic_test` frames. Physical ESP32/sensor hardware tests remain pending.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from deployment.raspberry_pi.diagnostics.check_hardware import run_diagnostics
from src.acquisition.calibration import CalibrationValidator, evaluate_reference_comparison
from src.acquisition.esp32_client import ESP32HardwareSource, SimulatedHardwareTestSource
from src.acquisition.message_decoder import (
    PacketDecodeError,
    PacketSequenceTracker,
    compute_crc16_ccitt,
    decode_esp32_frame,
)
from src.acquisition.model_compatibility import check_model_input_compatibility
from src.acquisition.mqtt_receiver import MQTTPacketReceiver
from src.acquisition.serial_receiver import SerialPacketReceiver
from src.acquisition.stream_interface import MeasurementEvent, PairedRecordingStreamSource
from src.dashboard.hardware_bridge import HardwareDashboardBridge
from src.monitoring.alarm_manager import AlarmManager
from src.runtime.hardware_pipeline import HardwareAcquisitionPipeline


def test_crc16_packet_decoding_and_rejection():
    sim = SimulatedHardwareTestSource()
    frame = sim.generate_test_frame(sequence_number=1, voltage_v=12.4, current_a=0.8)
    pkt = decode_esp32_frame(frame, require_crc=True)
    assert pkt.crc_verified is True
    assert pkt.sequence_number == 1
    assert pkt.data_source == "synthetic_test"
    assert pkt.measurements["voltage_v"]["value"] == pytest.approx(12.4)

    # Tampered CRC rejected
    tampered = frame[:-4] + "0000"
    with pytest.raises(PacketDecodeError, match="CRC mismatch"):
        decode_esp32_frame(tampered, require_crc=True)

    # Missing CRC rejected when required
    with pytest.raises(PacketDecodeError, match="CRC"):
        decode_esp32_frame('{"device_id":"d1","sequence_number":1,"source_timestamp":"t","measurements":{"v":{"value":1}}}', require_crc=True)

    # Malformed JSON rejected
    with pytest.raises(PacketDecodeError):
        decode_esp32_frame("{bad_json|CRC:FFFF", require_crc=False)


def test_serial_and_mqtt_receivers_sequence_tracking():
    sim = SimulatedHardwareTestSource()
    ser = SerialPacketReceiver("COM99", require_crc=True)
    assert ser.ingest_raw_line("corrupt_line") is None
    assert ser.decode_errors == 1

    f1 = sim.generate_test_frame(sequence_number=1)
    f3 = sim.generate_test_frame(sequence_number=3)  # gap of 1 (seq 2 missing)
    assert ser.ingest_raw_line(f1) is not None
    assert ser.ingest_raw_line(f3) is not None
    p1 = ser.get_packet()
    p3 = ser.get_packet()
    assert p1 is not None and p3 is not None

    tracker = PacketSequenceTracker()
    s1 = tracker.check(p1.sequence_number)
    s3 = tracker.check(p3.sequence_number)
    s_dup = tracker.check(3)
    s_ooo = tracker.check(2)
    assert s1["packet_gap"] == 0
    assert s3["packet_gap"] == 1
    assert s_dup["is_duplicate"] is True
    assert s_ooo["is_out_of_order"] is True

    # MQTT receiver ingest
    mqtt_rx = MQTTPacketReceiver("127.0.0.1", "iron/test", require_crc=True)
    assert mqtt_rx.ingest_payload(f1) is not None
    assert mqtt_rx.get_packet() is not None


def test_calibration_range_validation_and_reference_metrics():
    val = CalibrationValidator("configs/hardware_sensors.yaml")
    ok = val.apply_and_validate("voltage_v", 12.0)
    assert ok["quality"] == "valid"
    assert ok["calibration_status"] == "uncalibrated"

    oor = val.apply_and_validate("voltage_v", 45.0)
    assert oor["quality"] == "out_of_range"

    disc = val.apply_and_validate("surface_temp_c", None, reported_quality="disconnected")
    assert disc["quality"] == "disconnected"

    comp = evaluate_reference_comparison(np.array([12.1, 11.9]), np.array([12.0, 12.0]))
    assert comp["mae"] == pytest.approx(0.1)


def test_unified_measurement_event_and_model_compatibility_guard():
    sim = SimulatedHardwareTestSource()
    ev_hw = sim.decode_and_convert(sim.generate_test_frame(sequence_number=1))
    assert isinstance(ev_hw, MeasurementEvent)
    assert ev_hw.metadata["acquisition_mode"] == "synthetic_test"

    paired = Path("data/processed/distributed_transformer_paired.csv")
    if paired.is_file():
        src_replay = PairedRecordingStreamSource(paired, max_records=1)
        ev_rep = next(iter(src_replay))
        assert isinstance(ev_rep, MeasurementEvent)

    # Guard MUST block feeding bench sensors into Kaggle OTI model
    comp_bad = check_model_input_compatibility(
        model_version="thermal_only__logistic_regression__seed42",
        required_features=["Overview:WTI", "Overview:ATI", "Overview:OLI"],
        available_channels=list(ev_hw.measurements.keys()),
        data_source="synthetic_test",
    )
    assert comp_bad.compatible is False
    assert comp_bad.status == "INCOMPATIBLE_INPUT_DOMAIN"

    comp_ok = check_model_input_compatibility(
        model_version="thermal_only__logistic_regression__seed42",
        required_features=["Overview:WTI", "Overview:ATI", "Overview:OLI"],
        available_channels=["Overview:WTI", "Overview:ATI", "Overview:OLI"],
        data_source="replay",
    )
    assert comp_ok.compatible is True


def test_hardware_pipeline_alerts_recovery_and_sqlite_persistence(tmp_path: Path):
    if not Path("models/exported/thermal_only__logistic_regression__seed42/export_metadata.json").is_file():
        pytest.skip("Exported edge model not present")

    db_file = tmp_path / "hw_test.db"
    pipe = HardwareAcquisitionPipeline(db_path=db_file, root=".", operating_mode="synthetic_test")
    sim = SimulatedHardwareTestSource()
    try:
        # 1. Disconnected sensor triggers SENSOR_DISCONNECTED + SENSOR_UNCALIBRATED
        f_disc = sim.generate_test_frame(sequence_number=1, disconnected_channel="surface_temp_c")
        res1 = pipe.ingest_esp32_frame(f_disc, sim)
        assert res1["ai_result"]["reliability_status"] == "INCOMPATIBLE_INPUT_DOMAIN"
        assert res1["ai_result"]["prediction_available"] is False
        active = pipe.db.get_alerts(session_id=pipe.session_id, active_only=True)
        cats = {a["alert_category"] for a in active}
        assert "SENSOR_DISCONNECTED" in cats
        assert "SENSOR_UNCALIBRATED" in cats

        # 2. Two consecutive valid packets recover SENSOR_DISCONNECTED (recovery_windows=2)
        for seq in (2, 3):
            pipe.ingest_esp32_frame(sim.generate_test_frame(sequence_number=seq), sim)
        active_after = pipe.db.get_alerts(session_id=pipe.session_id, active_only=True)
        assert "SENSOR_DISCONNECTED" not in {a["alert_category"] for a in active_after}

        # 3. Verify SQLite persistence of hardware_measurements
        rows = pipe.db.get_hardware_measurements(session_id=pipe.session_id)
        assert len(rows) == 12  # 3 packets * 4 channels
        assert all(r["acquisition_source"] == "synthetic_test" for r in rows)

        # 4. Communication lost & service failure alerts
        created_lost, _ = pipe.alarm_manager.evaluate_hardware_event(
            session_id=pipe.session_id,
            device_id="esp32_sim_01",
            source_timestamp="2026-12-27T00:00:00Z",
            channel_qualities={"voltage_v": "valid"},
            calibration_statuses={"voltage_v": "calibrated"},
            sequence_status={"packet_gap": 0, "packet_loss_rate": 0.0},
            communication_connected=False,
            service_error="disk_full",
        )
        lost_cats = {a.alert_category for a in created_lost}
        assert {"COMMUNICATION_LOST", "HARDWARE_SERVICE_FAILURE"}.issubset(lost_cats)
    finally:
        pipe.close()


def test_hardware_dashboard_bridge_and_pi_diagnostics(tmp_path: Path):
    if not Path("models/exported/thermal_only__logistic_regression__seed42/export_metadata.json").is_file():
        pytest.skip("Exported edge model not present")
    diag = run_diagnostics(".")
    assert diag["allow_physical_acquisition"] is False
    assert "voltage_v" in diag["sensors_configured"]

    bridge = HardwareDashboardBridge(root=".")
    bridge.pipeline.close()
    bridge.pipeline = HardwareAcquisitionPipeline(db_path=tmp_path / "hw_dash.db", root=".", operating_mode="synthetic_test")
    try:
        out = bridge.step_simulated_bench_packet(voltage_v=12.5, current_a=0.6)
        assert out["acquisition_source"] == "synthetic_test"
        snap = bridge.status_snapshot()
        assert snap["health"]["esp32"]["connected"] is True
        assert not bridge.recent_measurements_frame().empty
    finally:
        bridge.pipeline.close()
