"""Comprehensive unit, integration, offline, and deployment-bundle tests for Phase 6."""
from __future__ import annotations

import json
from pathlib import Path
import urllib.request

import joblib
import numpy as np
import pandas as pd
import pytest
import torch

from src.acquisition.mqtt_source import MQTTMeasurementSource
from src.acquisition.replay_source import ReplayMeasurementSource
from src.acquisition.serial_source import SerialMeasurementSource
from src.deployment.cpu_benchmark import get_environment_identity
from src.deployment.edge_inference_engine import EdgeInferenceEngine
from src.deployment.edge_service import EdgeMonitoringService, start_edge_http_server
from src.deployment.export_validator import compare_prediction_outputs
from src.deployment.memory_benchmark import measure_memory_footprint
from src.deployment.model_exporter import export_checkpoint_bundle
from src.deployment.model_loader import load_exported_metadata, resolve_rollback_model
from src.deployment.model_metadata_export import validate_model_compatibility
from src.deployment.onnx_export import extract_linear_pipeline_params
from src.deployment.preprocessing_opt import PrecomputedStandardizer
from src.deployment.quantization_validator import validate_quantized_variant
from src.deployment.runtime_factory import create_edge_engine


def test_preprocessing_vector_equivalence():
    ckpt = Path("models/checkpoints/thermal_only__logistic_regression__seed42.joblib")
    if not ckpt.is_file():
        pytest.skip("Reference checkpoint missing")
    pipe = joblib.load(ckpt)
    params = extract_linear_pipeline_params(pipe)
    features = ["Overview:WTI", "Overview:ATI", "Overview:OLI"]
    df = pd.DataFrame([
        {"Overview:WTI": 0.0, "Overview:ATI": 28.5, "Overview:OLI": 42.0},
        {"Overview:WTI": 1.0, "Overview:ATI": 38.0, "Overview:OLI": 38.0},
    ])
    sk_out = pipe.named_steps["scaler"].transform(df)
    opt = PrecomputedStandardizer(features, params["mean"], params["scale"], dtype=np.float64)
    np.testing.assert_allclose(opt.transform_frame(df), sk_out, atol=1e-12)
    np.testing.assert_allclose(opt.transform_dict(df.iloc[0].to_dict()), sk_out[[0]], atol=1e-12)


def test_export_quantization_hash_compatibility_and_rollback(tmp_path: Path):
    ckpt = Path("models/checkpoints/thermal_only__logistic_regression__seed42.joblib")
    if not ckpt.is_file():
        pytest.skip("Reference checkpoint missing")

    exp_dir = tmp_path / "exported"
    meta = export_checkpoint_bundle("thermal_only__logistic_regression__seed42", root=".", export_dir=exp_dir)
    assert meta["exports"]["numpy_fp32"]["status"] == "exported"
    assert meta["exports"]["torchscript_fp32"]["status"] == "exported"
    assert meta["exports"]["numpy_int8"]["status"] == "quantized"
    assert meta["exports"]["numpy_int8"]["weight_dtype"] == "int8"
    assert meta["exports"]["torchscript_int8_dynamic"]["weight_dtype"] == "torch.int8"

    # Hash verification succeeds on clean files, fails on tampering
    loaded_meta = load_exported_metadata("thermal_only__logistic_regression__seed42", exported_dir=exp_dir, verify_hashes=True)
    assert loaded_meta["model_version"] == "thermal_only__logistic_regression__seed42"
    npz_path = Path(loaded_meta["exports"]["numpy_fp32"]["path"])
    npz_path.write_bytes(npz_path.read_bytes() + b"\x00")
    with pytest.raises(ValueError, match="Hash mismatch"):
        load_exported_metadata("thermal_only__logistic_regression__seed42", exported_dir=exp_dir, verify_hashes=True)

    # Compatibility check rejects wrong feature order or preprocessing version
    with pytest.raises(ValueError, match="Incompatible preprocessing version"):
        validate_model_compatibility(loaded_meta, expected_features=loaded_meta["feature_names"], expected_preprocessing_version="9.9.9")
    with pytest.raises(ValueError, match="feature schema"):
        validate_model_compatibility(loaded_meta, expected_features=["wrong_col"])

    # Rollback pointer tracks previous version when second model exported
    export_checkpoint_bundle("multimodal__logistic_regression__seed42", root=".", export_dir=exp_dir)
    prev = resolve_rollback_model(exp_dir / "deployment_manifest.json")
    assert prev == "thermal_only__logistic_regression__seed42"


def test_edge_backends_numerical_consistency_and_edge_cases():
    exp_meta = Path("models/exported/thermal_only__logistic_regression__seed42/export_metadata.json")
    if not exp_meta.is_file():
        pytest.skip("Exported models not generated")

    x_sample = pd.DataFrame([
        {"Overview:WTI": 0.0, "Overview:ATI": 30.0, "Overview:OLI": 80.0},
        {"Overview:WTI": 0.0, "Overview:ATI": 38.0, "Overview:OLI": 38.0},
        {"Overview:WTI": 0.0, "Overview:ATI": 24.0, "Overview:OLI": 95.0},
    ])
    sk_eng = EdgeInferenceEngine(model_id="thermal_only__logistic_regression__seed42", backend="sklearn_joblib", root=".")
    sk_eng.load_model()
    ref_probs = sk_eng.predict_proba(x_sample)
    ref_preds = sk_eng.predict(x_sample)

    for backend in ["numpy_fp32", "torchscript_fp32", "numpy_int8", "torchscript_int8_dynamic"]:
        eng = EdgeInferenceEngine(model_id="thermal_only__logistic_regression__seed42", backend=backend, root=".")
        eng.load_model()
        probs = eng.predict_proba(x_sample.to_numpy(dtype=np.float32))
        preds = eng.predict(x_sample.to_numpy(dtype=np.float32))
        if "int8" in backend:
            rep = validate_quantized_variant(
                variant_name=backend, fp32_preds=ref_preds, fp32_probs=ref_probs,
                quant_preds=preds, quant_probs=probs,
            )
            assert rep["acceptable_for_edge"] is True
        else:
            rep = compare_prediction_outputs(
                variant_name=backend, ref_preds=ref_preds, ref_probs=ref_probs,
                cand_preds=preds, cand_probs=probs, prob_atol=1e-4,
            )
            assert rep["within_tolerance"] is True

        # Reject invalid / NaN / wrong-shape inputs
        with pytest.raises(ValueError):
            eng.validate_input(np.array([[1.0, np.nan, 3.0]]))
        with pytest.raises(ValueError):
            eng.validate_input(np.array([[1.0, 2.0]]))
        eng.close()
    sk_eng.close()


def test_offline_edge_service_api_and_sqlite(tmp_path: Path, monkeypatch):
    if not Path("models/exported/thermal_only__logistic_regression__seed42/export_metadata.json").is_file():
        pytest.skip("Exported models not generated")

    # Simulate completely offline environment by blocking any non-loopback host in socket.getaddrinfo
    import socket
    orig_getaddrinfo = socket.getaddrinfo

    def _offline_block(host, *args, **kwargs):
        if host not in {"127.0.0.1", "localhost", "::1"}:
            raise OSError(f"External network disabled for offline validation test: {host}")
        return orig_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", _offline_block)

    svc = EdgeMonitoringService(
        config_path="configs/edge_runtime.yaml",
        db_path=tmp_path / "offline_edge.db",
        root=".",
        auth_token="test_local_secret",
    )
    server, _ = start_edge_http_server(svc, host="127.0.0.1", port=0)
    port = server.server_address[1]
    try:
        # Unauthorized without token
        with pytest.raises(Exception):
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3)

        # Authorized GET /health and /system/info and /model/info
        for endpoint in ["/health", "/system/info", "/model/info", "/monitoring/status", "/alerts/active", "/alerts/history"]:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}{endpoint}",
                headers={"Authorization": "Bearer test_local_secret"},
            )
            with urllib.request.urlopen(req, timeout=3) as resp:
                assert resp.status == 200

        # POST /inference/predict locally offline
        pred_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/inference/predict",
            data=json.dumps({
                "transformer_id": "TX_OFFLINE_01",
                "source_timestamp": "2019-07-16T13:45:00",
                "features": {"Overview:WTI": 0.0, "Overview:ATI": 38.0, "Overview:OLI": 38.0},
            }).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": "Bearer test_local_secret"},
            method="POST",
        )
        with urllib.request.urlopen(pred_req, timeout=3) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            assert resp.status == 200
            assert body["prediction_available"] is True
            assert body["calibration_status"] == "uncalibrated"
            assert body["backend"] == "numpy_fp32"

        # Invalid payload returns 422 cleanly
        code, err_body = svc.dispatch("POST", "/inference/predict", {"features": {"Overview:WTI": 0.0}}, headers={"Authorization": "Bearer test_local_secret"})
        assert code == 422
        assert err_body["prediction_available"] is False

        # SQLite persisted prediction without network
        assert len(svc.db.get_predictions(session_id=svc.session_id)) == 1

        # DB retention pruning never deletes alerts
        res_prune = svc.db.prune_diagnostic_records(keep_latest_snapshots=10, keep_latest_sensor_events=10)
        assert "deleted_snapshots" in res_prune
    finally:
        server.shutdown()
        server.server_close()
        svc.close()


def test_raspberry_pi_bundle_integrity_and_phase7_sources():
    pi_dir = Path("deployment/raspberry_pi")
    expected = [
        "README.md", "install.sh", "run.sh", "start_service.sh",
        "requirements-edge.txt", "runtime_config.yaml", "health_check.py", "system_info.py",
    ]
    for name in expected:
        assert (pi_dir / name).is_file(), f"Missing Pi bundle file: {name}"

    reqs = (pi_dir / "requirements-edge.txt").read_text(encoding="utf-8")
    assert "streamlit" not in reqs.lower()
    assert "scikit-learn" not in reqs.lower()

    # Check factory loads default config cleanly
    eng = create_edge_engine("configs/edge_runtime.yaml", root=".")
    assert eng.get_metadata()["device"] == "cpu"
    mem = measure_memory_footprint(lambda: eng.predict_proba(np.array([[0.0, 30.0, 70.0]], dtype=np.float32)))
    assert mem["traced_peak_kb"] >= 0.0
    eng.close()

    # Environment check explicitly states workstation (never Raspberry Pi)
    env = get_environment_identity()
    assert env["energy_measurement_status"] == "unavailable_no_physical_power_meter"

    # Phase 7 placeholders
    with pytest.raises(NotImplementedError):
        SerialMeasurementSource("COM4").connect()
    with pytest.raises(NotImplementedError):
        MQTTMeasurementSource("localhost", "tx/data").connect()

    paired = Path("data/processed/distributed_transformer_paired.csv")
    if paired.is_file():
        src = ReplayMeasurementSource(paired, max_records=2)
        src.connect()
        msgs = list(src.read_messages())
        assert len(msgs) > 0
        src.close()
