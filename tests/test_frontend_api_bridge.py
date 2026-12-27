"""Integration test for extended Python MonitoringAPI endpoints consumed by React UI."""
from __future__ import annotations

import json
from pathlib import Path
import urllib.request

from src.api.monitoring_api import MonitoringAPI, start_http_server
from src.runtime.replay_controller import ReplayController


def test_extended_monitoring_api_serves_strict_json_with_cors(tmp_path: Path):
    ctrl = ReplayController(db_path=tmp_path / "ui_api.db", root=".")
    api = MonitoringAPI(ctrl)
    server, _ = start_http_server(api, host="127.0.0.1", port=0)
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"
    try:
        # CORS preflight
        opt = urllib.request.Request(f"{base}/api/overview", method="OPTIONS")
        with urllib.request.urlopen(opt, timeout=5) as resp:
            assert resp.status == 204
            assert resp.headers.get("Access-Control-Allow-Origin") == "*"

        endpoints = [
            "/api/overview",
            "/api/measurements/series?split=validation&limit=30",
            "/api/datasets",
            "/api/signal-processing",
            "/api/models",
            "/api/fusion",
            "/api/explainability",
            "/api/reliability",
            "/api/replay/scenarios",
            "/api/edge",
            "/api/hardware",
            "/api/experiments",
        ]
        for ep in endpoints:
            with urllib.request.urlopen(f"{base}{ep}", timeout=10) as resp:
                assert resp.status == 200
                raw = resp.read().decode("utf-8")
                parsed = json.loads(raw)
                assert isinstance(parsed, dict)
                # Ensure no non-finite float NaN/Infinity values (valid strings like "NaN" are allowed)
                json.dumps(parsed, allow_nan=False)

        # Test read-only CSV upload inspector endpoint
        csv_req = urllib.request.Request(
            f"{base}/api/datasets/inspect",
            data=json.dumps({"filename": "sample.csv", "csv_text": "timestamp,VL1,ATI\n2026-01-01,230.0,30.0\n"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(csv_req, timeout=5) as resp:
            inspected = json.loads(resp.read().decode("utf-8"))
            assert inspected["rows"] == 1
            assert inspected["read_only_inspection"] is True
    finally:
        server.shutdown()
        server.server_close()
        ctrl.close()
