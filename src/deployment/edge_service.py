"""Standalone offline edge inference & alert service (independent of Streamlit UI)."""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from typing import Any
from urllib.parse import urlparse
import uuid

import numpy as np

from src.deployment.cpu_benchmark import get_environment_identity
from src.deployment.runtime_factory import create_edge_engine, load_edge_config
from src.monitoring.alarm_manager import AlarmManager
from src.monitoring.database import MonitoringDatabase
from src.runtime.inference_engine import (
    InferenceResult,
    STATUS_HIGH_UNCERTAINTY,
    STATUS_INCOMPLETE_INPUT,
    STATUS_OUT_OF_DISTRIBUTION,
    STATUS_PREDICTION_AVAILABLE,
)
from src.runtime.performance_monitor import _process_rss_mb
from src.runtime.prediction_manager import ManagedPrediction
from src.runtime.temporal_smoother import TemporalPredictionSmoother
from src.uncertainty.entropy import predictive_entropy


class EdgeMonitoringService:
    """Loads one edge model once, evaluates requests locally offline, and persists alerts/predictions."""

    def __init__(
        self,
        *,
        config_path: str | Path = "configs/edge_runtime.yaml",
        backend_override: str | None = None,
        db_path: str | Path | None = None,
        root: str | Path = ".",
        auth_token: str | None = None,
    ) -> None:
        self.root = Path(root)
        self.cfg = load_edge_config(self.root / config_path)
        self.engine = create_edge_engine(config_path, backend_override=backend_override, root=self.root)
        self.meta = self.engine.get_metadata()
        self.smoother = TemporalPredictionSmoother(method="consecutive_abnormal", persistence_count=2)
        self.alarm_manager = AlarmManager(self.root / "configs" / "alarm_rules.yaml")
        resolved_db = db_path or (self.root / self.cfg.get("database", {}).get("path", "data/monitoring.db"))
        self.db = MonitoringDatabase(resolved_db)
        self.session_id = f"edge_{uuid.uuid4().hex[:12]}"
        self.auth_token = auth_token
        self._lock = threading.RLock()
        self.latencies_ms: list[float] = []
        self.total_requests = 0
        self.total_errors = 0

        self.db.create_session(
            session_id=self.session_id,
            recording_id="edge_service_stream",
            dataset_version="local_edge_runtime",
            model_version=self.meta["model_version"],
            start_time=datetime.now(timezone.utc).isoformat(),
            playback_speed=1.0,
            session_status="RUNNING",
        )

    def predict_record(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Validate input, run CPU edge inference, evaluate reliability & alerts, persist locally."""
        with self._lock:
            self.total_requests += 1
            features = payload.get("features")
            if not isinstance(features, dict):
                self.total_errors += 1
                return 400, {"error": "Request must contain a 'features' dictionary"}
            src_ts = str(payload.get("source_timestamp", datetime.now(timezone.utc).isoformat()))
            transformer_id = str(payload.get("transformer_id", "TX_EDGE_01"))

            t0 = time.perf_counter_ns()
            try:
                x = self.engine.validate_input(features)
            except ValueError as exc:
                self.total_errors += 1
                return 422, {
                    "prediction_available": False,
                    "reliability_status": STATUS_INCOMPLETE_INPUT,
                    "error": str(exc),
                    "model_version": self.meta["model_version"],
                }

            probs = self.engine.predict_proba(x)
            pred_cls = int(np.argmax(probs[0]))
            p_dict = {"0": float(probs[0, 0]), "1": float(probs[0, 1])}
            ent = float(predictive_entropy(probs)[0])
            ood_res = self.engine.compute_ood_mahalanobis(x)
            ood_status = (
                "out_of_distribution" if (ood_res is not None and bool(ood_res["is_unfamiliar"][0])) else "in_distribution"
            )
            rel_status = (
                STATUS_OUT_OF_DISTRIBUTION
                if ood_status == "out_of_distribution"
                else (STATUS_HIGH_UNCERTAINTY if ent > 0.55 else STATUS_PREDICTION_AVAILABLE)
            )
            inf_ms = (time.perf_counter_ns() - t0) / 1e6
            self.latencies_ms.append(inf_ms)

            smooth = self.smoother.update(pred_cls, prob_positive=p_dict["1"])
            inf_obj = InferenceResult(
                window_id=f"ewin_{uuid.uuid4().hex[:10]}",
                source_timestamp=src_ts,  # type: ignore
                model_version=self.meta["model_version"],
                raw_prediction=pred_cls,
                predicted_condition="recorded OTI alarm or trip" if pred_cls == 1 else "no recorded OTI alarm or trip",
                class_probabilities=p_dict,
                decision_score=None,
                predictive_entropy=ent,
                ensemble_disagreement=None,
                ood_status=ood_status,
                ood_anomaly_score=float(ood_res["mahalanobis_distance"][0]) if ood_res else None,
                data_quality_status="complete",
                missing_channels=[],
                calibration_status="uncalibrated",
                reliability_status=rel_status,
                prediction_available=True,
                preprocessing_latency_ms=0.0,
                inference_latency_ms=inf_ms,
                postprocessing_latency_ms=0.0,
            )
            managed = ManagedPrediction(
                prediction_id=f"epred_{uuid.uuid4().hex[:12]}",
                session_id=self.session_id,
                source_timestamp=src_ts,
                processing_timestamp=datetime.now(timezone.utc).isoformat(),
                inference=inf_obj,
                smoothing=smooth,
                top_feature_attributions=[],
            )
            self.db.insert_prediction(managed)
            return 200, {
                "prediction_id": managed.prediction_id,
                "transformer_id": transformer_id,
                "source_timestamp": src_ts,
                "model_version": self.meta["model_version"],
                "backend": self.meta["backend"],
                "predicted_class": pred_cls,
                "smoothed_prediction": smooth.smoothed_prediction,
                "class_probabilities_uncalibrated": p_dict,
                "calibration_status": "uncalibrated",
                "predictive_entropy_nats": ent,
                "ood_status": ood_status,
                "reliability_status": rel_status,
                "prediction_available": True,
                "inference_latency_ms": inf_ms,
            }

    def dispatch(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        if self.auth_token:
            auth = (headers or {}).get("Authorization", "")
            if auth != f"Bearer {self.auth_token}":
                return 401, {"error": "Unauthorized"}

        clean = urlparse(path).path.rstrip("/") or "/"
        m = method.upper()

        if m == "GET" and clean == "/health":
            return 200, {
                "status": "healthy",
                "offline_only": True,
                "model_loaded": True,
                "model_version": self.meta["model_version"],
                "backend": self.meta["backend"],
                "rss_memory_mb": _process_rss_mb(),
            }
        if m == "GET" and clean == "/system/info":
            return 200, get_environment_identity()
        if m == "GET" and clean == "/model/info":
            return 200, self.meta
        if m == "POST" and clean == "/inference/predict":
            return self.predict_record(body or {})
        if m == "GET" and clean == "/inference/metrics":
            med = float(np.median(self.latencies_ms)) if self.latencies_ms else 0.0
            p95 = float(np.percentile(self.latencies_ms, 95)) if self.latencies_ms else 0.0
            return 200, {
                "total_requests": self.total_requests,
                "total_errors": self.total_errors,
                "median_inference_ms": med,
                "p95_inference_ms": p95,
                "rss_memory_mb": _process_rss_mb(),
            }
        if m == "GET" and clean == "/monitoring/status":
            return 200, {
                "session_id": self.session_id,
                "operational_state": self.alarm_manager.current_state,
                "active_alerts": len(self.db.get_alerts(active_only=True)),
            }
        if m == "GET" and clean == "/alerts/active":
            return 200, {"items": self.db.get_alerts(active_only=True, limit=200)}
        if m == "GET" and clean == "/alerts/history":
            return 200, {"items": self.db.get_alerts(active_only=False, limit=500)}
        if m == "POST" and clean.startswith("/alerts/") and clean.endswith("/acknowledge"):
            aid = clean.split("/")[2]
            al = self.alarm_manager.acknowledge_alert(aid)
            if al is None:
                return 404, {"error": f"Alert '{aid}' not found"}
            self.db.upsert_alert(al)
            return 200, {"alert": asdict(al)}
        return 404, {"error": f"Route not found: {m} {clean}"}

    def close(self) -> None:
        self.engine.close()
        self.db.close()


def start_edge_http_server(
    service: EdgeMonitoringService,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
) -> tuple[ThreadingHTTPServer, threading.Thread]:
    """Start standalone local HTTP server independent of Streamlit."""

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, default=str).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            code, data = service.dispatch("GET", self.path, headers=dict(self.headers))
            self._send(code, data)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8")) if raw else {}
            except json.JSONDecodeError:
                self._send(400, {"error": "Invalid JSON"})
                return
            code, data = service.dispatch("POST", self.path, body, headers=dict(self.headers))
            self._send(code, data)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer((host, port), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def build_edge_fastapi_app(service: EdgeMonitoringService):
    """Optional FastAPI app factory when `fastapi` is installed on target device."""
    from fastapi import FastAPI, HTTPException, Request  # type: ignore

    app = FastAPI(title="IRON Edge Transformer Monitoring Service")

    @app.api_route("/{full_path:path}", methods=["GET", "POST"])
    async def route(request: Request, full_path: str):
        body = await request.json() if request.method == "POST" and await request.body() else {}
        code, data = service.dispatch(request.method, f"/{full_path}", body, headers=dict(request.headers))
        if code >= 400:
            raise HTTPException(status_code=code, detail=data.get("error", "Error"))
        return data

    return app
