"""Monitoring API backed by the single authoritative ReplayController & verified artifacts.

Supports in-process dispatch, built-in stdlib HTTP serving with CORS, and an optional
FastAPI app when `fastapi` is installed—never mutating model checkpoints or training data.
"""
from __future__ import annotations

from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
from pathlib import Path
import threading
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
import yaml

from src.acquisition.stream_interface import HardwareAcquisitionService
from src.dashboard.data_access import (
    explain_validation_sample,
    get_dataset_overview,
    get_phase3_artifacts,
    get_phase4_artifacts,
    get_phase6_artifacts,
    run_interactive_perturbation,
)
from src.dashboard.hardware_bridge import get_shared_hardware_bridge
from src.deployment.cpu_benchmark import get_environment_identity
from src.runtime.replay_controller import ReplayController


def _json_safe(obj: Any) -> Any:
    """Recursively convert NaN/Inf/NumPy/Pandas objects into strict RFC-8259 JSON values."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj).replace("\\", "/")
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [_json_safe(v) for v in obj.tolist()]
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if isinstance(obj, pd.DataFrame):
        return [_json_safe(row) for row in obj.to_dict(orient="records")]
    if isinstance(obj, pd.Series):
        return {str(k): _json_safe(v) for k, v in obj.to_dict().items()}
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return str(obj)


class MonitoringAPI:
    """Framework-agnostic router exposing all monitoring, research, edge, and hardware endpoints."""

    def __init__(self, controller: ReplayController) -> None:
        self.controller = controller
        self._paired_cache: pd.DataFrame | None = None

    @property
    def _root(self) -> Path:
        return Path(self.controller.root)

    def _load_paired_df(self) -> pd.DataFrame | None:
        if self._paired_cache is not None:
            return self._paired_cache
        paired = self._root / "data" / "processed" / "distributed_transformer_paired.csv"
        if not paired.is_file():
            return None
        df = pd.read_csv(paired)
        self._paired_cache = df
        return df

    def _list_scenarios(self) -> list[dict[str, Any]]:
        scenario_dir = self._root / "configs" / "replay_scenarios"
        if not scenario_dir.is_dir():
            return []
        items = []
        for path in sorted(scenario_dir.glob("*.yaml")):
            cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            cfg["_path"] = str(path.relative_to(self._root)).replace("\\", "/")
            items.append(cfg)
        return items

    def dispatch(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        parsed_url = urlparse(path)
        clean_path = parsed_url.path.rstrip("/") or "/"
        qs = parse_qs(parsed_url.query)
        m = method.upper()
        payload = body or {}

        if m == "GET" and clean_path == "/api/status":
            st = self.controller.status()
            return 200, _json_safe({
                "service": "IRON Transformer Edge AI Backend API",
                "hardware": HardwareAcquisitionService.status(),
                "replay": st,
            })

        if m == "GET" and clean_path == "/api/overview":
            st = self.controller.status()
            evt = self.controller.latest_event
            pred = self.controller.latest_prediction
            p3 = get_phase3_artifacts(self._root)
            ds = get_dataset_overview(self._root)
            alerts = self.controller.db.get_alerts(active_only=True, limit=200)
            hist_alerts = self.controller.db.get_alerts(active_only=False, limit=50)
            sessions = self.controller.db.get_sessions(limit=15)
            recent = self.controller.recent_events[-100:]
            if not recent:
                # Provide most recent persisted prediction history + validation tail if replay idle
                db_preds = self.controller.db.get_predictions(limit=50)
            else:
                db_preds = self.controller.db.get_predictions(session_id=self.controller.session_id, limit=50)
            return 200, _json_safe({
                "service": "IRON Transformer Edge AI Backend API",
                "operating_mode": st["mode"],
                "hardware": HardwareAcquisitionService.status(),
                "replay": st,
                "transformer": {
                    "transformer_id": evt.transformer_id if evt else "TX_PRIMARY_01",
                    "operational_state": st["operational_state"],
                    "source_timestamp": st["source_timestamp"],
                    "processing_timestamp": st["processing_timestamp"],
                    "measurements": evt.measurements if evt else {},
                    "model_version": st["model_version"] or "thermal_only__logistic_regression__seed42 (reference)",
                },
                "latest_prediction": None if pred is None else {
                    "prediction_id": pred.prediction_id,
                    "session_id": pred.session_id,
                    "source_timestamp": pred.source_timestamp,
                    "processing_timestamp": pred.processing_timestamp,
                    "raw_prediction": pred.smoothing.raw_prediction,
                    "smoothed_prediction": pred.smoothing.smoothed_prediction,
                    "class_probabilities": pred.inference.class_probabilities,
                    "predictive_entropy": pred.inference.predictive_entropy,
                    "ood_status": pred.inference.ood_status,
                    "reliability_status": pred.inference.reliability_status,
                    "calibration_status": pred.inference.calibration_status,
                    "model_version": pred.inference.model_version,
                    "top_feature_attributions": pred.top_feature_attributions,
                },
                "runtime_metrics": self.controller.perf.summary(
                    windows_generated=st["windows_generated"],
                    predictions_generated=st["predictions_generated"],
                    active_alerts=st["active_alerts"],
                ),
                "active_alerts": alerts,
                "recent_alerts": hist_alerts[:20],
                "recent_events": recent,
                "recent_predictions": db_preds,
                "sessions": sessions,
                "dataset_summary": {
                    "paired_multimodal_records": ds["paired_multimodal_records"],
                    "electrical_status": ds["electrical_status"],
                    "thermal_status": ds["thermal_status"],
                    "split_summary": (p3.get("metadata") or {}).get("split_summary"),
                },
                "selected_models": p3["selected_models"],
            })

        if m == "GET" and clean_path == "/api/transformer/current":
            st = self.controller.status()
            evt = self.controller.latest_event
            return 200, _json_safe({
                "transformer_id": evt.transformer_id if evt else "TX_PRIMARY_01",
                "operational_state": st["operational_state"],
                "source_timestamp": st["source_timestamp"],
                "processing_timestamp": st["processing_timestamp"],
                "measurements": evt.measurements if evt else {},
                "model_version": st["model_version"],
            })

        if m == "GET" and clean_path == "/api/measurements/recent":
            return 200, _json_safe({"items": self.controller.recent_events[-100:]})

        if m == "GET" and clean_path == "/api/measurements/series":
            df = self._load_paired_df()
            if df is None:
                return 200, {"available": False, "items": [], "splits": {}}
            split = (qs.get("split", ["validation"])[0] or "validation").lower()
            limit = min(max(int(qs.get("limit", ["240"])[0]), 20), 1000)
            sub = df if split == "all" else df[df["split"].astype(str).str.lower() == split]
            if sub.empty:
                sub = df
            if len(sub) > limit:
                idx = np.linspace(0, len(sub) - 1, limit, dtype=int)
                sub = sub.iloc[idx]
            cols = [
                "DeviceTimeStamp", "sample_id", "split", "quality_eligible",
                "missing_source_flag", "conflicting_duplicate_timestamp_flag",
                "recorded_oti_alarm_or_trip",
                "CurrentVoltage:VL1", "CurrentVoltage:VL2", "CurrentVoltage:VL3",
                "CurrentVoltage:IL1", "CurrentVoltage:IL2", "CurrentVoltage:IL3", "CurrentVoltage:INUT",
                "Power:WL1", "Power:WL2", "Power:WL3",
                "PowerFactor:PFL1", "PowerFactor:PFL2", "PowerFactor:PFL3",
                "PowerFactor:Avg_PF", "PowerFactor:FRQ",
                "PowerFactor:THDVL1", "PowerFactor:THDVL2", "PowerFactor:THDVL3",
                "PowerFactor:THDIL1", "PowerFactor:THDIL2", "PowerFactor:THDIL3",
                "TotalPower:KW", "TotalPower:KVA", "TotalPower:KVAR", "TotalPower:KWH",
                "Overview:OTI", "Overview:WTI", "Overview:ATI", "Overview:OLI",
                "Overview:OTI_A", "Overview:OTI_T", "Overview:MOG_A",
            ]
            keep = [c for c in cols if c in sub.columns]
            split_counts = df["split"].value_counts().to_dict() if "split" in df.columns else {}
            return 200, _json_safe({
                "available": True,
                "source_type": "RECORDED_DATASET",
                "split": split,
                "total_rows": len(df),
                "returned_rows": len(sub),
                "splits": split_counts,
                "unit_notes": {
                    "CurrentVoltage": "Reported V/A in Kaggle telemetry (formal calibration certificate not supplied)",
                    "Overview:WTI": "Strictly binary indicator {0.0, 1.0} — NOT continuous temperature in degC",
                    "Overview:ATI_OLI": "Numeric sensor indicators; exact physical units undocumented in source card",
                    "Overview:OTI_OTI_A_OTI_T_MOG_A": "Alarm/trip status indicators excluded as ML features (target leakage guard)",
                },
                "items": sub[keep],
            })

        if m == "GET" and clean_path == "/api/datasets":
            ds = get_dataset_overview(self._root)
            manifest = ds.get("manifest") or {}
            return 200, _json_safe({
                "source_type": "ACTUAL_DATASET_AUDIT",
                "file_status": ds["file_status"],
                "file_sizes_bytes": ds["file_sizes_bytes"],
                "electrical_status": ds["electrical_status"],
                "thermal_status": ds["thermal_status"],
                "paired_multimodal_records": ds["paired_multimodal_records"],
                "manifest": manifest,
                "quality": ds.get("quality"),
                "schema": ds.get("schema"),
            })

        if m == "POST" and clean_path == "/api/datasets/inspect":
            csv_text = payload.get("csv_text")
            filename = str(payload.get("filename", "uploaded.csv"))
            if not isinstance(csv_text, str) or not csv_text.strip():
                return 400, {"error": "Payload must include non-empty 'csv_text'."}
            try:
                up = pd.read_csv(io.StringIO(csv_text))
            except Exception as exc:
                return 400, {"error": f"Failed parsing CSV: {exc}"}
            ts_col = next((c for c in up.columns if "time" in c.lower() or "date" in c.lower()), None)
            dup_ts = int(up[ts_col].duplicated().sum()) if ts_col else None
            return 200, _json_safe({
                "filename": filename,
                "read_only_inspection": True,
                "rows": int(len(up)),
                "columns": int(len(up.columns)),
                "timestamp_column": ts_col,
                "duplicate_timestamps": dup_ts,
                "schema": [
                    {
                        "column": str(col),
                        "dtype": str(up[col].dtype),
                        "missing_count": int(up[col].isna().sum()),
                        "unique_count": int(up[col].nunique(dropna=True)),
                    }
                    for col in up.columns
                ],
                "preview": up.head(20),
            })

        if m == "GET" and clean_path == "/api/signal-processing":
            df = self._load_paired_df()
            ds = get_dataset_overview(self._root)
            if df is None:
                return 200, {"available": False}
            val = df[df["split"].astype(str) == "validation"].tail(120).copy()
            if val.empty:
                val = df.tail(120).copy()
            sig_df = pd.DataFrame({
                "DeviceTimeStamp": val["DeviceTimeStamp"],
                "VL1_raw": val["CurrentVoltage:VL1"],
                "VL1_roll4_mean": val["CurrentVoltage:VL1"].rolling(4, min_periods=1).mean(),
                "IL1_raw": val["CurrentVoltage:IL1"],
                "IL1_roll4_mean": val["CurrentVoltage:IL1"].rolling(4, min_periods=1).mean(),
                "KW_raw": val["TotalPower:KW"],
                "KW_roll4_mean": val["TotalPower:KW"].rolling(4, min_periods=1).mean(),
                "ATI_raw": val["Overview:ATI"],
                "ATI_roll4_mean": val["Overview:ATI"].rolling(4, min_periods=1).mean(),
                "OLI_raw": val["Overview:OLI"],
                "OLI_roll4_mean": val["Overview:OLI"].rolling(4, min_periods=1).mean(),
                "quality_eligible": val["quality_eligible"],
                "conflicting_duplicate_timestamp_flag": val["conflicting_duplicate_timestamp_flag"],
            })
            return 200, _json_safe({
                "available": True,
                "methodology": "Multivariate low-rate electrical & thermal-indicator telemetry processing (past-only causal rolling windows; NO FFT/STFT waveform synthesis).",
                "filter_config": {
                    "causal_rolling_window": 4,
                    "centered_windows_allowed": False,
                    "alignment_policy": "Exact timestamp matching + conflict/missing-source quality gating",
                    "nominal_sampling_interval_min": 15,
                    "high_frequency_waveform_analysis": "Not supported on ~15-minute aggregate telemetry",
                },
                "quality_summary": {
                    "total_paired_rows": int(len(df)),
                    "quality_eligible_rows": int(df["quality_eligible"].astype(bool).sum()),
                    "conflicting_duplicate_rows": int(df["conflicting_duplicate_timestamp_flag"].astype(bool).sum()),
                    "missing_source_rows": int(df["missing_source_flag"].astype(bool).sum()),
                },
                "file_quality": ds.get("quality"),
                "series": sig_df,
            })

        if m == "GET" and clean_path == "/api/models":
            p3 = get_phase3_artifacts(self._root)
            meta_dir = self._root / "models" / "metadata"
            exported = (get_phase6_artifacts(self._root).get("deployment_manifest") or {}).get("exported_models", [])
            exported_ids = {item.get("model_version") or item.get("original_model_name") for item in exported if isinstance(item, dict)}
            meta_map: dict[str, Any] = {}
            if meta_dir.is_dir():
                for mp in sorted(meta_dir.glob("*.json")):
                    meta_map[mp.stem] = json.loads(mp.read_text(encoding="utf-8"))
            return 200, _json_safe({
                "selected_models": p3["selected_models"],
                "selection_note": "No formal winner promoted into models/selected/ due to n=3 validation positives; thermal_only__logistic_regression__seed42 serves as compact linear reference.",
                "metadata": p3["metadata"],
                "registry": p3["registry"],
                "model_comparison": p3["model_comparison"],
                "training_history": p3["training_history"],
                "model_metadata_files": meta_map,
                "exported_model_ids": sorted(x for x in exported_ids if x),
            })

        if m == "GET" and clean_path == "/api/fusion":
            p3 = get_phase3_artifacts(self._root)
            return 200, _json_safe({
                "research_question": "Does integrating electrical and thermal-condition information improve transformer OTI alarm/trip classification over individual modalities?",
                "conclusion": "Hypothesis H0 observed on this paired benchmark: naive concatenation of 42 electrical features + 3 thermal indicators degrades test Macro-F1 (Logistic Regression 0.8402 -> 0.4995; Linear SVM 0.9037 -> 0.4995) due to severe temporal covariate shift in energy/power features (KWH PSI=13.22) and 23-positive sparsity.",
                "metadata": p3["metadata"],
                "fusion_comparison": p3["fusion_comparison"],
                "model_comparison": p3["model_comparison"],
                "final_test": p3["final_test"],
            })

        if m == "GET" and clean_path == "/api/explainability":
            p4 = get_phase4_artifacts(self._root)
            rel_rows = p4.get("reliability_rows")
            sample_ids = (
                rel_rows["sample_id"].astype(str).head(150).tolist()
                if isinstance(rel_rows, pd.DataFrame) and "sample_id" in rel_rows.columns
                else []
            )
            return 200, _json_safe({
                "summary": (p4.get("summary") or {}).get("explainability"),
                "perm_thermal": p4.get("perm_thermal"),
                "coef_thermal": p4.get("coef_thermal"),
                "perm_multimodal": p4.get("perm_multimodal"),
                "shap_multimodal": p4.get("shap_multimodal"),
                "grouped_multimodal": p4.get("grouped_multimodal"),
                "high_corr_pairs": p4.get("high_corr_pairs"),
                "validation_sample_ids": sample_ids,
                "tree_shap_status": "unavailable_dependency (optional 'shap' package not installed; exact Linear Shapley & permutation importance provided)",
            })

        if m == "POST" and clean_path == "/api/explainability/sample":
            sample_id = str(payload.get("sample_id", "")).strip()
            model_id = str(payload.get("model_id", "thermal_only__logistic_regression__seed42")).strip()
            if not sample_id:
                return 400, {"error": "sample_id is required"}
            try:
                expl = explain_validation_sample(sample_id, model_id=model_id, root=self._root)
                return 200, _json_safe(expl)
            except (FileNotFoundError, ValueError) as exc:
                return 400, {"error": str(exc)}

        if m == "GET" and clean_path == "/api/reliability":
            p4 = get_phase4_artifacts(self._root)
            return 200, _json_safe({
                "summary": p4.get("summary"),
                "calibration_summary": p4.get("calibration_summary"),
                "calibration_table": p4.get("calibration_table"),
                "prob_vs_error": p4.get("prob_vs_error"),
                "stress_results": p4.get("stress_results"),
                "robustness_comparison": p4.get("robustness_comparison"),
                "shift_train_val": p4.get("shift_train_val"),
                "ood_summary": p4.get("ood_summary"),
                "ood_rows": p4.get("ood_rows").head(250) if isinstance(p4.get("ood_rows"), pd.DataFrame) else None,
                "reliability_summary": p4.get("reliability_summary"),
                "bootstrap_summary": p4.get("bootstrap_summary"),
            })

        if m == "POST" and clean_path == "/api/reliability/perturb":
            try:
                res = run_interactive_perturbation(
                    model_id=str(payload.get("model_id", "thermal_only__logistic_regression__seed42")),
                    perturbation_type=str(payload.get("perturbation_type", "gaussian_noise")),
                    level=float(payload.get("level", 0.2)),
                    seed=int(payload.get("seed", 4204)),
                    root=self._root,
                )
                return 200, _json_safe(res)
            except (FileNotFoundError, ValueError) as exc:
                return 400, {"error": str(exc)}

        if m == "GET" and clean_path == "/api/predictions/latest":
            pred = self.controller.latest_prediction
            if pred is None:
                return 200, {"prediction": None}
            return 200, _json_safe({
                "prediction": {
                    "prediction_id": pred.prediction_id,
                    "session_id": pred.session_id,
                    "source_timestamp": pred.source_timestamp,
                    "processing_timestamp": pred.processing_timestamp,
                    "raw_prediction": pred.smoothing.raw_prediction,
                    "smoothed_prediction": pred.smoothing.smoothed_prediction,
                    "class_probabilities": pred.inference.class_probabilities,
                    "predictive_entropy": pred.inference.predictive_entropy,
                    "ood_status": pred.inference.ood_status,
                    "reliability_status": pred.inference.reliability_status,
                    "calibration_status": pred.inference.calibration_status,
                    "model_version": pred.inference.model_version,
                    "top_feature_attributions": pred.top_feature_attributions,
                }
            })

        if m == "GET" and clean_path == "/api/predictions/history":
            rows = self.controller.db.get_predictions(session_id=self.controller.session_id, limit=250)
            return 200, _json_safe({"items": rows})

        if m == "GET" and clean_path == "/api/alerts/active":
            rows = self.controller.db.get_alerts(active_only=True, limit=200)
            return 200, _json_safe({"items": rows})

        if m == "GET" and clean_path == "/api/alerts/history":
            rows = self.controller.db.get_alerts(active_only=False, limit=500)
            return 200, _json_safe({"items": rows})

        if m == "POST" and clean_path.startswith("/api/alerts/") and clean_path.endswith("/acknowledge"):
            alert_id = clean_path.split("/")[3]
            updated = self.controller.alarm_manager.acknowledge_alert(alert_id)
            if updated is not None:
                self.controller.db.upsert_alert(updated)
                return 200, _json_safe({"alert": asdict(updated)})
            persisted = self.controller.db.update_alert_status(alert_id, acknowledgement_status="acknowledged")
            if persisted is None:
                return 404, {"error": f"Alert '{alert_id}' not found"}
            return 200, _json_safe({"alert": persisted})

        if m == "POST" and clean_path.startswith("/api/alerts/") and clean_path.endswith("/resolve"):
            alert_id = clean_path.split("/")[3]
            updated = self.controller.alarm_manager.resolve_alert(alert_id)
            if updated is not None:
                self.controller.db.upsert_alert(updated)
                return 200, _json_safe({"alert": asdict(updated)})
            persisted = self.controller.db.update_alert_status(
                alert_id, acknowledgement_status="acknowledged", resolution_status="resolved"
            )
            if persisted is None:
                return 404, {"error": f"Alert '{alert_id}' not found"}
            return 200, _json_safe({"alert": persisted})

        if m == "GET" and clean_path == "/api/replay/scenarios":
            return 200, _json_safe({"items": self._list_scenarios()})

        if m == "GET" and clean_path == "/api/replay/status":
            return 200, _json_safe(self.controller.status())

        if m == "POST" and clean_path == "/api/replay/start":
            rec = payload.get("recording_path")
            start_time = payload.get("start_time")
            end_time = payload.get("end_time")
            model_id = str(payload.get("model_id", "thermal_only__logistic_regression__seed42"))
            scenario_id = payload.get("scenario_id")
            if scenario_id and not rec:
                match = next((s for s in self._list_scenarios() if s.get("scenario_id") == scenario_id), None)
                if match is None:
                    return 404, {"error": f"Replay scenario '{scenario_id}' not found"}
                rec = str(self._root / match["source_recording"])
                start_time = start_time or match.get("start_time")
                end_time = end_time or match.get("end_time")
                model_id = match.get("model_id", model_id)
            rec = str(rec or (self._root / "data" / "processed" / "distributed_transformer_paired.csv"))
            st = self.controller.start(
                rec,
                model_id=model_id,
                start_time=start_time,
                end_time=end_time,
                max_records=payload.get("max_records"),
                playback_speed=float(payload.get("playback_speed", 1.0)),
                fast_mode=bool(payload.get("fast_mode", True)),
                background=bool(payload.get("background", False)),
            )
            return 200, _json_safe(st)

        if m == "POST" and clean_path == "/api/replay/step-forward":
            count = min(max(int(payload.get("count", 1)), 1), 100)
            res = self.controller.step_forward(count)
            return 200, _json_safe({"step": res, "replay": self.controller.status()})

        if m == "POST" and clean_path == "/api/replay/step-backward":
            count = min(max(int(payload.get("count", 1)), 1), 100)
            st = self.controller.step_backward(count)
            return 200, _json_safe(st)

        if m == "POST" and clean_path == "/api/replay/pause":
            return 200, _json_safe(self.controller.pause())

        if m == "POST" and clean_path == "/api/replay/resume":
            return 200, _json_safe(self.controller.resume())

        if m == "POST" and clean_path == "/api/replay/stop":
            return 200, _json_safe(self.controller.stop())

        if m == "POST" and clean_path == "/api/replay/reset":
            return 200, _json_safe(self.controller.reset())

        if m == "GET" and clean_path == "/api/monitoring":
            st = self.controller.status()
            evt = self.controller.latest_event
            pred = self.controller.latest_prediction
            hw = HardwareAcquisitionService.status()
            return 200, _json_safe({
                "operating_mode": st["mode"],
                "hardware": hw,
                "replay": st,
                "latest_event": None if evt is None else {
                    "transformer_id": evt.transformer_id,
                    "source_timestamp": evt.source_timestamp.isoformat(),
                    "measurements": evt.measurements,
                },
                "latest_prediction": None if pred is None else {
                    "prediction_id": pred.prediction_id,
                    "raw_prediction": pred.smoothing.raw_prediction,
                    "smoothed_prediction": pred.smoothing.smoothed_prediction,
                    "consecutive_abnormal": pred.smoothing.consecutive_abnormal,
                    "class_probabilities": pred.inference.class_probabilities,
                    "reliability_status": pred.inference.reliability_status,
                    "data_quality_status": pred.inference.data_quality_status,
                    "inference_latency_ms": pred.inference.inference_latency_ms,
                },
                "recent_events": self.controller.recent_events[-120:],
                "active_alerts": self.controller.db.get_alerts(active_only=True, limit=100),
            })

        if m == "GET" and clean_path == "/api/metrics/runtime":
            st = self.controller.status()
            return 200, _json_safe(self.controller.perf.summary(
                windows_generated=st["windows_generated"],
                predictions_generated=st["predictions_generated"],
                active_alerts=st["active_alerts"],
            ))

        if m == "GET" and clean_path == "/api/edge":
            p6 = get_phase6_artifacts(self._root)
            return 200, _json_safe({
                "environment": get_environment_identity(),
                "raspberry_pi_measured": False,
                "note": "Latency/memory numbers below were measured on the x86_64 Windows workstation CPU, NOT a physical Raspberry Pi 5. Raspberry Pi deployment bundle is prepared at deployment/raspberry_pi/.",
                "benchmarks": p6.get("benchmarks"),
                "summary": p6.get("summary"),
                "consistency": p6.get("consistency"),
                "deployment_manifest": p6.get("deployment_manifest"),
            })

        if m == "GET" and clean_path == "/api/hardware":
            bridge = get_shared_hardware_bridge(root=self._root)
            snap = bridge.status_snapshot()
            recent = bridge.recent_measurements_frame()
            return 200, _json_safe({
                "hardware_service": HardwareAcquisitionService.status(),
                "physical_devices": {
                    "raspberry_pi_5": {"connected": False, "status": "Not connected on workstation"},
                    "esp32": {"connected": False, "status": "Not connected on workstation"},
                    "isolated_sensors": {"connected": False, "calibrated": False, "real_hardware_rows": 0},
                },
                "snapshot": snap,
                "recent_measurements": recent.head(100),
            })

        if m == "POST" and clean_path == "/api/hardware/simulate-step":
            bridge = get_shared_hardware_bridge(root=self._root)
            out = bridge.step_simulated_bench_packet(
                voltage_v=float(payload.get("voltage_v", 12.0)),
                current_a=float(payload.get("current_a", 0.5)),
                surface_temp_c=float(payload.get("surface_temp_c", 31.5)),
                ambient_temp_c=float(payload.get("ambient_temp_c", 25.0)),
                disconnected_channel=payload.get("disconnected_channel"),
            )
            return 200, _json_safe({
                "source_type": "SYNTHETIC_HARDWARE_SIMULATION",
                "step_result": out,
                "snapshot": bridge.status_snapshot(),
                "recent_measurements": bridge.recent_measurements_frame().head(100),
            })

        if m == "GET" and clean_path == "/api/experiments":
            p3 = get_phase3_artifacts(self._root)
            p4 = get_phase4_artifacts(self._root)
            p6 = get_phase6_artifacts(self._root)
            p5_bench_path = self._root / "reports" / "phase5" / "runtime_benchmarks.csv"
            p5_bench = pd.read_csv(p5_bench_path) if p5_bench_path.is_file() else None
            report_files = []
            for base in ["reports", "final_submission"]:
                bpath = self._root / base
                if bpath.is_dir():
                    for f in sorted(bpath.rglob("*")):
                        if f.is_file() and f.suffix.lower() in {".md", ".csv", ".json", ".bib"}:
                            report_files.append({
                                "path": str(f.relative_to(self._root)).replace("\\", "/"),
                                "size_bytes": f.stat().st_size,
                                "ext": f.suffix.lower(),
                            })
            return 200, _json_safe({
                "metadata": p3.get("metadata"),
                "registry": p3.get("registry"),
                "model_comparison": p3.get("model_comparison"),
                "fusion_comparison": p3.get("fusion_comparison"),
                "robustness_comparison": p4.get("robustness_comparison"),
                "runtime_benchmarks": p5_bench,
                "edge_benchmarks": p6.get("benchmarks"),
                "sessions": self.controller.db.get_sessions(limit=25),
                "reports": report_files,
            })

        if m == "GET" and clean_path == "/api/reports/file":
            rel = (qs.get("path", [""])[0] or "").strip().replace("\\", "/")
            if not rel or ".." in rel or not (rel.startswith("reports/") or rel.startswith("final_submission/")):
                return 400, {"error": "Path must be a valid relative path inside 'reports/' or 'final_submission/'"}
            target = (self._root / rel).resolve()
            root_resolved = self._root.resolve()
            if not str(target).startswith(str(root_resolved)) or not target.is_file():
                return 404, {"error": f"Report file '{rel}' not found"}
            if target.stat().st_size > 2_000_000:
                return 413, {"error": "File exceeds 2 MB API preview limit"}
            return 200, {"path": rel, "content": target.read_text(encoding="utf-8", errors="replace")}

        return 404, {"error": f"Route not found: {m} {clean_path}"}


def start_http_server(
    api: MonitoringAPI,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
) -> tuple[ThreadingHTTPServer, threading.Thread]:
    """Start a lightweight stdlib HTTP JSON server backed by MonitoringAPI with CORS."""

    class Handler(BaseHTTPRequestHandler):
        def _send_cors(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

        def _send(self, code: int, data: dict[str, Any]) -> None:
            raw = json.dumps(_json_safe(data), default=str).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self._send_cors()
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self._send_cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            try:
                code, data = api.dispatch("GET", self.path)
                self._send(code, data)
            except Exception as exc:
                self._send(500, {"error": str(exc)})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                parsed = json.loads(raw_body.decode("utf-8")) if raw_body else {}
            except json.JSONDecodeError:
                self._send(400, {"error": "Invalid JSON request body"})
                return
            try:
                code, data = api.dispatch("POST", self.path, parsed)
                self._send(code, data)
            except Exception as exc:
                self._send(400, {"error": str(exc)})

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer((host, port), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def build_fastapi_app(api: MonitoringAPI):
    """Optional FastAPI app factory when `fastapi` is installed."""
    from fastapi import FastAPI, HTTPException, Request  # type: ignore
    from fastapi.middleware.cors import CORSMiddleware  # type: ignore

    app = FastAPI(title="IRON Transformer Monitoring Replay API")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.api_route("/api/{rest:path}", methods=["GET", "POST"])
    async def proxy(request: Request, rest: str):
        body = await request.json() if request.method == "POST" and await request.body() else {}
        q = f"?{request.url.query}" if request.url.query else ""
        code, data = api.dispatch(request.method, f"/api/{rest}{q}", body)
        if code >= 400:
            raise HTTPException(status_code=code, detail=data.get("error", "Request error"))
        return data

    return app
