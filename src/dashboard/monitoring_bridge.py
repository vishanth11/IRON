"""Authoritative dashboard-to-runtime bridge using one shared ReplayController."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.api.monitoring_api import MonitoringAPI
from src.runtime.replay_controller import ReplayController, get_shared_controller


def list_replay_scenarios(root: str | Path = ".") -> list[dict[str, Any]]:
    """Discover configured recorded-data replay scenarios."""
    scenario_dir = Path(root) / "configs" / "replay_scenarios"
    if not scenario_dir.is_dir():
        return []
    items = []
    for path in sorted(scenario_dir.glob("*.yaml")):
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        cfg["_path"] = str(path)
        items.append(cfg)
    return items


class MonitoringBridge:
    """Thin facade connecting Streamlit pages to the single shared runtime + SQLite store."""

    def __init__(self, controller: ReplayController | None = None, *, root: str | Path = ".") -> None:
        self.root = Path(root)
        self.controller = controller or get_shared_controller(root=self.root)
        self.api = MonitoringAPI(self.controller)

    def start_scenario(
        self,
        scenario: dict[str, Any],
        *,
        playback_speed: float = 1.0,
        fast_mode: bool = True,
        background: bool = False,
    ) -> dict[str, Any]:
        return self.controller.start(
            self.root / scenario["source_recording"],
            model_id=scenario.get("model_id", "thermal_only__logistic_regression__seed42"),
            start_time=scenario.get("start_time"),
            end_time=scenario.get("end_time"),
            playback_speed=playback_speed,
            fast_mode=fast_mode,
            background=background,
        )

    def start_recording(
        self,
        recording_path: str | Path,
        *,
        model_id: str = "thermal_only__logistic_regression__seed42",
        playback_speed: float = 1.0,
        fast_mode: bool = True,
        max_records: int | None = None,
        background: bool = False,
    ) -> dict[str, Any]:
        return self.controller.start(
            recording_path,
            model_id=model_id,
            playback_speed=playback_speed,
            fast_mode=fast_mode,
            max_records=max_records,
            background=background,
        )

    def step_forward(self, count: int = 1) -> dict[str, Any]:
        return self.controller.step_forward(count)

    def step_backward(self, count: int = 1) -> dict[str, Any]:
        return self.controller.step_backward(count)

    def pause(self) -> dict[str, Any]:
        return self.controller.pause()

    def resume(self) -> dict[str, Any]:
        return self.controller.resume()

    def stop(self) -> dict[str, Any]:
        return self.controller.stop()

    def reset(self) -> dict[str, Any]:
        return self.controller.reset()

    def overview_snapshot(self) -> dict[str, Any]:
        _, status_payload = self.api.dispatch("GET", "/api/status")
        _, current = self.api.dispatch("GET", "/api/transformer/current")
        _, latest_pred = self.api.dispatch("GET", "/api/predictions/latest")
        _, runtime = self.api.dispatch("GET", "/api/metrics/runtime")
        _, active_alerts = self.api.dispatch("GET", "/api/alerts/active")
        return {
            "status": status_payload,
            "transformer": current,
            "latest_prediction": latest_pred.get("prediction"),
            "runtime_metrics": runtime,
            "active_alerts": active_alerts.get("items", []),
        }

    def recent_measurements_frame(self) -> pd.DataFrame:
        events = self.controller.recent_events
        if not events:
            return pd.DataFrame()
        rows = []
        for e in events:
            row = {
                "source_timestamp": e["source_timestamp"],
                "operational_state": e["operational_state"],
                "reliability_status": e["reliability_status"],
                "data_quality_status": e["data_quality_status"],
                "raw_prediction": e["raw_prediction"],
                "smoothed_prediction": e["smoothed_prediction"],
            }
            for k, v in e.get("measurements", {}).items():
                row[k] = v
            rows.append(row)
        df = pd.DataFrame(rows)
        df["source_timestamp"] = pd.to_datetime(df["source_timestamp"])
        return df

    def predictions_history_frame(self, *, session_id: str | None = None) -> pd.DataFrame:
        rows = self.controller.db.get_predictions(session_id=session_id, limit=500)
        return pd.DataFrame(rows)

    def alerts_frame(self, *, session_id: str | None = None, active_only: bool = False) -> pd.DataFrame:
        rows = self.controller.db.get_alerts(session_id=session_id, active_only=active_only, limit=500)
        return pd.DataFrame(rows)

    def sessions_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.controller.db.get_sessions(limit=50))

    def unified_timeline_frame(self, *, session_id: str | None = None) -> pd.DataFrame:
        sid = session_id or self.controller.session_id
        preds = self.controller.db.get_predictions(session_id=sid, limit=250)
        alerts = self.controller.db.get_alerts(session_id=sid, limit=250)
        sevs = self.controller.db.get_sensor_events(session_id=sid, limit=250)
        syss = self.controller.db.get_system_events(session_id=sid, limit=250)

        items: list[dict[str, Any]] = []
        for p in preds:
            items.append({
                "timestamp": p["source_timestamp"],
                "event_source": "AI_PREDICTION",
                "severity_or_status": p["reliability_status"],
                "summary": f"raw={p['raw_prediction']}, smoothed={p['smoothed_prediction']}, model={p['model_version']}",
                "details": p["class_probabilities"],
            })
        for a in alerts:
            items.append({
                "timestamp": a["source_timestamp"],
                "event_source": f"ALERT:{a['alert_category']}",
                "severity_or_status": f"{a['severity']} ({a['resolution_status']})",
                "summary": f"[{a['triggering_rule']}] {a['alert_message']}",
                "details": a["supporting_values"],
            })
        for s in sevs:
            items.append({
                "timestamp": s["timestamp"],
                "event_source": "SENSOR_EVENT",
                "severity_or_status": s["event_type"],
                "summary": f"{s['sensor_name']}: {s['event_description']}",
                "details": None,
            })
        for sy in syss:
            items.append({
                "timestamp": sy["timestamp"],
                "event_source": "SYSTEM_EVENT",
                "severity_or_status": sy["event_type"],
                "summary": sy["event_message"],
                "details": None,
            })
        if not items:
            return pd.DataFrame(columns=["timestamp", "event_source", "severity_or_status", "summary", "details"])
        return pd.DataFrame(items).sort_values("timestamp", ascending=False).reset_index(drop=True)

    def acknowledge_alert(self, alert_id: str) -> bool:
        code, _ = self.api.dispatch("POST", f"/api/alerts/{alert_id}/acknowledge")
        return code == 200

    def resolve_alert(self, alert_id: str) -> bool:
        code, _ = self.api.dispatch("POST", f"/api/alerts/{alert_id}/resolve")
        return code == 200
