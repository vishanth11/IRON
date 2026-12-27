"""Rule-based alert manager with persistence, deduplication, hysteresis, and recovery."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import uuid

from src.monitoring.alarm_rules import load_alarm_rules
from src.monitoring.alarm_state import RuleTracker
from src.runtime.inference_engine import (
    STATUS_HIGH_UNCERTAINTY,
    STATUS_INCOMPLETE_INPUT,
    STATUS_INSUFFICIENT_HISTORY,
    STATUS_MODEL_ERROR,
    STATUS_OUT_OF_DISTRIBUTION,
    STATUS_SENSOR_DATA_STALE,
)
from src.runtime.prediction_manager import ManagedPrediction
from src.runtime.stream_processor import StreamStepResult


@dataclass
class AlertRecord:
    """Traceable alert artifact with category, rule provenance, and lifecycle status."""

    alert_id: str
    session_id: str
    source_timestamp: str
    processing_timestamp: str
    transformer_id: str
    alert_category: str
    severity: str
    triggering_rule: str
    condition: str
    alert_message: str
    supporting_values: dict[str, Any]
    model_version: str
    reliability_status: str
    acknowledgement_status: str = "unacknowledged"
    resolution_status: str = "active"
    transitions: list[str] = field(default_factory=list)


class AlarmManager:
    """Evaluates separate AI, measurement, sensor, quality, and reliability rule categories."""

    def __init__(self, rules_path: str | Path = "configs/alarm_rules.yaml") -> None:
        self.config = load_alarm_rules(rules_path)
        self.rules: dict[str, dict[str, Any]] = self.config.get("rules", {})
        hyst = self.config.get("hysteresis", {})
        self.default_cooldown = int(hyst.get("cooldown_windows", 2))
        self.default_recovery = int(hyst.get("recovery_consecutive_normal", 2))
        self.trackers: dict[str, RuleTracker] = {
            name: RuleTracker(rule_name=name) for name in self.rules
        }
        self.active_alerts: dict[str, AlertRecord] = {}
        self.alert_history: list[AlertRecord] = []
        self.current_state: str = "NORMAL"

    def reset(self) -> None:
        self.trackers = {name: RuleTracker(rule_name=name) for name in self.rules}
        self.active_alerts.clear()
        self.current_state = "NORMAL"

    def acknowledge_alert(self, alert_id: str) -> AlertRecord | None:
        for alert in self.alert_history:
            if alert.alert_id == alert_id:
                alert.acknowledgement_status = "acknowledged"
                alert.transitions.append(f"acknowledged@{datetime.now(timezone.utc).isoformat()}")
                return alert
        return None

    def resolve_alert(self, alert_id: str) -> AlertRecord | None:
        for alert in self.alert_history:
            if alert.alert_id == alert_id:
                alert.resolution_status = "resolved"
                alert.transitions.append(f"resolved@{datetime.now(timezone.utc).isoformat()}")
                self.active_alerts.pop(alert_id, None)
                for tr in self.trackers.values():
                    if tr.active_alert_id == alert_id:
                        tr.active = False
                        tr.active_alert_id = None
                return alert
        return None

    def evaluate(
        self,
        *,
        step: StreamStepResult,
        prediction: ManagedPrediction,
    ) -> tuple[str, list[AlertRecord], list[AlertRecord]]:
        """Evaluate rules, return (operational_state, newly_created_alerts, newly_recovered_alerts)."""
        inf = prediction.inference
        sm = prediction.smoothing
        evt = step.event
        meas = evt.measurements
        prob_pos = inf.class_probabilities.get("1") if inf.class_probabilities else None

        # Determine rule triggers independently across categories
        oti_a = meas.get("Overview:OTI_A")
        oti_t = meas.get("Overview:OTI_T")
        actual_lbl = evt.metadata.get("actual_label")
        source_oti_active = (
            (oti_a is not None and oti_a > 0)
            or (oti_t is not None and oti_t > 0)
            or (actual_lbl == 1)
        )

        oli_val = meas.get("Overview:OLI")
        oli_rule = self.rules.get("oil_level_indicator_low_demo", {})
        oli_warn = float(oli_rule.get("warning_threshold", 45.0))
        oli_crit = float(oli_rule.get("critical_threshold", 38.0))
        oli_low = oli_val is not None and oli_val <= oli_warn

        hi_rule = self.rules.get("ai_high_score_persistent", {})
        hi_thresh = float(hi_rule.get("warning_threshold", 0.85))

        trigger_map: dict[str, tuple[bool, dict[str, Any], str]] = {
            "ai_isolated_abnormal": (
                inf.prediction_available and sm.raw_prediction == 1 and sm.smoothed_prediction == 0,
                {"raw_prediction": sm.raw_prediction, "prob_positive": prob_pos},
                f"Isolated abnormal prediction (raw=1) at {prediction.source_timestamp}",
            ),
            "ai_persistent_abnormal": (
                inf.prediction_available and sm.smoothed_prediction == 1,
                {"consecutive_abnormal": sm.consecutive_abnormal_windows, "prob_positive": prob_pos},
                f"Persistent AI abnormal condition across {sm.consecutive_abnormal_windows} consecutive windows",
            ),
            "ai_high_score_persistent": (
                inf.prediction_available and prob_pos is not None and prob_pos >= hi_thresh,
                {"prob_positive_uncalibrated": prob_pos, "threshold": hi_thresh},
                f"Uncalibrated positive score ({prob_pos:.3f}) >= {hi_thresh:.2f}" if prob_pos is not None else "",
            ),
            "source_indicator_oti_alarm": (
                bool(source_oti_active),
                {"recorded_oti_alarm_or_trip": actual_lbl, "OTI_A": oti_a, "OTI_T": oti_t},
                "Source-documented OTI alarm/trip state active in recording",
            ),
            "oil_level_indicator_low_demo": (
                bool(oli_low),
                {"Overview:OLI": oli_val, "warning_threshold_demo": oli_warn, "units": "unknown"},
                f"Demonstration-only low OLI indicator ({oli_val} <= {oli_warn}; unit unconfirmed)",
            ),
            "sensor_incomplete_or_conflict": (
                inf.reliability_status == STATUS_INCOMPLETE_INPUT or not step.validation.is_valid,
                {"data_quality_status": inf.data_quality_status, "reason": step.validation.reason},
                f"Input quality check failed: {step.validation.reason}",
            ),
            "sensor_data_stale": (
                inf.reliability_status == STATUS_SENSOR_DATA_STALE,
                {"alignment_delta_s": step.window.time_alignment_delta_seconds},
                "Sensor observation exceeded configured synchronization tolerance",
            ),
            "model_out_of_distribution": (
                inf.reliability_status == STATUS_OUT_OF_DISTRIBUTION,
                {"ood_status": inf.ood_status, "ood_anomaly_score": inf.ood_anomaly_score},
                "Repeated unfamiliar/OOD telemetry relative to training distribution (not proof of fault)",
            ),
            "model_high_uncertainty": (
                inf.reliability_status == STATUS_HIGH_UNCERTAINTY,
                {"predictive_entropy_nats": inf.predictive_entropy},
                "Sustained elevated predictive entropy",
            ),
        }

        created: list[AlertRecord] = []
        recovered: list[AlertRecord] = []
        now_iso = datetime.now(timezone.utc).isoformat()

        for rule_name, rule_cfg in self.rules.items():
            if not rule_cfg.get("enabled", True) or rule_name not in trigger_map:
                continue
            triggered, support_vals, msg = trigger_map[rule_name]
            tracker = self.trackers[rule_name]
            act_p = int(rule_cfg.get("persistence_windows", 1))
            rec_p = int(rule_cfg.get("recovery_windows", self.default_recovery))
            action = tracker.step(
                triggered,
                activation_persistence=act_p,
                recovery_persistence=rec_p,
                cooldown_windows=self.default_cooldown,
            )
            if action == "activate":
                sev = str(rule_cfg.get("severity", "WARNING"))
                if rule_name == "oil_level_indicator_low_demo" and oli_val is not None and oli_val <= oli_crit:
                    sev = "CRITICAL"
                elif rule_name == "ai_high_score_persistent" and prob_pos is not None and prob_pos >= float(rule_cfg.get("critical_threshold", 0.98)):
                    sev = "WARNING"  # AI-only thresholds remain capped below certified protection CRITICAL
                alert = AlertRecord(
                    alert_id=f"alrt_{uuid.uuid4().hex[:12]}",
                    session_id=prediction.session_id,
                    source_timestamp=prediction.source_timestamp,
                    processing_timestamp=now_iso,
                    transformer_id=evt.transformer_id,
                    alert_category=str(rule_cfg.get("category", "general")),
                    severity=sev,
                    triggering_rule=rule_name,
                    condition=str(inf.predicted_condition or inf.reliability_status),
                    alert_message=msg,
                    supporting_values=support_vals,
                    model_version=inf.model_version,
                    reliability_status=inf.reliability_status,
                    transitions=[f"activated@{prediction.source_timestamp}"],
                )
                tracker.active_alert_id = alert.alert_id
                self.active_alerts[alert.alert_id] = alert
                self.alert_history.append(alert)
                created.append(alert)
            elif action == "recover" and tracker.active_alert_id:
                aid = tracker.active_alert_id
                tracker.active_alert_id = None
                existing = self.active_alerts.pop(aid, None)
                if existing is not None:
                    existing.resolution_status = "recovered"
                    existing.transitions.append(f"recovered@{prediction.source_timestamp}")
                    recovered.append(existing)

        # Derive current operational state
        if inf.reliability_status == STATUS_MODEL_ERROR:
            op_state = "MODEL_UNAVAILABLE"
        elif inf.reliability_status == STATUS_INSUFFICIENT_HISTORY:
            op_state = "INSUFFICIENT_DATA"
        elif inf.reliability_status in {STATUS_INCOMPLETE_INPUT, STATUS_SENSOR_DATA_STALE}:
            op_state = "SENSOR_UNAVAILABLE"
        elif any(a.severity == "CRITICAL" for a in self.active_alerts.values()):
            op_state = "CRITICAL"
        elif any(a.severity == "WARNING" for a in self.active_alerts.values()):
            op_state = "WARNING"
        elif inf.reliability_status == STATUS_OUT_OF_DISTRIBUTION:
            op_state = "OUT_OF_DISTRIBUTION"
        elif any(a.severity == "OBSERVATION" for a in self.active_alerts.values()):
            op_state = "OBSERVATION"
        else:
            op_state = "NORMAL"

        self.current_state = op_state
        return op_state, created, recovered

    def evaluate_hardware_event(
        self,
        *,
        session_id: str,
        device_id: str,
        source_timestamp: str,
        channel_qualities: dict[str, str],
        calibration_statuses: dict[str, str],
        sequence_status: dict[str, Any],
        communication_connected: bool = True,
        data_stale: bool = False,
        service_error: str | None = None,
    ) -> tuple[list[AlertRecord], list[AlertRecord]]:
        """Evaluate Phase 7 hardware-originated alert rules separately from AI alerts."""
        loss_rule = self.rules.get("hw_packet_loss", {})
        max_loss = float(loss_rule.get("max_loss_rate", 0.05))
        disconnected = [ch for ch, q in channel_qualities.items() if q == "disconnected"]
        out_of_range = [ch for ch, q in channel_qualities.items() if q in {"out_of_range", "invalid"}]
        uncal = [ch for ch, st in calibration_statuses.items() if st != "calibrated"]
        has_gap = int(sequence_status.get("packet_gap", 0)) > 0 or float(sequence_status.get("packet_loss_rate", 0.0)) > max_loss
        has_ts_err = bool(sequence_status.get("is_duplicate")) or bool(sequence_status.get("is_out_of_order"))

        hw_triggers: dict[str, tuple[bool, dict[str, Any], str]] = {
            "hw_sensor_disconnected": (
                bool(disconnected),
                {"disconnected_channels": disconnected},
                f"Disconnected sensor channels: {disconnected}",
            ),
            "hw_sensor_out_of_range": (
                bool(out_of_range),
                {"out_of_range_channels": out_of_range},
                f"Sensor channels out of range: {out_of_range}",
            ),
            "hw_sensor_uncalibrated": (
                bool(uncal),
                {"uncalibrated_channels": uncal},
                f"Uncalibrated channels active: {uncal}",
            ),
            "hw_communication_lost": (
                not communication_connected,
                {"connected": communication_connected},
                "ESP32 communication link lost or timed out",
            ),
            "hw_packet_loss": (
                has_gap,
                sequence_status,
                f"Packet sequence gap/loss detected (gap={sequence_status.get('packet_gap')})",
            ),
            "hw_timestamp_error": (
                has_ts_err,
                sequence_status,
                "Duplicate or out-of-order hardware packet sequence",
            ),
            "hw_data_stale": (
                bool(data_stale),
                {"stale": data_stale},
                "Hardware packet exceeded staleness threshold",
            ),
            "hw_service_failure": (
                service_error is not None,
                {"error": service_error},
                f"Hardware acquisition service error: {service_error}",
            ),
        }

        created: list[AlertRecord] = []
        recovered: list[AlertRecord] = []
        now_iso = datetime.now(timezone.utc).isoformat()
        for rule_name, (triggered, support, msg) in hw_triggers.items():
            cfg = self.rules.get(rule_name)
            if not cfg or not cfg.get("enabled", True):
                continue
            tracker = self.trackers[rule_name]
            act_p = int(cfg.get("persistence_windows", 1))
            rec_p = int(cfg.get("recovery_windows", 1))
            action = tracker.step(
                triggered,
                activation_persistence=act_p,
                recovery_persistence=rec_p,
                cooldown_windows=self.default_cooldown,
            )
            if action == "activate":
                alert = AlertRecord(
                    alert_id=f"alrt_{uuid.uuid4().hex[:12]}",
                    session_id=session_id,
                    source_timestamp=source_timestamp,
                    processing_timestamp=now_iso,
                    transformer_id=device_id,
                    alert_category=str(cfg.get("category", "HARDWARE")),
                    severity=str(cfg.get("severity", "WARNING")),
                    triggering_rule=rule_name,
                    condition=str(cfg.get("category", "HARDWARE")),
                    alert_message=msg,
                    supporting_values=support,
                    model_version="hardware_monitor",
                    reliability_status="HARDWARE_RULE",
                    transitions=[f"activated@{source_timestamp}"],
                )
                tracker.active_alert_id = alert.alert_id
                self.active_alerts[alert.alert_id] = alert
                self.alert_history.append(alert)
                created.append(alert)
            elif action == "recover" and tracker.active_alert_id:
                aid = tracker.active_alert_id
                tracker.active_alert_id = None
                existing = self.active_alerts.pop(aid, None)
                if existing is not None:
                    existing.resolution_status = "recovered"
                    existing.transitions.append(f"recovered@{source_timestamp}")
                    recovered.append(existing)
        return created, recovered
