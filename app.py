"""IRON Consolidated Industrial Condition-Monitoring & Research Application (Phases 1-8)."""
from __future__ import annotations

import json
import logging
from pathlib import Path
import tempfile

import pandas as pd
import streamlit as st

from src.acquisition.data_integrator import audit_bundle
from src.acquisition.data_validator import inspect_dataset
from src.acquisition.file_loader import load_dataset
from src.config import load_config
from src.dashboard.data_access import (
    explain_validation_sample,
    get_dataset_overview,
    get_phase3_artifacts,
    get_phase4_artifacts,
    get_phase6_artifacts,
    run_interactive_perturbation,
)
from src.dashboard.hardware_bridge import get_shared_hardware_bridge
from src.dashboard.monitoring_bridge import MonitoringBridge, list_replay_scenarios

CONFIG = load_config()
LOG_LEVEL = str(CONFIG.get("logging", {}).get("level", "INFO")).upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("iron.app")

PROJECT_NAME = CONFIG.get("project", {}).get("name", "IRON")
st.set_page_config(page_title=f"{PROJECT_NAME} | Transformer Edge-AI Monitor", layout="wide")

st.markdown(
    """
    <style>
    .stApp { background-color: #0b1220; color: #e6edf3; }
    .mode-banner {
        background-color: #162238; border-left: 4px solid #38bdf8;
        padding: 10px 14px; border-radius: 4px; margin-bottom: 12px;
        font-weight: 600; letter-spacing: 0.4px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title(f"{PROJECT_NAME} — Edge-AI Transformer Monitoring & Research Console")

bridge = MonitoringBridge(root=".")
hw_bridge = get_shared_hardware_bridge(".")
scenarios = list_replay_scenarios(".")

MODE = st.sidebar.radio(
    "Operating Mode",
    ["MODE A: Recorded-Data Replay", "MODE B: Hardware / Test-Signal Monitor"],
)
mode_label = (
    "RECORDED-DATA REPLAY — NOT A PHYSICAL SENSOR CONNECTION"
    if MODE.startswith("MODE A")
    else "HARDWARE ACQUISITION / SYNTHETIC TEST MODE — NO PHYSICAL HARDWARE CONNECTED ON WORKSTATION"
)
st.markdown(f'<div class="mode-banner">{mode_label}</div>', unsafe_allow_html=True)

PAGE = st.sidebar.radio(
    "Navigation",
    [
        "1. System Overview",
        "2. Transformer Measurements",
        "3. AI Intelligence Center",
        "4. Fusion Analysis",
        "5. Reliability Center",
        "6. Live-Style Monitoring",
        "7. Alert Center",
        "8. Replay Control Center",
        "9. Edge Performance",
        "10. Hardware Center",
        "11. Experiment & Report Center",
    ],
)


def _show_image(path: str, caption: str) -> None:
    p = Path(path)
    if p.is_file():
        st.image(str(p), caption=caption, use_container_width=True)


snap = bridge.overview_snapshot()
replay_st = snap["status"]["replay"]
tx = snap["transformer"]
latest_pred = snap["latest_prediction"]
rt = snap["runtime_metrics"]
overview = get_dataset_overview(".")
p3 = get_phase3_artifacts(".")
p4 = get_phase4_artifacts(".")
p6 = get_phase6_artifacts(".")

if PAGE == "1. System Overview":
    st.header("System Overview")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Operating Mode", "Replay" if MODE.startswith("MODE A") else "Hardware/Sim")
    c2.metric("Transformer ID", tx["transformer_id"])
    c3.metric("Operational State", replay_st["operational_state"])
    c4.metric("Active Alerts", replay_st["active_alerts"])
    c5.metric("Monitoring Status", replay_st["state"])

    st.write(
        {
            "reference_model": replay_st["model_version"] or "thermal_only__logistic_regression__seed42",
            "selection_status": "No Phase 3 winner selected (3 validation positives); fixed compact linear reference",
            "latest_prediction": latest_pred["raw_prediction"] if latest_pred else None,
            "reliability_status": latest_pred["reliability_status"] if latest_pred else None,
            "last_source_timestamp": replay_st["source_timestamp"],
            "last_processing_timestamp": replay_st["processing_timestamp"],
        }
    )

elif PAGE == "2. Transformer Measurements":
    st.header("Transformer Measurements & Sensor Availability")
    c1, c2, c3 = st.columns(3)
    c1.metric("Electrical Telemetry", overview["electrical_status"])
    c2.metric("Thermal / Condition Telemetry", overview["thermal_status"])
    c3.metric("Paired Quality-Eligible Records", overview["paired_multimodal_records"])

    manifest = overview.get("manifest")
    if isinstance(manifest, dict) and Path(manifest.get("processed_file", "")).is_file():
        df = pd.read_csv(manifest["processed_file"], parse_dates=["DeviceTimeStamp"])
        qe = df[df["quality_eligible"].astype(bool)]
        st.subheader("Verified Recorded Telemetry Trends")
        max_rows = min(500, len(qe))
        start_idx = st.slider("Start row index", 0, max(0, len(qe) - max_rows), 0)
        sub = qe.iloc[start_idx : start_idx + max_rows]
        cols = st.multiselect(
            "Verified channels",
            ["CurrentVoltage:VL1", "CurrentVoltage:IL1", "TotalPower:KW", "PowerFactor:Avg_PF", "Overview:ATI", "Overview:OLI", "Overview:WTI", "recorded_oti_alarm_or_trip"],
            default=["CurrentVoltage:VL1", "Overview:ATI", "Overview:OLI", "recorded_oti_alarm_or_trip"],
        )
        if cols:
            st.line_chart(sub.set_index("DeviceTimeStamp")[cols])

elif PAGE == "3. AI Intelligence Center":
    st.header("AI Intelligence Center")
    st.info("Reference Model: `thermal_only__logistic_regression__seed42` (uncalibrated probabilities; association != causation).")
    if latest_pred:
        st.subheader("Latest Sequential Inference")
        st.json(latest_pred)
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Global Permutation Importance (Thermal LR)")
        if p4["perm_thermal"] is not None:
            st.dataframe(p4["perm_thermal"], use_container_width=True)
        _show_image("reports/phase4/explainability/global_permutation_importance.png", "Global permutation importance")
    with c2:
        st.subheader("Multimodal Exact Linear Shapley (Top 15)")
        if p4["shap_multimodal"] is not None:
            st.dataframe(p4["shap_multimodal"].head(15), use_container_width=True)
        _show_image("reports/phase4/explainability/exact_linear_shapley_summary.png", "Exact linear Shapley summary")

    if p4["uncertainty_rows"] is not None and not p4["uncertainty_rows"].empty:
        st.subheader("Local Prediction Explanation (Validation Samples)")
        sid = st.selectbox("Select validation sample_id", p4["uncertainty_rows"]["sample_id"].astype(str).tolist()[:150])
        mdl = st.selectbox("Checkpoint", ["thermal_only__logistic_regression__seed42", "multimodal__logistic_regression__seed42"])
        if st.button("Compute Local Explanation"):
            expl = explain_validation_sample(sid, model_id=mdl, root=".")
            st.dataframe(expl["contributions"].head(15), use_container_width=True)

elif PAGE == "4. Fusion Analysis":
    st.header("Multimodal Fusion Analysis (Phase 3)")
    if p3["fusion_comparison"] is not None:
        st.subheader("Paired-Population Modality Deltas (Test Split, Descriptive)")
        st.dataframe(p3["fusion_comparison"], use_container_width=True)
    if p3["model_comparison"] is not None:
        st.subheader("All 15 Fixed-Configuration Experiments")
        st.dataframe(p3["model_comparison"], use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        _show_image("reports/experiments/figures/model_comparison_bar.png", "Test Macro-F1 across modalities")
        _show_image("reports/phase4/explainability/electrical_vs_thermal_contribution.png", "Grouped modality permutation")
    with c2:
        _show_image("reports/experiments/figures/fusion_improvement.png", "Multimodal fusion delta")

elif PAGE == "5. Reliability Center":
    st.header("Reliability, Calibration, Uncertainty, OOD & Robustness Center")
    if p4["calibration_table"] is not None:
        st.subheader("Uncalibrated Brier, ECE & Predictive Entropy")
        st.dataframe(p4["calibration_table"], use_container_width=True)
    if p4["robustness_comparison"] is not None:
        st.subheader("Cross-Modality Stress-Test Summary")
        st.dataframe(p4["robustness_comparison"], use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        _show_image("reports/phase4/uncertainty/reliability_diagram_uncalibrated.png", "Uncalibrated reliability diagram")
        _show_image("reports/phase4/robustness/noise_vs_performance.png", "Measurement noise sensitivity")
    with c2:
        _show_image("reports/phase4/ood_detection/ood_score_distribution.png", "Thermal OOD score distribution")
        _show_image("reports/phase4/distribution_shift/top_shifted_features_psi.png", "Train vs Validation PSI shift")
    if st.button("Run Reproducible 0.20-SD Gaussian Perturbation (Seed 4204)"):
        st.json(run_interactive_perturbation(perturbation_type="gaussian_noise", level=0.20, seed=4204, root="."))

elif PAGE == "6. Live-Style Monitoring":
    st.header("Live-Style Monitoring")
    df_rec = bridge.recent_measurements_frame()
    if df_rec.empty:
        st.info("Start or step a replay session in the Replay Control Center.")
    else:
        st.line_chart(df_rec.set_index("source_timestamp")[["Overview:ATI", "Overview:OLI"]])
        st.dataframe(df_rec[["source_timestamp", "operational_state", "reliability_status", "raw_prediction", "smoothed_prediction"]].tail(30), use_container_width=True)

elif PAGE == "7. Alert Center":
    st.header("Alert Center")
    active_only = st.checkbox("Active alerts only", value=False)
    alerts_df = bridge.alerts_frame(active_only=active_only)
    if alerts_df.empty:
        st.info("No alerts recorded yet.")
    else:
        st.dataframe(alerts_df, use_container_width=True)
        aid = st.selectbox("Select Alert ID", alerts_df["alert_id"].tolist())
        b1, b2 = st.columns(2)
        if b1.button("Acknowledge Alert"):
            bridge.acknowledge_alert(aid)
            st.rerun()
        if b2.button("Resolve Alert"):
            bridge.resolve_alert(aid)
            st.rerun()

elif PAGE == "8. Replay Control Center":
    st.header("Replay Control Center")
    sc_names = [s["scenario_id"] for s in scenarios]
    chosen_sc = st.selectbox("Validated Replay Scenario", sc_names) if sc_names else None
    speed = st.selectbox("Playback Speed", [0.25, 0.5, 1.0, 2.0, 5.0, 10.0], index=2)
    fast_mode = st.checkbox("Fast processing mode", value=True)
    c1, c2, c3, c4, c5 = st.columns(5)
    if c1.button("Start") and chosen_sc:
        sc = next(s for s in scenarios if s["scenario_id"] == chosen_sc)
        bridge.start_scenario(sc, playback_speed=float(speed), fast_mode=fast_mode)
        st.rerun()
    if c2.button("Step +1"):
        bridge.step_forward(1)
        st.rerun()
    if c3.button("Step -1"):
        bridge.step_backward(1)
        st.rerun()
    if c4.button("Run All"):
        bridge.controller.run_all()
        st.rerun()
    if c5.button("Stop & Reset"):
        bridge.stop()
        bridge.reset()
        st.rerun()
    st.progress(float(replay_st["progress_fraction"]))
    st.json(replay_st)

elif PAGE == "9. Edge Performance":
    st.header("Edge Performance Center (Phase 6)")
    env6 = (p6.get("summary") or {}).get("environment", {})
    st.info(f"Measured Environment: **{env6.get('environment_label', 'Workstation CPU')}** | Physical Raspberry Pi 5 test: **Pending device**.")
    if p6["benchmarks"] is not None:
        st.dataframe(p6["benchmarks"], use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        _show_image("reports/phase6/figures/backend_latency_comparison.png", "Inference latency by backend")
    with c2:
        _show_image("reports/phase6/figures/model_size_comparison.png", "Artifact size comparison")

elif PAGE == "10. Hardware Center":
    st.header("Hardware Monitoring Center (Phase 7)")
    hw_snap = hw_bridge.status_snapshot()
    esp = hw_snap["health"]["esp32"]
    st.warning("Physical ESP32 / Raspberry Pi 5 / isolated sensors are NOT connected on this workstation. Simulated test packets are tagged `synthetic_test`.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ESP32 Connected", str(esp["connected"]))
    c2.metric("Device ID", esp["device_id"] or "Not connected")
    c3.metric("Last Sequence", str(esp["last_sequence"]))
    c4.metric("Packet Loss", f"{esp['packet_loss_rate']:.2%}")
    if st.button("Send Controlled synthetic_test Packet"):
        hw_bridge.step_simulated_bench_packet()
        st.rerun()
    st.json({"health": hw_snap["health"], "compatibility": hw_snap["compatibility"], "ai_result": hw_snap["ai_result"]})

else:
    st.header("Experiment & Report Center")
    if p3["registry"] is not None:
        st.subheader("Phase 3 Experiment Registry")
        st.dataframe(p3["registry"], use_container_width=True)
    preds_df = bridge.predictions_history_frame()
    if not preds_df.empty:
        st.subheader("Persisted Replay Prediction History")
        st.dataframe(preds_df.head(100), use_container_width=True)
        st.download_button("Export Predictions CSV", preds_df.to_csv(index=False), file_name="iron_predictions.csv", mime="text/csv")
    single_upload = st.file_uploader("Inspect external CSV/Parquet file", type=["csv", "parquet", "pq"])
    if single_upload is not None:
        with tempfile.NamedTemporaryFile(suffix=Path(single_upload.name).suffix or ".csv", delete=False) as tf:
            tf.write(single_upload.getvalue())
            tpath = Path(tf.name)
        try:
            frame = load_dataset(tpath)
            st.json(inspect_dataset(frame, timestamp_column="", source_name=single_upload.name))
        finally:
            tpath.unlink(missing_ok=True)
