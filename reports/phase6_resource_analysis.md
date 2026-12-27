# Phase 6 Edge Resource & Architecture Analysis

**Target Platform:** Raspberry Pi 5 (ARM64 CPU).  
**Config:** `configs/edge_runtime.yaml`, `deployment/raspberry_pi/runtime_config.yaml`.

## Resource Footprint Decisions
1. **Runtime Dependency Stripping:** `deployment/raspberry_pi/requirements-edge.txt` drops `torch`, `scikit-learn`, `scipy`, `matplotlib`, `streamlit`, and `pytest` from the headless edge service, keeping only `numpy`, `pandas`, `PyYAML`, stdlib `sqlite3`/`http.server` (and optional `onnxruntime`/`fastapi`).
2. **Bounded Buffers & DB Growth:** Ring buffers default to `128` rows per modality (`256` max queue). `MonitoringDatabase.prune_diagnostic_records()` bounds high-volume `replay_snapshots` and `sensor_events` while guaranteeing **audit-relevant `alerts` are never deleted**.
3. **Dashboard Decoupling:** `EdgeMonitoringService` (`src/deployment/edge_service.py`) runs independently of Streamlit; closing or disconnecting a browser UI does not interrupt local inference, OOD checks, alert evaluation, or SQLite persistence.
4. **Raspberry Pi 5 Suitability:** Streamlit UI hosting is best kept optional or hosted on a workstation over LAN, while the headless `EdgeMonitoringService` (`numpy_fp32` `0.071 ms` median inference on dev CPU, `< 3 KB` model file) is lightweight for Raspberry Pi 5.
