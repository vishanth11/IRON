# System Architecture Summary

IRON integrates two acquisition modes into a single downstream pipeline (`src/acquisition/stream_interface.py` -> `MeasurementEvent`):
1. **Acquisition & Validation:** `PairedRecordingStreamSource` (replay) or `ESP32HardwareSource` (CRC-16/CCITT serial/MQTT) -> `RuntimeInputValidator` / `CalibrationValidator`.
2. **Compatibility & Edge Inference:** `ModelHardwareCompatibilityGuard` blocks unmapped bench sensors (`INCOMPATIBLE_INPUT_DOMAIN`); compatible inputs execute via `EdgeInferenceEngine` (`numpy_fp32`: `0.071 ms` dev median) or `RuntimeInferenceEngine`.
3. **Reliability & Alerting:** Vectorized Mahalanobis OOD (`0.397 ms`), Shannon entropy, `TemporalPredictionSmoother`, and YAML-driven `AlarmManager` with hysteresis.
4. **Persistence & UI:** Atomic SQLite WAL (`src/monitoring/database.py`, Schema v2) shared across `MonitoringAPI`, `EdgeMonitoringService`, and the 11-page `app.py` console.
