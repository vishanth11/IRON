# Phase 7 Test Results (Software vs. Physical Separation)

## 1. Software & Simulation Tests — **EXECUTED & PASSED**
- `python -m pytest -v` -> **`38` passed, `0` failed** (`test_foundation.py` [3], `test_phase2_pipeline.py` [9], `test_phase3_pipeline.py` [3], `test_phase4_pipeline.py` [5], `test_phase5_pipeline.py` [7], `test_phase6_pipeline.py` [5], `test_phase7_pipeline.py` [6]).
- `python -m compileall -q src app.py main.py tests deployment/raspberry_pi` -> Exit code `0`.

`tests/test_phase7_pipeline.py` verified:
- CRC-16/CCITT packet framing, decode, tampering rejection, and missing-CRC rejection.
- `SerialPacketReceiver` & `MQTTPacketReceiver` bounded-queue ingestion and `PacketSequenceTracker` gap/duplicate/out-of-order detection.
- `CalibrationValidator` range checks, disconnect handling, and reference MAE/RMSE metrics.
- Unified `MeasurementEvent` schema across `PairedRecordingStreamSource` and `ESP32HardwareSource`.
- `ModelHardwareCompatibilityGuard` blocking incompatible bench sensors (`INCOMPATIBLE_INPUT_DOMAIN`) while permitting compatible inputs.
- End-to-end `HardwareAcquisitionPipeline` alerting (`SENSOR_DISCONNECTED`, `SENSOR_UNCALIBRATED`, `COMMUNICATION_LOST`, `HARDWARE_SERVICE_FAILURE`), hysteresis recovery, SQLite v2 persistence (`hardware_measurements`), and `HardwareDashboardBridge`.

## 2. Physical Hardware & Embedded Build Tests — **PENDING HARDWARE / TOOLCHAIN**
- ESP32 PlatformIO build (`pio run`): **Pending** (PlatformIO/ESP-IDF not installed on host).
- Physical ESP32 startup, sensor detection, serial transmission, Raspberry Pi 5 reception, and bench offline test: **Pending** (no physical Raspberry Pi 5, ESP32, or sensors connected).
