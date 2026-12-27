# Phase 7 System Architecture

**Target Pipeline:** `ESP32 -> Sensor Acquisition -> Raspberry Pi 5 -> Edge-AI Inference -> Reliability Assessment -> Alert Management -> Monitoring Dashboard`  
**Operating Modes Supported:**
1. `replay` — Recorded Kaggle telemetry via `PairedRecordingStreamSource` (`data/processed/distributed_transformer_paired.csv`).
2. `real_hardware` / `synthetic_test` — Sequential ESP32 packets via `ESP32HardwareSource` / `SimulatedHardwareTestSource`.

## Unified Downstream Pipeline
Both acquisition paths emit the identical `MeasurementEvent` contract (`src/acquisition/stream_interface.py`) and share:
- Validation & Calibration (`src/acquisition/calibration.py`, `src/runtime/input_validator.py`)
- Domain Compatibility Guard (`src/acquisition/model_compatibility.py`)
- Edge CPU Inference & OOD (`src/deployment/edge_inference_engine.py`, vectorized Mahalanobis)
- Alert Engine & Hysteresis (`src/monitoring/alarm_manager.py`, `configs/alarm_rules.yaml`)
- SQLite Schema v2 Persistence (`src/monitoring/database.py`: `hardware_measurements`, `hardware_health_events`, `alerts`, `predictions`, `replay_sessions`)
- Monitoring Dashboard (`app.py`, Page `10. Hardware Monitoring Center`)
