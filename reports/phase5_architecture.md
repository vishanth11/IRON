# Phase 5 System Architecture

**Prototype Boundary:** Recorded-data sequential replay prototype (`RECORDED_DATA_REPLAY — NOT A PHYSICAL SENSOR CONNECTION`). No physical sensors, live hardware connections, or certified protection relays are used.

## Pipeline Flow

```
Recorded Dataset (CSV / Parquet)
  -> PairedRecordingStreamSource (src/acquisition/stream_interface.py)
  -> ReplayController (src/runtime/replay_controller.py)
  -> StreamProcessor (src/runtime/stream_processor.py)
       ├── RuntimeTimestampManager (src/runtime/timestamp_manager.py)
       ├── MeasurementRingBuffer [electrical, thermal] (src/runtime/ring_buffer.py)
       ├── WindowScheduler (src/runtime/window_scheduler.py)
       └── RuntimeInputValidator (src/runtime/input_validator.py)
  -> RuntimeInferenceEngine + PredictionManager (src/runtime/inference_engine.py, prediction_manager.py)
       ├── LoadedModelBundle (src/runtime/model_loader.py)
       └── TemporalPredictionSmoother (src/runtime/temporal_smoother.py)
  -> AlarmManager + EventManager (src/monitoring/alarm_manager.py, event_manager.py)
  -> MonitoringDatabase [SQLite WAL] (src/monitoring/database.py)
  -> MonitoringAPI + MonitoringBridge -> Streamlit Dashboard (src/api/monitoring_api.py, app.py)
```

## Single-Controller State Management
`get_shared_controller()` provides one authoritative `ReplayController` protected by `threading.RLock`. Both the monitoring API (`MonitoringAPI`) and the dashboard bridge (`MonitoringBridge`) read and mutate the same controller instance, preventing duplicate sessions, duplicate predictions, or race conditions on Streamlit UI reruns.

## Phase 7 Hardware Abstraction Boundary
`src/acquisition/stream_interface.py` defines `MeasurementEvent`, `StreamSource`, `SerialStreamSource` (ESP32/STM32 stub), `MQTTStreamSource` (Raspberry Pi 5 stub), and `HardwareAcquisitionService`. Hardware stubs explicitly raise `NotImplementedError` so physical acquisition remains cleanly deferred.
