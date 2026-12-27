# Phase 6 Deployment & Research Limitations

1. **No Physical Raspberry Pi 5 / ESP32 / STM32 Hardware Test:** All latency, CPU, and memory benchmarks were collected on a Windows x86_64 development workstation. Real ARM64 Raspberry Pi 5 latency, thermal throttling, and physical power/energy consumption remain unmeasured until hardware is tested.
2. **ONNX Dependencies Absent on Workstation:** `onnx`, `onnxruntime`, `skl2onnx`, and `onnxscript` are not installed in this environment, so `.onnx` export and `onnxruntime` execution are implemented and guarded as `unavailable_dependency` rather than fabricated.
3. **No Phase 3 Selected Winner:** `models/selected/` remains empty (`3` validation positives); Phase 6 exported and benchmarked the compact linear reference `thermal_only__logistic_regression__seed42` (plus `multimodal__logistic_regression__seed42`).
4. **Uncalibrated Scores:** Edge predictions continue to emit uncalibrated probabilities (`calibration_status = "uncalibrated"`).
5. **INT8 Overhead on Micro-Models:** Quantizing a 3-feature linear classifier saves bytes on disk (`1,697 B` vs `2,516 B`) but slightly increases single-row latency (`0.075 ms` vs `0.071 ms`) due to dequantization.
6. **Physical Sensor Interfaces Inactive:** `SerialMeasurementSource` and `MQTTMeasurementSource` intentionally raise `NotImplementedError`; Phase 7 will handle isolated hardware acquisition.
