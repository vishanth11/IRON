# Computational benchmarks

Measurements are from this development machine only. Model size is the serialized joblib artifact size. Single-row latency is median and p95 over 100 warmed repeated `predict` calls, excluding model load. It includes any fitted sklearn preprocessing pipeline. No Raspberry Pi, ESP32, STM32, or edge-device performance is claimed. See `model_comparison.csv` and experiment metadata.
