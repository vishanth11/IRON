# Demonstration Procedure — Mode 3: Fault, Sensor-Failure & Backup Demo

Use this procedure to demonstrate robustness and abstention safely without physical hardware:

1. **Simulated Sensor Disconnection & Recovery (`synthetic_test`):**
   - Run `python -m pytest tests/test_phase7_pipeline.py -v` or use Page 10 (`Send Controlled synthetic_test Packet`) with `Simulate Disconnect = surface_temp_c`.
   - Observe `SENSOR_DISCONNECTED` alert activation, `prediction_available = False`, and automatic recovery after 2 valid packets.
2. **Conflicting Duplicate-Minute Rejection (Real Kaggle Data):**
   - Replay `scenario_c_conflicting_quality_validation` (`python -m src.runtime.phase5_runner`).
   - Observe `2` conflicting rows rejected (`windows_rejected = 2`) and `sensor_incomplete_or_conflict` alerts logged without corrupting predictions.
3. **Offline Edge Inference Service:**
   - Run `python -m pytest tests/test_phase6_pipeline.py::test_offline_edge_service_api_and_sqlite -v` to demonstrate local HTTP inference + SQLite persistence with external DNS/network blocked.
4. **Controlled Stress-Test Perturbation:**
   - On Page 5 (Reliability Center), execute `0.20-SD` Gaussian noise (`seed=4204`) and compare validation Macro-F1 and prediction consistency.
