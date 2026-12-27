# User Manual — IRON Monitoring Console

1. **Select Operating Mode (Sidebar):** Choose `MODE A: Recorded-Data Replay` for validated Kaggle recordings or `MODE B: Hardware / Test-Signal Monitor` for ESP32 / `synthetic_test` packets. The top banner always indicates the active mode.
2. **Pages 1–2 (Overview & Measurements):** Verify electrical/thermal availability (`17,647` eligible rows) and inspect synchronized telemetry trends.
3. **Pages 3–5 (AI, Fusion & Reliability):** Inspect `thermal_only__logistic_regression__seed42` feature attributions, paired fusion deltas, uncalibrated Brier/ECE, OOD scores, and run reproducible stress perturbations.
4. **Pages 6–8 (Live-Style Monitor, Alerts & Replay Control):** Start/step/pause/stop a configured replay scenario (`configs/replay_scenarios/*.yaml`), monitor raw vs. smoothed predictions, and acknowledge/resolve alerts.
5. **Pages 9–11 (Edge Performance, Hardware & Reports):** Review workstation CPU benchmarks (`numpy_fp32`), ESP32 connection/compatibility status, and export prediction history CSVs.
