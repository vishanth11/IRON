# IRON — 15-Slide Presentation

## Slide 1: Title & Scope
- Edge AI for Predictive Monitoring of Power Transformers Using Electrical and Thermal Measurements
- Replay-Validated Research Prototype & Hardware-Ready Edge Package
**Speaker Notes:** Overview of 8 completed phases and honest hardware/data boundaries.

---

## Slide 2: Engineering Problem & Literature Context
- Transformer thermal insulation aging driven by loading & ambient conditions (IEEE Std C57.91-2011)
- Traditional DGA/manual inspections vs. continuous local edge monitoring
- Need for offline, fault-tolerant inference without cloud dependency
**Speaker Notes:** Frame the real substation motivation and safety constraints.

---

## Slide 3: Research Questions & Hypotheses
- Central RQ: Does electrical–thermal fusion improve classification over single modalities at practical edge cost?
- Secondary RQs: Feature attribution, noise/dropout robustness, calibration, OOD shift, edge latency
**Speaker Notes:** Contrast H1 (fusion gain) vs H0 (no gain under paired evaluation).

---

## Slide 4: Dual-Mode System Architecture
- Mode A (Recorded-Data Replay) & Mode B (ESP32 -> Pi 5 Hardware Gateway)
- Unified `MeasurementEvent` -> Validation -> Edge Inference -> Reliability -> Alerts -> SQLite
- **Figure:** `final_submission/figures/fig01_system_architecture.png`
**Speaker Notes:** Explain why avoiding two separate AI pipelines eliminates training-serving skew.

---

## Slide 5: Dataset Audit & Data Quality (Phase 2)
- 5 Kaggle CSVs (`CurrentVoltage`, `Overview`, `Power`, `PowerFactor`, `TotalPower`)
- `18,324` exact minute matches -> `17,647` eligible (`677` conflicting duplicate-minute rows excluded)
- Irregular intervals: 15-min median, 1-min bursts, >24h gaps (`fig03_sampling_intervals.png`)
**Speaker Notes:** Highlight undocumented units and binary `WTI` discovery.

---

## Slide 6: Signal Processing, Leakage Guard & Temporal Splits
- Telemetry processing only (no fabricated FFT waveforms on 15-min data)
- Target: `recorded_oti_alarm_or_trip` (`56` positives total); `OTI`, `OTI_A`, `OTI_T`, `MOG_A` excluded
- Chronological splits: Train `869` (23 pos), Val `2,216` (3 pos), Test `14,562` (30 pos)
- **Figure:** `final_submission/figures/fig02_split_and_class_distribution.png`
**Speaker Notes:** Explain why random row splitting would cause severe temporal leakage.

---

## Slide 7: Model Development & Eligibility (Phase 3)
- Deep sequence models (`CNN`, `GRU`, `CNN-GRU`) & future risk rejected (`23` pos train, tabular cadence)
- 5 classical families evaluated across `electrical_only` (42), `thermal_only` (3), `multimodal` (45)
- Training-only `StandardScaler` & balanced class weights
**Speaker Notes:** Note empty `models/selected/` due to 3 validation positives.

---

## Slide 8: Multimodal Fusion Results
- `thermal_only` Linear SVM: Test Macro-F1 `0.9037`, Bal. Acc. `0.8500`
- `thermal_only` Logistic Regression: Test Macro-F1 `0.8402`, Bal. Acc. `0.7666`
- `electrical_only` & `multimodal`: Test Macro-F1 `0.4995` (0 TP; fusion delta `-0.3407` LR, `-0.4042` SVM)
- **Figure:** `final_submission/figures/fig04_model_comparison_bar.png`
**Speaker Notes:** Explain how 42 shifted electrical features overwhelmed 3 thermal indicators.

---

## Slide 9: Explainable AI & Collinearity (Phase 4)
- Thermal LR permutation importance: `OLI` `0.0513`, `ATI` `0.0450`, `WTI` `0.0000`
- `84` pairs with `|Spearman rho| >= 0.90` across `8` clusters (`fig11_correlation_heatmap.png`)
- Exact Linear Shapley confirms electrical load/harmonic margins (`-20` to `-48`) suppressed fusion positives
**Speaker Notes:** Emphasize statistical association vs. physical fault causation.

---

## Slide 10: Robustness & Sensor-Dropout Findings
- `0.50 SD` Gaussian noise raises thermal LR validation FPR `11.88% -> 14.96%` (`fig12_noise_robustness.png`)
- Silent median imputation under total thermal loss caused `100%` false alarms (`Macro-F1 0.0014`)
- Explicit `NaN` abstention (`INCOMPLETE_INPUT`) required (`fig13_sensor_dropout.png`)
**Speaker Notes:** Note that sklearn 1.10 RF/HGB natively score `NaN`, requiring an external validator.

---

## Slide 11: Calibration, Uncertainty, Shift & OOD
- Uncalibrated Brier `0.0800`, ECE `0.1746`; calibration blocked (`3 < 10` positives)
- Mean entropy higher on errors (`0.6236` vs `0.2637 nats`)
- `KWH` (`PSI=13.22`) & `KW` (`PSI=10.82`) shift triggered `46.7%` thermal & `100%` multimodal OOD flags (`fig17_distribution_shift_psi.png`)
**Speaker Notes:** OOD != fault; OOD flagged all 3 validation positives.

---

## Slide 12: Operational Replay, Smoothing & Alerting (Phase 5)
- Sequential controller + ring buffers + past-only persistence smoother + hysteresis alert manager
- 4 real replay scenarios: `115` rows -> `112` valid predictions, `3` rejected conflicts, `28` SQLite alerts
**Speaker Notes:** Explain source_timestamp preservation vs wall-clock processing_timestamp.

---

## Slide 13: Edge Export, Quantization & Benchmarks (Phase 6)
- `numpy_fp32` (`2,516 B`): `0.071 ms` median (`p95 0.107 ms`), `1.000` agreement (`6.06e-7` error)
- `numpy_int8` (`1,697 B`): `0.075 ms` median (`1.000` agreement, `0.00167` error) — dequantization overhead on 3 weights
- Vectorized Mahalanobis (`0.397 ms`) & PrecomputedStandardizer (`0.0079 ms`); ONNX pending `onnxruntime`
- **Figure:** `final_submission/figures/fig18_edge_latency_comparison.png`
**Speaker Notes:** Clarify workstation CPU measurements vs. pending Pi 5 hardware tests.

---

## Slide 14: ESP32 Firmware & Hardware Compatibility (Phase 7)
- Modular PlatformIO ESP32 project (`CRC-16/CCITT`, `115200 baud`, non-blocking `millis()`, watchdog)
- Compatibility guard (`INCOMPATIBLE_INPUT_DOMAIN`) blocks Kaggle OTI model on raw bench sensors
- `41/41` pytest passing; physical Pi 5 / ESP32 / sensor tests pending hardware
**Speaker Notes:** Reiterate electrical safety gates (isolated low-voltage only).

---

## Slide 15: Conclusion, Limitations & Roadmap
- Honest negative fusion finding, verified edge runtime, 11-page dashboard, 41 automated tests
- Limitations: 56 total positives, unconfirmed units, no physical hardware attached
- Future: Physical Pi 5 + ESP32 bench runs, calibrated `real_hardware` dataset collection
**Speaker Notes:** Academic prototype disclaimer.
