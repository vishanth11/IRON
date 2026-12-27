# IRON — 10-Slide Executive Presentation

## Slide 1: Title & Project Scope
- **Title:** Edge AI for Predictive Monitoring of Power Transformers Using Electrical and Thermal Measurements
- **Scope:** Replay-validated research prototype & portable edge deployment package (physical RPi 5 / ESP32 testing pending hardware)
- **Figure:** `final_submission/figures/fig01_system_architecture.png`
**Speaker Notes:** Introduce the project honestly as a replay-validated Edge-AI transformer monitoring research system with offline edge packaging and safety-gated hardware adapters.

---

## Slide 2: Problem Statement & Motivation
- Power transformers degrade under coupled electrical loading and oil/winding heating (IEEE Std C57.91-2011)
- Rural/distributed substations lack low-cost offline condition-monitoring pipelines
- Goal: Evaluate whether fusing electrical + thermal telemetry improves alarm classification at practical edge cost
**Speaker Notes:** Emphasize that AI predictions support engineering monitoring and never replace certified protection relays.

---

## Slide 3: Research Gap & Hypothesis
- Prior studies often train deep networks on randomly split rows without target-leakage or sensor-loss audits
- **H1:** Multimodal fusion improves classification over single modalities on the paired population
- **H0:** Naive multimodal fusion does not improve performance over individual modalities
**Speaker Notes:** Highlight our strict commitment to testing H0 vs H1 fairly on identical sample IDs.

---

## Slide 4: Dual-Mode System Architecture
- **Mode A (Replay):** 5 Kaggle CSVs -> Sync & Quality Control -> Edge Model -> Reliability -> Smoothing -> Alerts -> SQLite -> UI
- **Mode B (Hardware):** ESP32 (CRC-16 Serial) -> Compatibility Guard -> Threshold Alerts -> SQLite v2 -> UI
- **Figure:** `final_submission/figures/fig01_system_architecture.png`
**Speaker Notes:** Both modes share the same downstream `MeasurementEvent`, alert manager, and SQLite database.

---

## Slide 5: Dataset Audit & Chronological Splitting
- **Dataset:** Kaggle *Distributed Transformer Monitoring* (Jun 2019–Apr 2020, ~15-min median, unconfirmed units)
- **Paired Population:** 18,324 rows -> 17,647 quality-eligible (677 conflicting duplicate-minute rows excluded)
- **Chronological Splits:** Train 869 (23 pos), Validation 2,216 (3 pos), Test 14,562 (30 pos)
- **Leakage Guard:** Excluded `OTI_A`, `OTI_T`, `OTI` proxy, `MOG_A`
- **Figure:** `final_submission/figures/fig02_split_and_class_distribution.png`
**Speaker Notes:** Explain why deep learning (CNN-GRU) and future-risk prediction were rejected: tabular low-rate telemetry + only 23 training positives.

---

## Slide 6: Multimodal Experimental Design
- Identical sample IDs, target (`recorded_oti_alarm_or_trip`), and chronological boundaries across:
  - **Electrical-only:** 42 telemetry features (`CurrentVoltage`, `Power`, `PowerFactor`, `TotalPower`)
  - **Thermal/Condition-only:** 3 indicators (`WTI` binary, `ATI`, `OLI`)
  - **Multimodal:** All 45 features concatenated
- 5 fixed classical families (`Dummy`, `LogisticRegression`, `RandomForest`, `HistGradientBoosting`, `LinearSVC/SVM`)
**Speaker Notes:** Note that `models/selected/` remains empty because 3 validation positives do not support formal winner selection.

---

## Slide 7: Model Comparison & Fusion Findings
- **Thermal-only outperformed:** `linear_svm` Test Macro-F1 **0.9037** (`Bal. Acc. 0.8500`, TP=21/30, FP=1); `logistic_regression` **0.8402** (`Bal. Acc. 0.7666`, TP=16/30, FP=1)
- **Electrical-only & Multimodal collapsed:** Test Macro-F1 **0.4995** (0 TP)
- **Why Fusion Deteriorated:** 42 collinear electrical features + severe load/kWh shift (`KW` 5.7x higher in val; `KWH` PSI=13.22) overwhelmed 23 positive training rows
- **Figure:** `final_submission/figures/fig04_model_comparison_bar.png`, `fig05_fusion_improvement.png`
**Speaker Notes:** Present the negative fusion delta (-0.3407 LR, -0.4042 SVM) clearly as an honest, evidence-backed finding supporting H0.

---

## Slide 8: Explainability, Robustness & Edge Deployment
- **XAI:** `OLI` (-2.06) and `ATI` (-1.30) drive thermal LR; `WTI` = 0.0 throughout train/validation
- **Robustness:** Median imputation during total thermal loss caused 100% false alarms (`Macro-F1 0.0014`) -> explicit `NaN` abstention mandatory
- **Edge Optimization (Dev CPU):** `numpy_fp32` (2,516 B) **0.071 ms** median (`1.000` agreement, ~23.8x faster than joblib); Mahalanobis OOD `0.397 ms` (~105x faster than IsolationForest)
- **Figure:** `final_submission/figures/fig18_edge_latency_comparison.png`
**Speaker Notes:** Clarify that all edge latency benchmarks are workstation CPU measurements; Pi 5 bundle is prepared but untested on physical hardware.

---

## Slide 9: Replay & Hardware Prototype Validation
- **Replay Execution:** 4 real scenarios (`115` rows -> `112` valid predictions, `3` rejected conflicts, `28` SQLite alerts)
- **Offline Edge Service:** Validated with non-loopback network blocked (`41/41` pytest passing)
- **Hardware Status:** ESP32 firmware & Pi 5 scripts prepared; `0` physical observations (`INCOMPATIBLE_INPUT_DOMAIN` guard blocks Kaggle model on unmapped bench sensors)
**Speaker Notes:** Demonstrate that software simulation tests and physical hardware status are kept strictly separate.

---

## Slide 10: Conclusion & Future Work
- **Delivered:** End-to-end 8-phase offline monitoring research software, 11-page console, verified edge exports, 41 passing tests
- **Key Lesson:** Domain shift, class sparsity, and sensor-dropout abstention matter more than model depth on low-rate IoT telemetry
- **Next Steps:** Compile/flash ESP32 firmware, calibrate bench sensors, benchmark on physical Raspberry Pi 5, and collect `real_hardware` training data
**Speaker Notes:** Close with the mandatory safety statement: academic research prototype, not a certified protection relay.
