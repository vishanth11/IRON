# IRON — 20-Slide Technical Defense Presentation

## Slide 1: Title & Scope
- Edge AI for Predictive Monitoring of Power Transformers Using Electrical and Thermal Measurements
- Complete 8-Phase Replay-Validated Research Prototype & Portable Edge Package
**Speaker Notes:** State exact scope upfront: replay-validated software + hardware-ready edge artifacts.

---

## Slide 2: Motivation & Engineering Context
- Insulation life governed by hot-spot temperature and load cycles (IEEE Std C57.91-2011)
- Rural distribution transformers lack continuous local monitoring and reliability-aware alerts
**Speaker Notes:** Contrast certified protection relays vs. advisory AI condition monitoring.

---

## Slide 3: Research Gaps Identified
- Unaudited public datasets (duplicate timestamps, unknown units, proxy leakage)
- Unfair modality comparisons across mismatched sample IDs or random row splits
- Lack of sensor-dropout abstention, OOD separation, and CPU-benchmarked offline edge services
**Speaker Notes:** Explain how each phase directly closes one of these gaps.

---

## Slide 4: Research Questions & Hypotheses
- Primary RQ: Does multimodal fusion improve classification over single modalities at practical edge cost?
- H1 vs H0 evaluated on identical paired sample IDs (`test n=14,562`)
**Speaker Notes:** Emphasize zero test-driven model tuning.

---

## Slide 5: End-to-End Dual-Mode Architecture
- Mode A (Recorded Replay) & Mode B (ESP32 Hardware / Test Signal) -> unified `MeasurementEvent` -> SQLite v2 + 11-page Console
- **Figure:** `final_submission/figures/fig01_system_architecture.png`
**Speaker Notes:** Highlight clean decoupling between acquisition, inference, and UI.

---

## Slide 6: Primary Dataset Five-File Audit (Phase 2)
- `CurrentVoltage` (19,352), `Overview` (20,316), `Power` (19,309), `PowerFactor` (19,308), `TotalPower` (19,248)
- `18,324` exact matches -> `17,647` quality-eligible (`677` conflicting duplicate-minute rows excluded)
- **Figure:** `final_submission/figures/fig03_sampling_intervals.png`
**Speaker Notes:** Document 15-min median, 1-min bursts, and >24h gaps.

---

## Slide 7: Feature Semantics, Target & Leakage Prevention
- 42 electrical telemetry features + 3 thermal/condition indicators (`WTI` binary, `ATI`, `OLI`)
- Target: `OTI_A OR OTI_T > 0` (`56` positives); `OTI` excluded as threshold proxy; `MOG_A` excluded
- **Figure:** `final_submission/figures/fig02_split_and_class_distribution.png`
**Speaker Notes:** Negative = no recorded alarm/trip, not proven physical health.

---

## Slide 8: Chronological Validation & Model Eligibility (Phase 3)
- Train `869` (23 pos), Validation `2,216` (3 pos), Test `14,562` (30 pos)
- CNN/GRU/CNN-GRU rejected: tabular telemetry + 23 training positives + 3 validation positives
**Speaker Notes:** Explain why modest fixed classical configs are scientifically justified.

---

## Slide 9: Modality & Fusion Experimental Results
- `thermal_only` Linear SVM (`0.9037` Macro-F1) and Logistic Regression (`0.8402`) beat `electrical_only` (`0.4995`) and `multimodal` (`0.4995`)
- Fusion deltas: `-0.4042` (SVM), `-0.3407` (LR), `-0.0606` (RF/HistGB)
- **Figure:** `final_submission/figures/fig04_model_comparison_bar.png`, `fig05_fusion_improvement.png`
**Speaker Notes:** Support H0 with concrete confusion-matrix evidence (`fig07`, `fig08`).

---

## Slide 10: Why Multimodal Fusion Underperformed
- 42 collinear electrical features (`84` pairs `|rho| >= 0.90`) vs 23 positive training rows
- Strong covariate shift (`KWH` PSI=13.22, `KW` 11.94 -> 68.60) pushed multimodal log-odds deeply negative (`-20` to `-48`)
- **Figure:** `final_submission/figures/fig10_exact_linear_shapley.png`, `fig11_correlation_heatmap.png`
**Speaker Notes:** Cite exact Linear Shapley values (`MDIL1` 3.756, `THDIL1` 3.015).

---

## Slide 11: Explainable AI Audit (Validation Only)
- Thermal LR coefficients: `OLI` `-2.0567`, `ATI` `-1.3042`, `WTI` `0.0000` (constant 0 in train/val)
- Permutation Macro-F1 drop: `OLI` `0.0513`, `ATI` `0.0450`
- `shap` package absent -> exact Linear Shapley computed; tree SHAP marked `unavailable_dependency`
- **Figure:** `final_submission/figures/fig09_global_permutation_importance.png`
**Speaker Notes:** Caution that model attribution != physical fault causation.

---

## Slide 12: Noise, Drift & Sensor-Dropout Robustness
- Binary `WTI` excluded from continuous noise/drift and tested via binary flips
- `0.50 SD` Gaussian noise: FPR `11.88% -> 14.96%`; `0.30 SD` positive bias lowered FPR to `2.03%`
- Total thermal `median_impute` -> `100%` false alarms (`Macro-F1 0.0014`); raw `NaN` abstention mandatory
- **Figure:** `final_submission/figures/fig12_noise_robustness.png`, `fig13_sensor_dropout.png`
**Speaker Notes:** Explain sklearn 1.10 native NaN handling in RF/HGB vs pipeline rejection in LR/SVM.

---

## Slide 13: Calibration, Uncertainty & Block Bootstrap
- Uncalibrated Brier `0.0800`, ECE `0.1746`; calibration not fitted (`3 < 10` validation positives)
- Mean entropy: `0.2637 nats` (correct) vs `0.6236 nats` (errors); 10-member bootstrap disagreement `3.94%`
- Calendar-day block bootstrap (`2` positive blocks): `descriptive_only_insufficient_positive_blocks`
- **Figure:** `final_submission/figures/fig14_calibration_diagram.png`, `fig15_entropy_distribution.png`
**Speaker Notes:** Clearly distinguish predictive entropy from calibrated confidence.

---

## Slide 14: Distribution Shift & OOD Detection
- `IsolationForest` flagged `46.71%` thermal & `100%` multimodal validation rows (including all 3 val positives!)
- Vectorized Mahalanobis (`p99=3.42`) flagged `12.18%` thermal rows
- **Figure:** `final_submission/figures/fig16_ood_distribution.png`, `fig17_distribution_shift_psi.png`
**Speaker Notes:** Prove why OOD flagging must not suppress raw alarm indicators.

---

## Slide 15: Replay Engine, Smoothing & Alert Governance (Phase 5)
- Single authoritative `ReplayController`, past-only `TemporalPredictionSmoother`, YAML `AlarmManager` with hysteresis
- 4 real scenarios (`115` rows -> `112` predictions, `3` rejected conflicts, `28` SQLite alerts)
- `step_backward` rewinds active session SQLite artifacts cleanly without duplicate predictions
**Speaker Notes:** Review the 5 separate alert categories and provenance labels.

---

## Slide 16: Edge Export & Numerical Consistency (Phase 6)
- `numpy_fp32` (`2,516 B`), `numpy_int8` (`1,697 B`), PyTorch `ExportedProgram` FP32 & `torch.int8`
- `100.0%` (`1.000`) validation agreement across all 5 backends (`max_abs_error 6.06e-7` FP32, `0.00167` INT8)
- ONNX (`skl2onnx`/`onnx`/`onnxruntime`) implemented & guarded as `unavailable_dependency`
**Speaker Notes:** Describe catching and fixing the 2x logit scaling bug in 2-class softmax export!

---

## Slide 17: Workstation CPU Benchmarks & Optimizations
- `numpy_fp32`: **`0.071 ms`** median (`p95 0.107 ms`) vs `sklearn_joblib` `1.688 ms` (~23.8x speedup)
- `numpy_int8`: `0.075 ms` (dequantization overhead on 3 weights)
- `PrecomputedStandardizer` `0.0079 ms` (~87x); Mahalanobis OOD `0.397 ms` (~105x); batched SQLite writes
- **Figure:** `final_submission/figures/fig18_edge_latency_comparison.png`, `fig19_edge_size_comparison.png`
**Speaker Notes:** Emphasize workstation CPU origin; no Pi 5 power or latency fabricated.

---

## Slide 18: Offline Edge Service, Pi Bundle & ESP32 Firmware (Phases 6–7)
- Local HTTP service tested under non-loopback network block (`test_offline_edge_service_api_and_sqlite`)
- Portable `deployment/raspberry_pi/` + `firmware/esp32/` (CRC-16/CCITT, watchdog, non-blocking polling)
- `ModelHardwareCompatibilityGuard` (`INCOMPATIBLE_INPUT_DOMAIN`) protects against unmapped bench sensors
**Speaker Notes:** Review hardware-safety rules and uncompiled firmware / zero physical row status.

---

## Slide 19: Consolidated 11-Page Monitoring Console & QA
- Unified dark-navy Streamlit application (`app.py`) with Mode A (Replay) and Mode B (Hardware/Sim)
- `41 / 41` automated `pytest` unit, integration, and system tests passing; `compileall` exit `0`
**Speaker Notes:** Summarize Phase 8 audit classifications (`COMPLETE AND VERIFIED` vs `PENDING HARDWARE`).

---

## Slide 20: Key Findings, Limitations & Future Roadmap
- Thermal-only compact model (`numpy_fp32`) best fits sparse telemetry & edge constraints
- Limitations: single source, 56 positives, unknown units, absent Pi 5/ESP32/ONNX env
- Roadmap: physical Pi 5 + ESP32 bench execution, calibrated `real_hardware` collection, late fusion on multi-unit data
**Speaker Notes:** Reiterate mandatory safety disclaimer: research prototype, not a certified relay.
