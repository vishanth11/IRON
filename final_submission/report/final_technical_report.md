# Edge AI for Predictive Monitoring of Power Transformers Using Electrical and Thermal Measurements: A Replay-Validated Research Prototype and Edge Deployment Package

---

## FRONT MATTER

### Title Page
- **Project Title:** Edge AI for Predictive Monitoring of Power Transformers Using Electrical and Thermal Measurements *(Replay-Validated Research Prototype & Hardware-Ready Edge Package)*
- **Submitted By:** `[Student / Researcher Name(s) Placeholder]`
- **Institution / Department:** `[Department & Institution Placeholder]`
- **Academic Supervisor:** `[Supervisor Name Placeholder]`
- **Date:** 2026-12-27

### Declaration & Certificate Placeholders
- **Declaration:** `[Declaration placeholder — certify original implementation and verified experimental results]`
- **Certificate:** `[Institution / Supervisor signature placeholder]`
- **Acknowledgement:** `[Acknowledgement placeholder]`

> [!IMPORTANT]
> **Mandatory Safety & Scope Statement:** This project is an academic transformer-monitoring research prototype. It is not a certified transformer protection system. AI predictions are intended to support engineering monitoring and must not independently control critical electrical equipment. All model evaluations and replay experiments use the public Kaggle *Distributed Transformer Monitoring* telemetry dataset; physical Raspberry Pi 5 and ESP32 hardware tests remain pending target device connection.

### Abstract
Power distribution transformers require continuous condition monitoring to detect abnormal thermal and electrical behavior before equipment damage occurs. This project investigates whether combining electrical and thermal-condition telemetry improves retrospective transformer alarm classification over single modalities within an offline, edge-compatible monitoring architecture. Using the five-file *Distributed Transformer Monitoring* Kaggle dataset (`18,324` minute-aligned rows; `17,647` quality-eligible records; `56` positive `OTI_A`/`OTI_T` events), strictly chronological splits (`869` train [`23` pos], `2,216` validation [`3` pos], `14,562` test [`30` pos]) and target-leakage exclusions (`OTI_A`, `OTI_T`, `OTI`, `MOG_A`) were enforced. Five classical model families were evaluated on identical sample IDs across `electrical_only` (`42` features), `thermal_only` (`3` indicators), and `multimodal` (`45` features). `thermal_only` models outperformed both `electrical_only` and `multimodal` fusion (`linear_svm` test Macro-F1 `0.9037`; `logistic_regression` `0.8402` vs. multimodal `0.4995`), because `42` collinear electrical features and cumulative load/kWh drift overwhelmed `23` positive training examples. The compact linear reference (`thermal_only__logistic_regression__seed42`, exported to `numpy_fp32`, `2,516 bytes`, `0.071 ms` workstation CPU latency, `1.000` validation agreement) was integrated with vectorized Mahalanobis OOD detection (`0.397 ms`), sensor-dropout abstention, a sequential recorded-data replay engine with SQLite WAL persistence, an 11-page monitoring console, and modular ESP32 / Raspberry Pi 5 deployment artifacts.

**Keywords:** Power Transformer Monitoring, Edge AI, Multimodal Fusion, Explainable AI, Out-of-Distribution Detection, Recorded-Data Replay, Quantization.

### Table of Contents
1. Chapter 1 — Introduction
2. Chapter 2 — Literature Review
3. Chapter 3 — System Requirements and Architecture
4. Chapter 4 — Dataset and Methodology
5. Chapter 5 — Machine-Learning Development & Multimodal Fusion
6. Chapter 6 — Explainability and Reliability
7. Chapter 7 — Monitoring, Replay, Edge Deployment & Hardware Readiness
8. Chapter 8 — Results and Discussion
9. Chapter 9 — Conclusion and Future Work
10. Appendices A–D

### List of Figures & Tables
- **Figures (`final_submission/figures/`):** `fig01_system_architecture.png` through `fig20_latency_vs_macro_f1.png`
- **Tables:** Tables 2.1 (Literature Matrix), 4.1 (Dataset Audit), 5.1 (Model Comparison), 5.2 (Multimodal Fusion Deltas), 6.1 (Robustness & Calibration), 7.1 (Workstation Edge Benchmarks), 8.1 (Research Question Answers), A.1 (Risk Register).

### Abbreviations
- **ATI / OTI / WTI / OLI:** Ambient / Oil / Winding Temperature Indicator; Oil-Level Indicator
- **OTI_A / OTI_T / MOG_A:** Oil Temperature Indicator Alarm / Trip; Magnetic Oil Gauge Indicator
- **ECE / PSI / KS:** Expected Calibration Error; Population Stability Index; Kolmogorov–Smirnov
- **OOD / CRC / WAL:** Out-of-Distribution; Cyclic Redundancy Check; Write-Ahead Logging

---

## CHAPTER 1 — INTRODUCTION

Power transformers are capital-intensive grid assets whose thermal and electrical excursions accelerate insulation aging (IEEE Std C57.91-2011). While IoT telemetry enables continuous monitoring, many research prototypes train neural networks on randomly split datasets, ignore target leakage, fail silently on disconnected sensors, or lack offline edge packaging.

### Problem Statement & Central Research Question
> *"Does integrating electrical and thermal-condition information improve transformer-condition classification compared with electrical-only and thermal-only models, while remaining computationally practical for edge deployment?"*

### Hypotheses
- **$H_1$:** Multimodal electrical–thermal fusion outperforms individual modalities on the identical paired evaluation population.
- **$H_0$:** Multimodal fusion does not provide a practical improvement over individual modalities on the available dataset.

### Objectives, Scope & Contributions
1. Audit and synchronize the five-file Kaggle *Distributed Transformer Monitoring* dataset with strict chronological separation and leakage guards.
2. Benchmark electrical-only, thermal-only, and multimodal models fairly on identical sample IDs.
3. Implement validation-only XAI, robustness stress tests, uncertainty diagnostics, OOD detection, and abstention policies.
4. Build an offline sequential replay pipeline, rule-based alert manager, SQLite persistence, and 11-page monitoring console.
5. Export and benchmark lightweight edge inference artifacts (`numpy_fp32`, `numpy_int8`, PyTorch `ExportedProgram`) and prepare portable Raspberry Pi 5 / ESP32 deployment assets without fabricating unmeasured hardware claims.

---

## CHAPTER 2 — LITERATURE REVIEW

| Study / Standard | Focus | Key Contribution | Relevance to IRON |
|---|---|---|---|
| IEEE Power & Energy Society (2012), *IEEE Std C57.91-2011* (`10.1109/IEEESTD.2012.6166928`) | Mineral-oil transformer thermal loading | Establishes physical relationship between load, oil/winding temperature rise, and insulation aging | Motivates tracking electrical load alongside thermal indicators without equating statistical alerts to certified relays |
| Putchala, *Distributed Transformer Monitoring* (Kaggle v1) | IoT transformer telemetry | Five-file field telemetry (`CurrentVoltage`, `Overview`, `Power`, `PowerFactor`, `TotalPower`) | Primary dataset; requires independent schema/unit audit before modeling |
| Breiman (2001), *Machine Learning* (`10.1023/A:1010933404324`) | Random Forests | Ensemble decision trees for tabular data | Strong nonlinear baseline benchmarked against linear models |
| Pedregosa et al. (2011), *JMLR* | Scikit-learn | Standardized pipeline, scaling, and classical estimators | Ensures training-only scaling and reproducible evaluation |
| Lundberg & Lee (2017), *NeurIPS* (`10.48550/arXiv.1705.07874`) | SHAP | Shapley additive feature attribution | Motivates exact linear Shapley attribution while documenting `shap` dependency status |
| Liu, Ting & Zhou (2008), *IEEE ICDM* (`10.1109/ICDM.2008.17`) | Isolation Forest | Tree-based unsupervised anomaly/novelty scoring | Implemented for OOD detection and benchmarked vs. vectorized Mahalanobis distance |
| Brier (1950), *MWR*; Guo et al. (2017), *ICML* (`10.48550/arXiv.1706.04599`) | Probability calibration | Proper scoring rules and ECE reliability diagnostics | Guides calibration audit and prevents overconfident claims on 3 validation positives |
| Paszke et al. (2019), *NeurIPS* (`10.48550/arXiv.1912.01703`) | PyTorch | Tensor execution and `torch.export` serialization | Provides FP32 and `torch.int8` packed edge export artifacts |

**Research Gap:** Existing studies rarely enforce identical paired populations across modalities, chronological leakage prevention, sensor-dropout abstention checks, and CPU-benchmarked offline edge packaging together in one reproducible codebase.

---

## CHAPTER 3 — SYSTEM REQUIREMENTS AND ARCHITECTURE

IRON consolidates two operating modes into one downstream architecture (`fig01_system_architecture.png`):
- **Mode A (Recorded-Data Replay):** Reads validated paired telemetry sequentially via `PairedRecordingStreamSource` -> `ReplayController` -> `StreamProcessor` -> `RuntimeInferenceEngine` -> `TemporalPredictionSmoother` -> `AlarmManager` -> `MonitoringDatabase` (SQLite WAL).
- **Mode B (Hardware / Bench Test-Signal Mode):** Accepts CRC-16/CCITT-verified ESP32 packets via `ESP32HardwareSource`, validates calibration (`CalibrationValidator`) and schema compatibility (`ModelHardwareCompatibilityGuard`), logs `hardware_measurements` (SQLite Schema v2), and evaluates separate hardware health rules (`SENSOR_DISCONNECTED`, `COMMUNICATION_LOST`, etc.).

---

## CHAPTER 4 — DATASET AND METHODOLOGY

> [!NOTE]
> The primary dataset consists of low-rate monitored telemetry (`15`-minute median interval, `1`-minute bursts, and `>24h` gaps), **not** high-resolution electrical waveforms. FFT/STFT/wavelet waveform transforms were deliberately avoided.

### Five-File Audit (`data/raw/distributed_transformer_monitoring/`)
- `CurrentVoltage.csv`: `19,352` rows, `11` cols (`VL1..3`, `IL1..3`, `VL12/23/31`, `INUT`), `437` dup timestamps.
- `Overview.csv`: `20,316` rows, `8` cols (`OTI`, `WTI`, `ATI`, `OLI`, `OTI_A`, `OTI_T`, `MOG_A`), `940` dup timestamps.
- `Power.csv`: `19,309` rows, `10` cols (`WL1..3`, `VAL1..3`, `RVAL1..3`), `438` dup timestamps.
- `PowerFactor.csv`: `19,308` rows, `16` cols (`PFL1..3`, `Avg_PF`, `Sum_PF`, `FRQ`, `THDVL1..3`, `THDIL1..3`, `MDIL1..3`), `431` dup timestamps.
- `TotalPower.csv`: `19,248` rows, `9` cols (`KWH`, `KWH_I`, `KVARH`, `KW`, `KVA`, `KVAR`, `MPD`, `MKVAD`), `406` dup timestamps.

### Paired Population, Leakage Exclusion & Chronological Splits
- Exact all-five intersection: `18,324` minute timestamps -> `17,647` quality-eligible rows after excluding `677` conflicting duplicate-minute rows (`fig02_split_and_class_distribution.png`).
- Target: `recorded_oti_alarm_or_trip = (OTI_A > 0) OR (OTI_T > 0)` (`56` positives total; negative = no recorded alarm/trip, not verified physical health).
- Excluded leakage/proxy columns: `Overview:OTI_A`, `Overview:OTI_T`, `Overview:OTI` (threshold proxy), `Overview:MOG_A` (unconfirmed alarm semantics).
- Chronological splits:
  - **Train** (`2019-06-27`–`2019-07-15`): `869` rows (`23` positives, `846` negatives)
  - **Validation** (`2019-07-16`–`2019-08-15`): `2,216` rows (`3` positives, `2,213` negatives)
  - **Test** (`2019-08-16`–`2020-04-14`): `14,562` rows (`30` positives, `14,532` negatives)

---

## CHAPTER 5 — MACHINE-LEARNING DEVELOPMENT & MULTIMODAL FUSION

Deep learning (`1D CNN`, `GRU`, `CNN-GRU`) and future-risk forecasting were rejected in Phase 3 due to tabular low-rate structure, `23` training positives, `3` validation positives, and absence of validated future labels. Five fixed classical configurations (`seed=42`, training-only `StandardScaler`) were trained and evaluated on the identical paired test population (`n=14,562`, `30` positives):

### Table 5.1 — Principal Test Comparison (Best & Reference Families, Descriptive)

| Model Family | Electrical Test Macro-F1 / Bal. Acc. | Thermal Test Macro-F1 / Bal. Acc. | Multimodal Test Macro-F1 / Bal. Acc. | Fusion Macro-F1 Delta | Best Individual Size / Latency | Multimodal Size / Latency |
|---|---:|---:|---:|---:|---:|---:|
| `linear_svm` | `0.4995` / `0.5000` | **`0.9037` / `0.8500`** (`TP=21, FP=1`) | `0.4995` / `0.5000` | **`-0.4042`** | `22,582 B` / `0.828 ms` | `35,446 B` / `1.035 ms` |
| `logistic_regression` | `0.4995` / `0.5000` | **`0.8402` / `0.7666`** (`TP=16, FP=1`) | `0.4995` / `0.5000` | **`-0.3407`** | `1,738 B` / `0.784 ms` | `3,850 B` / `1.062 ms` |
| `random_forest` | `0.4995` / `0.5000` | `0.5601` / `0.5333` (`TP=2, FP=1`) | `0.4995` / `0.5000` | `-0.0606` | `517,641 B` / `56.32 ms` | `816,777 B` / `57.47 ms` |
| `hist_gradient_boosting` | `0.4995` / `0.5000` | `0.5601` / `0.5333` (`TP=2, FP=1`) | `0.4995` / `0.5000` | `-0.0606` | `68,992 B` / `3.62 ms` | `143,040 B` / `4.11 ms` |
| `dummy_most_frequent` | `0.4995` / `0.5000` | `0.4995` / `0.5000` | `0.4995` / `0.5000` | `0.0000` | `1,608 B` / `0.029 ms` | `1,656 B` / `0.030 ms` |

**Model Selection Outcome:** `models/selected/` remains intentionally empty (`3` validation positives are insufficient for winner selection). `thermal_only__logistic_regression__seed42` (`predict_proba` supported, `1,738 B`) serves as the fixed compact reference.

---

## CHAPTER 6 — EXPLAINABILITY AND RELIABILITY (VALIDATION SPLIT ONLY, `test_labels_used = false`)

- **Global & Exact Linear Shapley:** In `thermal_only__logistic_regression__seed42`, `Overview:OLI` (`coef=-2.0567`, permutation loss `0.0513`) and `Overview:ATI` (`coef=-1.3042`, permutation loss `0.0450`) drive predictions; `Overview:WTI` is binary `{0,1}` and constant `0.0` throughout train and validation (only activating in test). In `multimodal__logistic_regression__seed42`, `84` pairs exhibit `|Spearman rho| >= 0.90` across `8` collinearity clusters, and high-magnitude electrical/cumulative SHAP terms (`MDIL1` `3.756`, `THDIL1` `3.015`, `KWH` `1.746`) force negative margins (`-20` to `-48`).
- **Robustness & Missing Data:** Gaussian `0.50 SD` noise raises `thermal_only` LR validation FPR from `11.88%` to `14.96%` (Macro-F1 `0.4796 -> 0.4685`). Critically, silent median imputation during total thermal sensor loss caused **`100.0%` false-positive predictions (`Macro-F1 = 0.0014`)**, proving explicit `NaN` abstention (`INCOMPLETE_INPUT`) is essential.
- **Calibration, Uncertainty, Shift & OOD:** Validation uncalibrated Brier = `0.0800`, ECE = `0.1746`; post-hoc calibration was blocked (`not_fitted_insufficient_class_support`, `3 < 10`). Mean predictive entropy separated correct (`0.2637 nats`) from incorrect (`0.6236 nats`) validation predictions. `TotalPower:KWH` (`PSI = 13.22, KS = 1.0`) and `TotalPower:KW` (`11.94 -> 68.60`, `PSI = 10.82`) shifted sharply between train and validation, causing `IsolationForest` to flag `46.71%` thermal and `100.0%` multimodal validation rows as OOD—including all `3` positive validation events (proving OOD != fault).

---

## CHAPTER 7 — MONITORING, REPLAY, EDGE DEPLOYMENT & HARDWARE READINESS

- **Phase 5 Replay Execution:** Across `4` scenarios (`115` records), the sequential controller scheduled `115` windows, generated `112` valid predictions, rejected `3` conflicting-duplicate windows, and persisted `28` traceable alerts in `data/monitoring.db` (`inference ~1.8 ms`, `IsolationForest ~120 ms`, `SQLite ~51.5 ms`).
- **Phase 6 Edge Export & Optimization (Workstation CPU, `batch=1`):**
  - `numpy_fp32` (`2,516 B`): **`0.071 ms`** warm median (`p95 = 0.107 ms`), `1.000` agreement (`max_abs_error = 6.06e-7`), **~23.8× faster** than `sklearn_joblib` (`1.688 ms`).
  - `numpy_int8` (`1,697 B`): `0.075 ms` warm median (`p95 = 0.156 ms`), `1.000` agreement (`max_abs_error = 0.00167`).
  - Preprocessing `PrecomputedStandardizer`: `0.688 ms -> 0.0079 ms` (`0.0` scaled diff). Vectorized Mahalanobis OOD: `41.63 ms -> 0.397 ms`.
  - ONNX export (`skl2onnx`/`onnx`/`onnxruntime`) is implemented and guarded as `unavailable_dependency` on the workstation; Raspberry Pi 5 deployment scripts reside in `deployment/raspberry_pi/`.
- **Phase 7 Hardware Integration Status:** Modular PlatformIO ESP32 firmware (`firmware/esp32/`), CRC-16/CCITT packet decoding, `SerialPacketReceiver`, `CalibrationValidator`, and `ModelHardwareCompatibilityGuard` (`INCOMPATIBLE_INPUT_DOMAIN` on unmapped bench sensors) are implemented and verified with `synthetic_test` frames; physical hardware tests remain pending devices.

---

## CHAPTER 8 — RESULTS AND DISCUSSION (RESEARCH QUESTIONS ANSWERED)

1. **Did multimodal fusion improve classification?** **No** ($H_0$ supported): naive concatenation degraded Macro-F1 across all non-dummy models (`-0.4042` Linear SVM, `-0.3407` Logistic Regression, `-0.0606` RF/HistGB).
2. **Which individual modality performed better?** **`thermal_only`** (`0.9037` Linear SVM, `0.8402` Logistic Regression) outperformed `electrical_only` (`0.4995`).
3. **Which classes benefited / remained difficult?** Positive `OTI_A`/`OTI_T` detection succeeded only with `thermal_only` linear models (`21/30` and `16/30` test TP, `1` FP); electrical-only and multimodal models predicted `0` test positives despite high ROC-AUC (`0.952–0.995`), because `23` training positives + `42` shifted electrical features destabilized decision thresholds.
4. **Did fusion introduce computational cost?** Yes (`+12.8 KB` to `+299 KB` size, `+0.21` to `+1.14 ms` latency) with zero accuracy benefit.
5. **Most suitable edge model:** `thermal_only__logistic_regression__seed42` exported to `numpy_fp32` (`2,516 B`, `0.071 ms` workstation CPU latency, probabilistic score support).

---

## CHAPTER 9 — CONCLUSION AND FUTURE WORK

IRON delivers a scientifically honest, reproducible, offline-capable Edge-AI transformer-monitoring prototype. Future work requires: (1) executing `deployment/raspberry_pi/` and `firmware/esp32/` benchmarks on physical Raspberry Pi 5 and ESP32 hardware under isolated low-voltage bench supervision; (2) removing monotonic cumulative counters (`KWH`/`KVARH`) and evaluating late/hierarchical fusion on larger multi-transformer labeled datasets; and (3) collecting `real_hardware` labeled bench recordings for dedicated domain-specific model training.

---

## APPENDICES

- **Appendix A — Risk Register:** Sparse positives (`23` train / `3` val), covariate load/kWh drift, silent median imputation hazard, unconfirmed source units, pending physical hardware/ONNX packages.
- **Appendix B — API Endpoints:** Phase 5 Replay API (`16` routes in `src/api/monitoring_api.py`) and Phase 6 Edge Service (`9` routes in `src/deployment/edge_service.py`).
- **Appendix C — Verification:** `python -m pytest -v` (`41 passed, 0 failed`), `compileall` exit `0`.
