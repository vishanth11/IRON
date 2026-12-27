# Technical Viva Questions & Answers (64 Questions, Categories A–H)

> All answers strictly match the verified IRON implementation, observed metrics, and documented limitations.

---

## A. Transformer Engineering (Questions 1–8)
1. **Why are power transformers critical to monitor?**  
   They are high-value grid assets whose thermal and dielectric degradation accelerates under sustained overload, harmonic distortion, or cooling failure (IEEE Std C57.91-2011).
2. **What causes transformer overheating?**  
   Excessive load current ($I^2R$ copper losses), stray flux/harmonic heating, high ambient temperature, or degraded oil circulation/oil level.
3. **What are OTI, WTI, ATI, and OLI?**  
   Oil Temperature Indicator (`OTI`), Winding Temperature Indicator (`WTI`), Ambient Temperature Indicator (`ATI`), and Oil-Level Indicator (`OLI`). In the Kaggle source, `WTI` is strictly binary `{0, 1}`, and physical units for `ATI`/`OLI`/`OTI` are undocumented.
4. **What is a transformer alarm vs. a trip?**  
   `OTI_A` is an oil-temperature-indicator alarm; `OTI_T` is its trip signal. Together they form our binary target `recorded_oti_alarm_or_trip`.
5. **What is the difference between abnormal operation and a confirmed fault?**  
   An active `OTI_A`/`OTI_T` indicator records an alarm/trip state in telemetry—it does not establish a physical internal insulation fault, nor does the absence of an alarm prove physical health.
6. **Why investigate electrical and thermal measurements together?**  
   Electrical loading drives thermal rise (IEEE Std C57.91), so combining them could theoretically disambiguate load-induced heating from cooling/oil anomalies—which we tested experimentally.
7. **Does IRON predict remaining useful life (RUL)?**  
   No. The dataset lacks run-to-failure trajectories and validated future-horizon labels; future-risk estimation is explicitly disabled.
8. **Why is IRON not a certified transformer protection relay?**  
   Protection relays require deterministic millisecond hardware tripping and IEC/IEEE certification. IRON is an offline advisory research prototype that never controls electrical switchgear.

## B. Dataset and Signal Processing (Questions 9–16)
9. **Why was the Kaggle *Distributed Transformer Monitoring* dataset selected?**  
   It is a public five-file telemetry dataset containing phase electrical, power, power-factor/THD, and oil/winding/ambient indicator columns over June 2019–April 2020.
10. **What are the five CSV files?**  
    `CurrentVoltage.csv` (19,352 rows), `Overview.csv` (20,316), `Power.csv` (19,309), `PowerFactor.csv` (19,308), and `TotalPower.csv` (19,248).
11. **How were timestamps aligned across the five files?**  
    Repeated minute records per file were collapsed (mean for numeric telemetry, max for binary indicators) with conflict flags, then exact all-five minute intersection yielded `18,324` paired rows (`17,647` conflict-free eligible rows).
12. **What was the observed sampling interval?**  
    Median `15.0` minutes, matching the source card's approximate note, but containing `1`-minute bursts, duplicate timestamps, and gaps exceeding `24` hours.
13. **Why is this not a raw waveform dataset?**  
    Telemetry arrives at ~15-minute intervals rather than kHz instantaneous samples, so FFT/STFT/wavelet waveform claims were deliberately excluded.
14. **How were missing and conflicting values handled?**  
    The `17,647` eligible paired rows have zero NaNs; `677` conflicting duplicate-minute rows were excluded from training/evaluation via `quality_eligible` and rejected at replay runtime (`INCOMPLETE_INPUT`).
15. **What is target-label leakage and how was it prevented?**  
    Including `OTI_A`, `OTI_T`, `OTI` (threshold proxy), or `MOG_A` in predictors would leak the `OTI_A OR OTI_T` target; `src/dataset/leakage_audit.py` enforces their exclusion.
16. **Are transformer IDs or session IDs present?**  
    No. The dataset represents a single time-indexed monitoring source, so chronological date splitting was used rather than group splitting.

## C. Machine Learning (Questions 17–24)
17. **Why use Logistic Regression and Linear SVM?**  
    They provide interpretable, low-memory (`1.7–22.6 KB`) linear baselines with class weighting suitable for `23` positive training rows.
18. **Why use Random Forest and HistGradientBoosting?**  
    To test nonlinear tabular decision boundaries under identical training-only splits and class balancing.
19. **Why were 1D CNN, GRU, and CNN-GRU not trained on the primary dataset?**  
    Phase 3 readiness showed the source is low-rate tabular telemetry with only `23` training positives and `3` validation positives—insufficient to justify deep sequence networks.
20. **What is multimodal fusion and how was it evaluated fairly?**  
    Concatenating `42` electrical features + `3` thermal indicators (`45` total) on the exact same `sample_id`s, chronological splits, and target definitions as single modalities.
21. **Did multimodal fusion improve classification?**  
    **No ($H_0$ supported).** On the test split (`n=14,562`, `30` positives), `thermal_only` achieved `0.9037` Macro-F1 (`linear_svm`) and `0.8402` (`logistic_regression`), whereas `multimodal` dropped to `0.4995` (`0` TP).
22. **Why did thermal-only outperform electrical-only and multimodal?**  
    Adding `42` collinear electrical features (`84` pairs `|rho| >= 0.90`) and strong covariate shift (`TotalPower:KWH` PSI `13.22`, `KW` 5.7× higher in validation) overwhelmed the `3` thermal indicators given only `23` positive training rows.
23. **Why was no formal winner saved in `models/selected/`?**  
    Because validation contains only `3` positive observations across `2` days, making validation-based winner or threshold selection statistically unreliable.
24. **Which model was used as the Phase 4–6 reference?**  
    `thermal_only__logistic_regression__seed42` (`1,738 B`, `predict_proba` supported, `0.8402` test Macro-F1, `0.784 ms` sklearn latency, `0.071 ms` `numpy_fp32` latency).

## D. Explainable and Trustworthy AI (Questions 25–32)
25. **What is SHAP and how was it handled without the `shap` package?**  
    SHAP quantifies additive feature contributions relative to a background distribution (Lundberg & Lee, 2017). Since `shap` is not installed, we computed exact interventional Linear Shapley analytically for linear models and flagged tree SHAP as `unavailable_dependency`.
26. **What is permutation importance?**  
    Shuffling a feature across validation rows and measuring Macro-F1 loss: `Overview:OLI` (`0.0513`) and `Overview:ATI` (`0.0450`) dominated `thermal_only` LR, while `WTI` scored `0.0`.
27. **What is model calibration and why was it skipped?**  
    Aligning predicted probabilities to empirical event frequencies (ECE, Brier score). Post-hoc Platt/Isotonic calibration was blocked (`not_fitted_insufficient_class_support`) because `3` validation positives (`< 10`) would overfit.
28. **What is predictive uncertainty?**  
    Shannon entropy $H(p)$ (plus bootstrap ensemble disagreement). On `thermal_only` LR, mean entropy was higher on validation errors (`0.6236 nats`) than correct rows (`0.2637 nats`).
29. **What is OOD detection and how did it behave?**  
    Detecting inputs outside the training covariate distribution (`IsolationForest`, Mahalanobis). `IsolationForest` flagged `46.71%` thermal and `100%` multimodal validation rows due to load/kWh shift—including all `3` positive validation events, proving OOD != fault.
30. **What happened during silent median imputation on sensor dropout?**  
    Replacing all thermal channels with training medians caused `thermal_only` models to emit **`100.0%` false alarms (`Macro-F1 = 0.0014`)**.
31. **What is prediction abstention?**  
    Explicitly withholding predictions (`INCOMPLETE_INPUT`, `SENSOR_DATA_STALE`, `INSUFFICIENT_HISTORY`) rather than scoring corrupted/missing inputs.
32. **Do scikit-learn tree models handle NaNs silently?**  
    Yes (`RandomForest` and `HistGradientBoosting` in sklearn `1.10.0` score `NaN` rows without error), so an explicit external input validator is mandatory.

## E. Edge AI (Questions 33–40)
33. **Why use local edge inference?**  
    Zero internet dependency, deterministic sub-millisecond inference latency, local SQLite logging, and resilience to WAN outages.
34. **What is ONNX and what is its status here?**  
    Open Neural Network Exchange for portable runtime execution. Export/runtime modules are implemented and guarded, but marked `unavailable_dependency` on this host because `onnx`/`onnxruntime`/`skl2onnx` are absent.
35. **What is quantization and what variants were exported?**  
    Reducing weight precision from FP32 to INT8 (`numpy_int8`, `1,697 B`, and PyTorch `torch.int8` packed `model_int8.pt2`).
36. **Did INT8 beat FP32 in latency?**  
    No: `numpy_int8` took `0.075 ms` vs. `numpy_fp32` `0.071 ms` on dev CPU because dequantizing 3 weights adds overhead—confirming we must measure rather than assume INT8 speedups.
37. **How was numerical consistency verified?**  
    All 5 backends (`sklearn_joblib`, `numpy_fp32`, `numpy_int8`, `torchscript_fp32`, `torchscript_int8_dynamic`) achieved `1.0000` validation prediction agreement (`max_abs_error` `6.06e-7` FP32, `0.00167` INT8), catching and fixing a 2× softmax logit bug during testing.
38. **How is inference latency measured properly?**  
    Excluding model loading and warmup, using 300 warmed single-row repeats (`warm_median_ms` and `warm_p95_ms`).
39. **Why is Raspberry Pi 5 suitable vs. ESP32?**  
    Raspberry Pi 5 runs 64-bit Linux, Python, SQLite, and local APIs (`~0.071 ms` dev CPU model); ESP32 is a 3.3 V microcontroller dedicated solely to real-time sensor polling and CRC-16 framing.
40. **Were Raspberry Pi 5 or power measurements actually recorded?**  
    No. All benchmarks are workstation CPU measurements; Pi 5 execution and physical power/energy remain explicitly pending hardware.

## F. System Engineering (Questions 41–48)
41. **Explain the dual-mode architecture.**  
    Both `PairedRecordingStreamSource` (replay) and `ESP32HardwareSource` (hardware/test) emit `MeasurementEvent` objects into shared validation, buffering, inference, smoothing, alerting, and SQLite persistence.
42. **How does recorded-data replay preserve time?**  
    It separates `source_timestamp` (verbatim from `DeviceTimeStamp`) from `processing_timestamp` (UTC wall clock) and accelerates display pacing without altering source intervals or fabricating rows across gaps.
43. **How are duplicate sessions/predictions prevented on Streamlit reruns?**  
    One authoritative `ReplayController` (`get_shared_controller()`) protected by `threading.RLock`; `step_backward` rewinds active session SQLite rows cleanly via `clear_session_artifacts`.
44. **How does temporal smoothing work?**  
    `TemporalPredictionSmoother` (`consecutive_abnormal` persistence=2, `rolling_majority`, or `ema_probability`) uses past observations only while preserving raw predictions.
45. **How are alerts structured and deduplicated?**  
    `AlarmManager` loads `configs/alarm_rules.yaml` with provenance tags (`source_documented`, `user_configured`, `demonstration_only`), enforces per-rule `RuleTracker` hysteresis/cooldown, and supports acknowledge/resolve/recover lifecycles.
46. **How is data persisted in SQLite?**  
    Schema v2 in `src/monitoring/database.py` (WAL mode, atomic `record_step_batch`) stores 8 tables (`replay_sessions`, `predictions`, `alerts`, `sensor_events`, `system_events`, `replay_snapshots`, `hardware_measurements`, `hardware_health_events`), with retention pruning that never deletes alerts.
47. **What happens when internet connectivity is lost?**  
    `test_offline_edge_service_api_and_sqlite` verified full local HTTP inference, health checks, and SQLite persistence while non-loopback network access was blocked.
48. **How does the system recover after restart?**  
    Persisted sessions, predictions, and alerts remain intact in `data/monitoring.db` and are reloaded on startup (`test_end_to_end_replay_restart_and_persistence`).

## G. Research Contribution and Limitations (Questions 49–56)
49. **What is the primary research contribution?**  
    A scientifically honest, leakage-audited evaluation showing why naive electrical–thermal fusion degrades under sparse positives and covariate shift, paired with a sensor-dropout-safe, edge-optimized replay monitoring system.
50. **What was actually measured vs. simulated/pending?**  
    Measured: 5-CSV audits, 15 Phase 3 models, Phase 4 XAI/stress/OOD/shift, Phase 5 replay scenarios (`115` rows), Phase 6 workstation CPU benchmarks (`0.071 ms`), and `41` pytest suites. Simulated/pending: `synthetic_test` ESP32 frames, uncompiled firmware, physical Pi 5 / ESP32 / power measurements.
51. **What are the largest dataset limitations?**  
    Single monitoring source, only `56` positive events (`23` train / `3` val / `30` test), unconfirmed units, binary constant `WTI` in train/val, and cumulative `KWH` drift.
52. **How would you improve generalization?**  
    Collect multi-transformer labeled datasets, drop monotonic cumulative counters (`KWH`/`KVARH`), use delta/rate-of-change load features, and test hierarchical/late fusion.
53. **Why did Phase 5 postprocessing take ~120 ms before Phase 6 optimization?**  
    Single-row `IsolationForest(200)` tree traversal took `~41.6–120 ms`; replacing it with vectorized Mahalanobis OOD dropped OOD latency to `0.397 ms`.
54. **What prevents feeding bench hardware data into the Kaggle model?**  
    `ModelHardwareCompatibilityGuard` (`INCOMPATIBLE_INPUT_DOMAIN`) blocks unmapped bench sensors (`voltage_v`, `current_a`, `surface_temp_c`, `ambient_temp_c`) from entering the `WTI`/`ATI`/`OLI` classifier.
55. **How is hardware connectivity distinguished from accuracy?**  
    `DeviceHealthMonitor` and `CalibrationValidator` track `connected` separately from `calibration_status = "uncalibrated"` and `SENSOR_UNCALIBRATED` alerts.
56. **Why is electrical safety emphasized in Phase 7?**  
    High-voltage mains cannot touch microcontroller pins; only galvanically isolated, fused, current-limited low-voltage setups under supervision are permitted.

## H. Advanced Questions (Questions 57–64)
57. **Why does random row splitting inflate metrics on time-series telemetry?**  
    Adjacent 15-minute samples are strongly autocorrelated, allowing a model to memorize temporal neighbors across train/test boundaries.
58. **Why wasn't a parametric t-test or independent bootstrap used on validation?**  
    Adjacent minutes are non-independent; we used calendar-day block bootstrap and explicitly flagged `2` positive blocks as `descriptive_only_insufficient_positive_blocks`.
59. **How do correlated features distort feature attribution?**  
    With `84` pairs `|rho| >= 0.90`, individual permutation splits credit across redundant channels; `grouped_permutation_importance` permutes correlated clusters and modalities jointly.
60. **What caused the `0.149` probability mismatch fixed in Phase 6?**  
    Mapping binary `LogisticRegression` margin $\eta$ to 2-logit softmax `[-eta, +eta]` computed $\sigma(2\eta)$; fixing logits to `[0, +eta]` restored exact `6.06e-7` equivalence.
61. **Why did `total_thermal` median imputation produce 100% false positives?**  
    Under `class_weight="balanced"`, evaluating `StandardScaler` + `LogisticRegression` at training medians yields a positive decision margin (`+` score) on every row.
62. **How would you extend IRON to high-resolution waveform analysis?**  
    Use the separate Figshare oscillogram dataset (`DOI: 10.6084/m9.figshare.28465427`) or an external high-speed DMA ADC on dedicated hardware—never mixing it with 15-minute Kaggle thermal records.
63. **How are model rollbacks handled in edge deployment?**  
    `models/exported/deployment_manifest.json` tracks `active_model_version`, `previous_working_version`, and SHA-256 hashes verified before loading.
64. **What is required before moving from Phase 8 to live field pilot?**  
    Physical Pi 5 + ESP32 bench validation (`HW_VAL_01`–`05`), reference sensor calibration, `real_hardware` labeled training data, and formal safety sign-off.
