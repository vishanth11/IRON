# Phase 4 Readiness Audit

**Audit Date:** 2026-12-27  
**Status:** READY FOR VALIDATION-ONLY EXPLAINABILITY, CONTROLLED STRESS TESTING, CALIBRATION DIAGNOSTICS, SHIFT/OOD ANALYSIS, AND RELIABILITY INTERFACE DEVELOPMENT (WITH EXPLICIT SMALL-POSITIVE AND SINGLE-SOURCE LIMITATIONS)

---

## 1. Phase 3 Artifacts Located and Verified

| Artifact | Location | Verified State |
|---|---|---|
| Experiment registry | `reports/experiments/experiment_registry.csv` | 15 completed fixed-configuration runs (5 model families x 3 modalities) |
| Model checkpoints | `models/checkpoints/*.joblib` | All 15 serialized scikit-learn checkpoints present and loadable |
| Selected model | `models/selected/` | **Empty** — no Phase 3 winner selected (`selection_status`: `not_selected_validation_contains_only_three_positive_examples`) |
| Model metadata | `models/metadata/*.json` | 15 JSON metadata files with train/val/test sample IDs, feature lists, configs, and metrics |
| Feature mappings | `configs/dataset_mapping.yaml`, `reports/paired_population_manifest.json` | 42 electrical features + 3 thermal/condition features (`Overview:WTI`, `Overview:ATI`, `Overview:OLI`) |
| Target definition | `reports/data_leakage_audit.json`, `reports/paired_population_manifest.json` | `recorded_oti_alarm_or_trip = OTI_A OR OTI_T > 0`; negative = no recorded OTI alarm/trip (not verified normal) |
| Training config & metadata | `reports/experiments/experiment_metadata.json` | Seed 42, fixed configs, environment specs recorded |
| Validation & test metrics | `reports/experiments/model_comparison.csv`, `final_test_metrics.json` | All 15 runs scored on identical validation (`n=2,216`) and test (`n=14,562`) IDs |
| Modality comparison | `reports/experiments/fusion_comparison.csv` | Paired deltas across all 5 model families |
| Confusion matrices & importance | `reports/experiments/figures/confusion_*_logistic_regression.png`, `importance_*.csv` | Present for Phase 3 baseline artifacts |
| Training history & predictions | `reports/experiments/training_history.csv`, `predictions.csv` | Present (note: `reports/experiments/*.md` markdown summaries were missing and generated from saved CSV/JSON outputs without retraining) |

---

## 2. Ten-Point Verification Checklist

1. **Which models were actually trained:**  
   15 classical models across 3 modalities (`electrical_only`, `thermal_only`, `multimodal`) and 5 families (`dummy_most_frequent`, `logistic_regression`, `random_forest`, `hist_gradient_boosting`, `linear_svm`), all with `seed=42`. Deep-learning sequence models (`1D CNN`, `GRU`, `CNN-GRU`) were not trained because Phase 3 readiness established the dataset is low-rate minute-stamped tabular telemetry with only 23 positive training examples and 3 positive validation examples.

2. **Which models passed evaluation:**  
   All 15 checkpoints completed evaluation without NaNs or split overlap. However, on the untouched test set:
   - All `electrical_only` and `multimodal` models predicted **0 positive instances** (Test Macro-F1 = `0.4995`, Balanced Accuracy = `0.5000`), despite `logistic_regression` and `linear_svm` achieving high ranking ROC-AUC (`0.9520`–`0.9949`).
   - Only `thermal_only` models detected positive test cases (`linear_svm`: Macro-F1 `0.9037`, Bal. Acc. `0.8500`, TP=21, FN=9, FP=1; `logistic_regression`: Macro-F1 `0.8402`, Bal. Acc. `0.7666`, TP=16, FN=14, FP=1; `random_forest` & `hist_gradient_boosting`: Macro-F1 `0.5601`, TP=2, FN=28, FP=1).

3. **Which model was selected:**  
   **None.** `models/selected/` is intentionally empty (`selection_status: "not_selected_validation_contains_only_three_positive_examples"`). Because validation contains only 3 positive rows, Phase 3 declined to crown a "winner". For Phase 4, **no checkpoint is overwritten or promoted via test metrics**. Instead:
   - **`thermal_only__logistic_regression__seed42`** serves as the predeclared compact linear **reference model** (produces `predict_proba`, 1,738 bytes, 0.78 ms median latency).
   - **`electrical_only__logistic_regression__seed42`** and **`multimodal__logistic_regression__seed42`** serve as modality comparison references alongside tree/boosting/SVM checkpoints (`random_forest`, `hist_gradient_boosting`, `linear_svm`) so Phase 4 compares reliability across all three modalities.

4. **Which modality produced the strongest results:**  
   On the identical paired test population (`n=14,562`, 30 positives), **`thermal_only`** produced the strongest classification performance (`linear_svm` Macro-F1 `0.9037`; `logistic_regression` Macro-F1 `0.8402`), whereas naive feature-concatenation **`multimodal`** fusion degraded Macro-F1 (`-0.4042` for `linear_svm`, `-0.3407` for `logistic_regression`) because 42 electrical features overwhelmed the 3 thermal/condition features under small-positive training (`n_pos=23`).

5. **What the final target labels represent:**  
   Binary retrospective monitoring indicator: `1 = recorded_oti_alarm_or_trip` (`Overview:OTI_A > 0` or `Overview:OTI_T > 0` within that minute), `0 = no_recorded_oti_alarm_or_trip`. Absence of an alarm does **not** prove verified physical normal operation, and retrospective detection does **not** establish future fault prediction.

6. **Which features are available:**  
   - **Electrical (`42` features):** 10 from `CurrentVoltage.csv` (`VL1, VL2, VL3, IL1, IL2, IL3, VL12, VL23, VL31, INUT`), 9 from `Power.csv` (`WL1..3, VAL1..3, RVAL1..3`), 15 from `PowerFactor.csv` (`PFL1..3, Avg_PF, Sum_PF, FRQ, THDVL1..3, THDIL1..3, MDIL1..3`), 8 from `TotalPower.csv` (`KWH, KWH_I, KVARH, KW, KVA, KVAR, MPD, MKVAD`). Physical units remain undocumented in source metadata.
   - **Thermal / Condition (`3` features):** `Overview:WTI` (strictly binary `{0.0, 1.0}` indicator in this dataset — **must NOT receive continuous Gaussian noise or linear bias drift**), `Overview:ATI` (numeric indicator, range `0.0–44.0`, unit unconfirmed), and `Overview:OLI` (numeric indicator, range `38.0–100.0`, unit unconfirmed).
   - **Excluded due to leakage/unconfirmed semantics:** `Overview:OTI_A`, `Overview:OTI_T` (target components), `Overview:OTI` (direct threshold proxy), `Overview:MOG_A` (alarm semantics unconfirmed).

7. **Whether the model produces probability outputs:**  
   - `dummy_most_frequent`, `logistic_regression`, `random_forest`, and `hist_gradient_boosting` expose `predict_proba` (uncalibrated model scores, **not** proven calibrated probabilities).
   - `linear_svm` (`SVC(kernel='linear')` without `probability=True`) exposes `decision_function` only and does **not** produce probability outputs.

8. **Whether the validation split supports robustness testing:**  
   **Partially.** Validation contains `2,216` complete rows (`0` missing values) spanning `27` calendar days (`2019-07-16` to `2019-08-15`), which supports **prediction consistency**, **false-positive stability**, **noise/drift/dropout perturbation**, **OOD scoring**, and **covariate shift** analysis. However, because validation contains only **`3` positive rows across `2` calendar days (`2019-07-16`: 2, `2019-08-09`: 1)**, validation positive recall and Macro-F1 can change discretely in steps of `1/3` (`33.3%`), and probability calibration (Platt/Isotonic) cannot be reliably fitted on 3 positives.

9. **Whether enough independent temporal groups exist for statistical analysis:**  
   **No.** There is only **1 monitoring source** (no transformer IDs or session IDs). Within validation, positive events occur on only **2 distinct days** (`2` in train, `2` in validation). Therefore, block-bootstrap confidence intervals across calendar days are descriptive diagnostics only and **cannot support formal statistical significance testing** for positive-class metrics.

10. **Whether the final test set has already been used:**  
    **Yes, once in Phase 3** (`reports/experiments/final_test_metrics.json`, `test_used_for_selection: false`). All Phase 4 explainability, robustness, calibration, uncertainty, OOD, and abstention analyses operate strictly on **training and validation splits (`test_labels_used = false`)**, leaving the Phase 3 test set untouched and never altering model selection based on test outputs. (Covariate-only feature shift between `train` and `test` inputs can be inspected strictly without accessing `test` labels if explicitly labeled as unlabeled input drift.)
