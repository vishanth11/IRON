# Phase 4 OOD Detection, Statistical Reliability & Abstention Policy Report

**Evaluation Population:** Validation split (`n = 2,216`, `3` positives across `2` calendar days out of `27` validation days; `test_labels_used = false`).  
**Artifacts:** `reports/phase4/ood_detection/summary.json`, `reports/phase4/statistical_analysis/temporal_block_bootstrap_summary.json`, `abstention_policy_tradeoffs.json`, `validation_reliability_summary.json`.

---

## 1. Out-of-Distribution (OOD) Detection Results

Two train-fitted detectors (`IsolationForest` and regularized standardized `Mahalanobis` at the `99th` training percentile) were evaluated without using test labels:

| Feature Space & Detector | Val Flagged Count | Val Flagged Rate | Controlled 2.0-SD Stress Flagged Rate |
|---|---:|---:|---:|
| Thermal (`3` features) — `IsolationForest` | `1,035 / 2,216` | `46.71%` | `86.46%` |
| Thermal (`3` features) — `Mahalanobis (p99=3.42)` | `270 / 2,216` | `12.18%` | `40.75%` |
| Multimodal (`45` features) — `IsolationForest` | `2,216 / 2,216` | **`100.00%`** | — |
| Multimodal (`45` features) — `Mahalanobis (p99=15.45)` | `2,182 / 2,216` | **`98.47%`** | — |

*Critical Research Finding:*
- Multimodal OOD detectors flag `98.5%–100.0%` of validation rows as unfamiliar primarily because of cumulative energy counters (`KWH`, `KVARH`) and operating-load regime shift (`KW`).
- Even on the 3-feature thermal space, `IsolationForest` flags `46.71%` of validation rows — **including all `3` positive `OTI_A/OTI_T` validation events**. Therefore, an OOD flag **must not** be conflated with a fault label, nor should OOD gating blindly suppress thermal alarm indicators without domain review.

---

## 2. Temporal Block-Bootstrap Analysis (Descriptive Only)

Resampling by calendar day (`27` validation days, `500` bootstrap replicates) for `thermal_only__logistic_regression__seed42`:

- **Status:** `descriptive_only_insufficient_positive_blocks` (`2` positive blocks `< 5` minimum; **no statistical significance claimed**).
- **Macro-F1:** point `0.4796`, descriptive 95% interval `[0.4529, 0.5067]`.
- **Balanced Accuracy:** point `0.9406`, descriptive 95% interval `[0.9025, 0.9702]`.
- **Accuracy:** descriptive 95% interval `[0.8063, 0.9457]`.

---

## 3. Reliability Policy & Phase-5 Structured Inference Output

Evaluating `assess_batch_reliability` (`thermal_only__logistic_regression__seed42`, `entropy_threshold = 0.55`, `disagreement_threshold = 0.25`, `IsolationForest` OOD gate) on validation (`n = 2,216`):

| Reliability Status | Count | Share | Prediction Available? |
|---|---:|---:|---|
| `Out-of-Distribution Input` | `1,035` | `46.71%` | `False` |
| `Prediction Available` | `735` | `33.17%` | `True` |
| `Uncertainty Elevated` | `446` | `20.13%` | `True` (flagged elevated entropy/disagreement) |
| `Sensor Data Incomplete` | `0` (clean val; `100%` on `NaN` dropout) | `0.00%` | `False` |

**Tradeoff Warning (`abstention_policy_tradeoffs.json`):** Across `min_confidence in {0.50, 0.70, 0.90}` combined with `IsolationForest` OOD gating, accepted coverage (`25.8%–33.2%`) achieved `100%` selective accuracy on accepted rows **but abstained on all `3` positive validation rows** (`abstained_positives = 3`). In Phase 5 replay/alerting, `Out-of-Distribution Input` must raise an **engineering data-shift / unfamiliar-regime warning** while keeping raw alarm/threshold monitoring independent of ML abstention.

**Generated Figure:** `reports/phase4/ood_detection/ood_score_distribution.png`.
