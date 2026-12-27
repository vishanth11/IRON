# Phase 4 Explainable AI & Correlated Feature Analysis

**Evaluation Population:** Chronological `validation` split (`n = 2,216`, `3` positives, `2,213` negatives; `test_labels_used = false`).  
**Primary Reference Model:** `thermal_only__logistic_regression__seed42` (no Phase 3 winner was selected; `models/selected/` remains empty).  
**Comparison Models Audited:** `multimodal__logistic_regression__seed42`, `electrical_only__logistic_regression__seed42`, `multimodal__random_forest__seed42`.

> [!NOTE]
> All feature importances, Shapley margins, and local attributions measure **statistical model association**, not physical transformer fault causation.

---

## 1. Global Feature Importance & Coefficient Analysis

For `thermal_only__logistic_regression__seed42` (`3` thermal/condition indicators):

| Feature | Standardized Coefficient | Direction (Score Association) | Validation Permutation Macro-F1 Loss (20 repeats) | Mean \|Exact Linear SHAP\| (margin) |
|---|---:|---|---:|---:|
| `Overview:OLI` | `-2.0567` | Negative association | `0.0513 ± 0.0010` | Observed dominant |
| `Overview:ATI` | `-1.3042` | Negative association | `0.0450 ± 0.0009` | Observed secondary |
| `Overview:WTI` | `0.0000` | Constant `0.0` in train & val | `0.0000 ± 0.0000` | `0.0000` |

*Finding:* `Overview:WTI` is `0.0` across all `869` training rows and all `2,216` validation rows (the `1.0` state only appears in the later `test` chronology). Consequently, `thermal_only` models trained on June–July 2019 rely exclusively on `Overview:OLI` and `Overview:ATI`.

For `multimodal__logistic_regression__seed42` (`45` features), exact interventional Linear Shapley (`exact_linear_shapley_margin_space`, additivity error `< 1e-14`, background = `200` training rows) reveals why multimodal concatenation collapsed: high-magnitude electrical/cumulative coefficients (`PowerFactor:MDIL1` mean |SHAP| `3.756`, `THDIL1` `3.015`, `THDIL3` `2.611`, `THDVL1` `2.408`, `TotalPower:KWH` `1.746`, `KVARH` `1.722`) push log-odds sharply negative (`-20` to `-48`) under temporal load shift, overwhelming `Overview:OLI` (`2.369`) and `Overview:ATI` (`1.018`).

---

## 2. SHAP Compatibility & Limitations

- The optional third-party `shap` package is **not installed** in the active Python 3.12 environment (`reports/phase4/explainability/shap_audit.json`).
- **Linear models:** Exact interventional Shapley values in log-odds margin space were computed analytically (`phi_j = w_j * (z_j - E_bg[z_j])`) with verified zero additivity error.
- **Tree models (`RandomForestClassifier`):** Marked explicitly as `unavailable_dependency` for `shap.TreeExplainer`; native impurity importance (`multimodal_rf_native_importance.csv`) and permutation importance are reported instead without fabricating SHAP values.

---

## 3. Correlated Features & Grouped Modality Attribution

Across `train + validation` (`n = 3,085`), Spearman rank correlation across the `45` multimodal features identified **`84` feature pairs with `|rho| >= 0.90`** grouped into **`8` multi-feature collinearity clusters** (e.g., `KWH/KVARH`, `WL1..3/VAL1..3/KW/KVA`, `VL1..3`, `PFL1..3/Avg_PF`).

Because individual permutation importance splits credit across collinear features, joint row permutation (`30` repeats) was run on `multimodal__logistic_regression__seed42`:

| Feature Group | Features | Baseline Val Macro-F1 | Joint Permutation Macro-F1 Loss | Balanced Accuracy Loss | Relative Positive Share |
|---|---:|---:|---:|---:|---|
| `thermal` | 3 | `0.4992` | `-0.00026 ± 0.00014` | `-0.00051 ± 0.00028` | `Unavailable` (baseline predicts 0 TP) |
| `electrical` | 42 | `0.4992` | `-0.00028 ± 0.00010` | `-0.00055 ± 0.00019` | `Unavailable` (baseline predicts 0 TP) |

*Interpretation:* On validation, `multimodal__logistic_regression__seed42` predicts `0` true positives (`4` FPs, `3` FNs), so permuting either modality slightly reduces its `4` false positives rather than degrading positive recall.

---

## 4. Local Prediction Explanations

Representative validation rows inspected (`reports/phase4/explainability/local_explanations_summary.json`):

1. **Highest-score positive (`78e66992b8128496046a`, `2019-07-16 13:45:00`, actual = `1`):**
   - `thermal_only__logistic_regression`: predicted `1`, uncalibrated score `p = 0.9060` (margin `+2.266`).
   - `multimodal__logistic_regression`: predicted `0`, `p = 1.52e-9` (margin `-20.305`) — electrical load/cumulative features suppressed the thermal signal.
2. **Highest-score false positive (`ca38c66ac4fde0a8e003`, `2019-07-17 09:47:00`, actual = `0`):**
   - `thermal_only__logistic_regression`: predicted `1`, `p = 0.9770` (margin `+3.750`), demonstrating that low `OLI`/`ATI` values outside training support also trigger false alarms.
3. **Lowest-score negative (`e2abfc2be2f3025d58ca`, `2019-08-15 02:45:00`, actual = `0`):**
   - `thermal_only__logistic_regression`: predicted `0`, `p = 2.96e-5`.

**Generated Figures (`reports/phase4/explainability/`):**
`global_permutation_importance.png`, `exact_linear_shapley_summary.png`, `electrical_vs_thermal_contribution.png`, `class_specific_importance.png`, `local_explanation_waterfall.png`, `feature_correlation_heatmap.png`.
