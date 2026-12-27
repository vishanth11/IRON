# Phase 4 Reliability Report

**Reference Model:** `thermal_only__logistic_regression__seed42`  
**Selection Status:** No Phase 3 winner selected (3 positive validation rows); thermal_only__logistic_regression__seed42 is the fixed compact linear reference.  
**Evaluation Split:** `validation` (`n=2216`, positives=`3`)  
**Test Labels Used:** `False`

## Key Measured Findings
- **Clean validation (reference):** Macro-F1 = `0.4796`, Balanced Accuracy = `0.9406`, FP = `263`, TP = `3`.
- **Correlated inputs:** `84` feature pairs have `|Spearman rho| >= 0.90` across `8` multi-feature clusters.
- **OOD flags (IsolationForest on validation):** `1035` / `2216` (`46.71%`) thermal rows; `2216` multimodal rows.
- **Reliability manager summary:** `{'Out-of-Distribution Input': 1035, 'Prediction Available': 735, 'Uncertainty Elevated': 446}`

## Limitations
- No Phase 3 winner was selected; models/selected/ remains empty due to only 3 validation positives.
- Validation contains only 3 positive observations across 2 calendar days, preventing reliable Platt/Isotonic calibration or statistical significance claims.
- Overview:WTI is strictly binary {0, 1}; continuous noise/drift was restricted to numeric channels ATI/OLI and electrical telemetry.
- Optional `shap` library is not installed; exact interventional linear Shapley was computed for linear models, and tree SHAP is reported as unavailable_dependency.
- All stress tests are synthetic perturbations on recorded telemetry and do not prove real-world field generalization.
