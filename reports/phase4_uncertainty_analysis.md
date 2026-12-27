# Phase 4 Uncertainty Quantification & Probability Calibration Analysis

**Evaluation Population:** Validation split (`n = 2,216`, `3` positive rows; `test_labels_used = false`).  
**Artifacts:** `reports/phase4/uncertainty/calibration_summary.json`, `model_calibration_and_entropy_summary.csv`, `validation_probability_and_ensemble_analysis.csv`, `probability_vs_error_bins.csv`.

---

## 1. Probability Calibration Status

| Model ID | Modality | Uncalibrated Brier Score | Uncalibrated ECE (10 bins) | Post-Hoc Calibration Status | Mean Entropy (Correct) | Mean Entropy (Incorrect) |
|---|---|---:|---:|---|---:|---:|
| `thermal_only__logistic_regression__seed42` | `thermal_only` | `0.0800` | `0.1746` | `not_fitted_insufficient_class_support` (`3 < 10`) | `0.2637 nats` | `0.6236 nats` |
| `thermal_only__random_forest__seed42` | `thermal_only` | `0.0518` | `0.0648` | `not_fitted_insufficient_class_support` (`3 < 10`) | `0.0331 nats` | `0.3755 nats` |
| `thermal_only__hist_gradient_boosting__seed42` | `thermal_only` | `0.0529` | `0.0619` | `not_fitted_insufficient_class_support` (`3 < 10`) | `0.0280 nats` | `0.3443 nats` |
| `electrical_only__logistic_regression__seed42` | `electrical_only` | `0.0022` | `0.0025` | `not_fitted_insufficient_class_support` (`3 < 10`) | `0.0008 nats` | `0.1221 nats` |
| `multimodal__logistic_regression__seed42` | `multimodal` | `0.0026` | `0.0030` | `not_fitted_insufficient_class_support` (`3 < 10`) | `0.0006 nats` | `0.2497 nats` |

*Interpretation:*
- `electrical_only` and `multimodal` models have low Brier/ECE solely because they output near-zero probabilities everywhere on a `99.86%`-negative split (`0` TP).
- `thermal_only__logistic_regression__seed42` has an elevated uncalibrated ECE (`0.1746`) because `class_weight="balanced"` inflates positive-class probabilities relative to the `0.14%` validation base rate.
- **No Platt or Isotonic calibration was applied:** Fitting post-hoc calibration on `3` positive validation examples would severely overfit; predicted probabilities remain **uncalibrated model scores**.

---

## 2. Predictive Entropy & Bootstrap Ensemble Disagreement

A 10-member class-preserving bootstrap ensemble (`seed = 4204`, `85%` subsample per class, fitted strictly on `train`) was evaluated on `validation`:

- **Predictive entropy separation (`thermal_only__logistic_regression`):** Correct predictions (`n = 1,953`) had mean entropy **`0.2637 nats`**, whereas misclassified predictions (`n = 263` FPs) had mean entropy **`0.6236 nats`** (near the binary maximum `ln(2) = 0.6931 nats`). Thus, high predictive entropy flags borderline false-positive risk, though it cannot alone measure epistemic uncertainty.
- **Ensemble disagreement (`thermal_only` vs `multimodal`):**
  - `thermal_only` 10-member logistic ensemble mean disagreement rate on validation: **`3.94%`** (`0.0394`).
  - `multimodal` 10-member logistic ensemble mean disagreement rate on validation: **`0.13%`** (`0.0013`), reflecting near-unanimous negative predictions.
- **MC Dropout interface (`src/uncertainty/mc_dropout.py`):** Verified on `MCDropoutMLP` (`2` active dropout layers, non-zero stochastic pass variation); deep neural networks remain **untrained** on the primary dataset because `23` training positives do not justify deep learning.

**Generated Figures (`reports/phase4/uncertainty/`):**
`reliability_diagram_uncalibrated.png`, `probability_histogram.png`, `entropy_distribution.png`, `confidence_vs_error_rate.png`, `ensemble_disagreement_distribution.png`.
