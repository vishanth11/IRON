# Phase 4 Robustness & Sensor-Loss Analysis

**Evaluation Population:** Validation split (`n = 2,216`, `3` positives; `seed = 4204`; `test_labels_used = false`).  
**Models Evaluated:** `thermal_only` (`logistic_regression`, `linear_svm`, `random_forest`, `hist_gradient_boosting`), `electrical_only` (`logistic_regression`), `multimodal` (`logistic_regression`, `random_forest`, `hist_gradient_boosting`).  
**Artifact Source:** `reports/phase4/robustness/validation_stress_results.csv`, `robustness_comparison_summary.csv`.

> [!IMPORTANT]
> Perturbed inputs are controlled stress-test simulations scaled to **training standard deviation**, not real field sensor measurements. Continuous noise and drift were **never** applied to binary `Overview:WTI`; binary indicator flips were tested separately.

---

## 1. Measurement Noise & Sensor Drift (`thermal_only__logistic_regression__seed42`)

| Scenario | Status | Macro-F1 | Balanced Accuracy | Pos. Recall | FPR | Consistency vs Clean |
|---|---|---:|---:|---:|---:|---:|
| Clean baseline | `scored` | `0.4796` | `0.9406` | `1.000` | `0.1188` | `1.0000` |
| Gaussian noise `0.05 SD` | `scored` | `0.4718` | `0.9300` | `1.000` | `0.1401` | `0.9779` |
| Gaussian noise `0.20 SD` | `scored` | `0.4725` | `0.9309` | `1.000` | `0.1383` | `0.9535` |
| Gaussian noise `0.50 SD` | `scored` | `0.4685` | `0.9252` | `1.000` | `0.1496` | `0.9034` |
| Uniform noise `0.20 SD` | `scored` | `0.4718` | `0.9300` | `1.000` | `0.1401` | `0.9481` |
| Linear drift `0 -> 0.50 SD` | `scored` | `0.4896` | `0.9532` | `1.000` | `0.0935` | `0.9747` |
| Persistent bias `+0.30 SD` | `scored` | `0.5537` | `0.9898` | `1.000` | `0.0203` | `0.9016` |
| Binary flip `WTI` (`5%`, `20%`) | `scored` | `0.4796` | `0.9406` | `1.000` | `0.1188` | `1.0000` |

*Observations:*
- Positive Gaussian noise (`0.50 SD`) increases false-positive rate from `11.88%` to `14.96%` and drops prediction consistency to `90.34%`.
- Positive upward bias drift (`+0.30 SD` on `ATI`/`OLI`) incidentally lowered FPR on validation (`11.88% -> 2.03%`) because `ATI`/`OLI` have negative coefficients (`-1.30`, `-2.06`) — meaning upward sensor bias **shifts predictions away from alarms**, risking missed events under negative-direction sensitivity!
- Flipping `Overview:WTI` has `0%` effect on models trained in June–July 2019 because `WTI` was `0.0` in all training rows (`coef = 0.0`).

---

## 2. Sensor Dropout & Missing-Data Policies

| Scenario | Linear Models (`LR`, `SVM`) | Tree/Boosting (`RF`, `HGB` in sklearn 1.10) | Key Failure / Safety Finding |
|---|---|---|---|
| Raw `NaN` (single channel, full modality, 10% random, 20-row outage) | **`abstain_incomplete_input`** (`ValueError` caught) | `scored_with_native_nan_handling` | Linear pipelines refuse incomplete inputs safely; `RF`/`HGB` silently score `NaN` rows (`0` TP on validation) |
| Single thermal channel `median_impute` (`thermal_only LR`) | `Macro-F1 0.3962`, `FPR 35.43%`, consistency `76.49%` | `Macro-F1 0.3962`, `FPR 35.43%` | Replacing missing `ATI` with training median triples false alarms |
| All channels `median_impute` (`thermal_only LR`) | **`Macro-F1 0.0014`, `FPR 100.0%`**, consistency `12.00%` | **`Macro-F1 0.0014`, `FPR 100.0%`** | **Catastrophic failure:** silent median imputation during total thermal outage predicts alarm on 100% of rows |
| `10%` random missingness (`median_impute`) | `Macro-F1 0.4489`, `FPR 20.65%`, consistency `91.16%` | `Macro-F1 0.4748` | Median fill nearly doubles false alarms |

---

## 3. Cross-Modality Robustness Comparison

| Model ID | Modality | Clean Bal. Acc. | Worst Noise Macro-F1 | Min Scored Consistency | Abstained Raw-NaN Scenarios |
|---|---|---:|---:|---:|---:|
| `thermal_only__logistic_regression__seed42` | `thermal_only` | `0.9406` | `0.4685` | `0.1200` (all-median) | `4` |
| `thermal_only__linear_svm__seed42` | `thermal_only` | `0.9207` | `0.4598` | `0.1597` (all-median) | `4` |
| `thermal_only__random_forest__seed42` | `thermal_only` | `0.4672` | `0.4820` | `0.0654` (all-median) | `0` |
| `electrical_only__logistic_regression__seed42` | `electrical_only` | `0.4995` | `0.4992` | `0.9982` | `4` |
| `multimodal__logistic_regression__seed42` | `multimodal` | `0.4991` | `0.4992` | `0.9977` | `6` |

*Critical Takeaway:* High consistency (`> 0.997`) in `electrical_only` and `multimodal` models is trivial invariance — they predict negative for nearly all validation rows (`0` TP). Meanwhile, `thermal_only__logistic_regression__seed42` preserves `100%` validation positive recall across noise/drift, **but fails catastrophically under silent median imputation of missing channels**, confirming that **explicit abstention on `NaN` (`Sensor Data Incomplete`) is mandatory**.

**Generated Figures (`reports/phase4/robustness/`):**
`noise_vs_performance.png`, `drift_vs_performance.png`, `sensor_dropout_comparison.png`, `modality_robustness_comparison.png`.
