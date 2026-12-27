# Multimodal fusion results

Target: recorded OTI alarm/trip state at the same minute. Negative means no recorded alarm/trip, not normal operation. Results use the identical chronological test sample IDs for all modalities. The score differences below are descriptive; there are 30 positive test observations and no independent transformer/session groups.

| model | best_individual_modality | best_individual_macro_f1 | multimodal_macro_f1 | fusion_macro_f1_delta | best_individual_balanced_accuracy | multimodal_balanced_accuracy | fusion_balanced_accuracy_delta | best_individual_false_positive | multimodal_false_positive | fusion_model_size_delta_bytes | fusion_latency_delta_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dummy_most_frequent | electrical_only | 0.49948442977933594 | 0.49948442977933594 | 0.0 | 0.5 | 0.5 | 0.0 | 0 | 0 | 48 | 0.0010000000000000009 |
| hist_gradient_boosting | thermal_only | 0.5601076246636729 | 0.49948442977933594 | -0.060623194884336984 | 0.533298926507019 | 0.5 | -0.033298926507019044 | 1 | 0 | 74048 | 0.49599999999999955 |
| linear_svm | thermal_only | 0.9036741670547395 | 0.49948442977933594 | -0.4041897372754035 | 0.8499655931736856 | 0.5 | -0.3499655931736856 | 1 | 0 | 12864 | 0.20779999999999998 |
| logistic_regression | thermal_only | 0.840167596089327 | 0.49948442977933594 | -0.34068316630999107 | 0.7666322598403523 | 0.5 | -0.2666322598403523 | 1 | 0 | 2112 | 0.2784 |
| random_forest | thermal_only | 0.5601076246636729 | 0.49948442977933594 | -0.060623194884336984 | 0.533298926507019 | 0.5 | -0.033298926507019044 | 1 | 0 | 299136 | 1.1435499999999976 |

No statistical significance claim is made. Model-score deltas are not evidence of a physical causal mechanism.
