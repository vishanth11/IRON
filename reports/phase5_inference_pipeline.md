# Phase 5 Inference, Reliability & Smoothing Pipeline

**Implementation:** `src/runtime/model_loader.py`, `src/runtime/inference_validator.py`, `src/runtime/inference_engine.py`, `src/runtime/temporal_smoother.py`, `src/runtime/prediction_manager.py`.

## Model Loading & Preprocessing Consistency
- Loads saved checkpoint (`thermal_only__logistic_regression__seed42.joblib` by default) and its exact `feature_list` and `target_mapping` from `models/metadata/<model_id>.json`.
- Uses the training-fitted `StandardScaler` stored inside the checkpoint `sklearn.pipeline.Pipeline`—zero duplicated scaler code.
- Fits the Phase 4 `IsolationForest` OOD detector strictly on `train_sample_ids` from the checkpoint metadata.

## Reliability Statuses & Risk Boundary
Every single-window inference returns one of 8 distinct statuses:
`PREDICTION_AVAILABLE`, `LOW_RELIABILITY`, `HIGH_UNCERTAINTY`, `OUT_OF_DISTRIBUTION`, `INCOMPLETE_INPUT`, `SENSOR_DATA_STALE`, `INSUFFICIENT_HISTORY`, or `MODEL_ERROR`.
- **Calibration status:** Explicitly marked `"uncalibrated"` (validation has `3` positives; post-hoc calibration not fitted).
- **Future-risk estimation:** Explicitly `"disabled_no_validated_future_labels"` (Phase 2/3 established retrospective state classification only).

## Past-Only Temporal Smoothing
`TemporalPredictionSmoother` supports `consecutive_abnormal` (default `persistence_count=2`), `rolling_majority`, and `ema_probability`, preserving both `raw_prediction` and `smoothed_prediction` alongside `consecutive_abnormal_windows` and `last_state_transition`.
