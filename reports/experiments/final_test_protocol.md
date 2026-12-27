# Final test protocol

The paired timeline is split chronologically: train through 2019-07-15, validation 2019-07-16 through 2019-08-15, test from 2019-08-16 through the final record. Features are contemporaneous row telemetry; no future values or overlapping windows are used. Scaler pipelines fit on training rows only. Class weights are derived from training labels. Fixed model configurations were recorded before scoring. Test metrics are reported for comparison and are not used for tuning or winner selection.
