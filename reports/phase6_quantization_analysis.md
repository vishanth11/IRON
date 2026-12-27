# Phase 6 Quantization Analysis

**Model:** `thermal_only__logistic_regression__seed42` (`3` weights, `1` intercept)  
**Calibration / Evaluation Split:** Training/validation only (`test_labels_used = false`).

## Methods Evaluated
1. **NumPy Symmetric Per-Channel INT8 Weight Quantization (`model_int8.npz`):** Weights quantized to `np.int8` with per-row FP32 scales (`max(|w|)/127`). Artifact size: **`1,697 bytes`** (smaller than `1,738 bytes` joblib and `2,516 bytes` `model_fp32.npz`, note `model_fp32.npz` also bundles OOD covariance arrays).
2. **PyTorch INT8 Weight-Packed Export (`model_int8.pt2`):** Stores `torch.int8` weight buffer + FP32 scale (`16,102 bytes` vs `12,248 bytes` `model_fp32.pt2` due to dequantization graph metadata). Note: `torch.ao.quantization.quantize_dynamic` in `torch 2.16.0+cpu` is a deprecated no-op leaving weights in `float32`, so explicit `torch.int8` weight packing was implemented and verified.
3. **ONNX Runtime Dynamic/Static INT8 (`onnxruntime.quantization`):** Implemented in `src/deployment/quantization.py`, marked **`unavailable_dependency`** on this host because `onnxruntime` is not installed.

## FP32 vs. INT8 Tradeoff Findings
- **Accuracy & Agreement:** `100.0%` (`1.0000`) class prediction agreement and `100.0%` (`1.0000`) validation positive recall preserved (`Macro-F1 = 0.4796`, `Bal. Acc. = 0.9406`), with `max_abs_prob_error = 0.00167`.
- **Latency Reality Check:** On this tiny `3`-feature linear model, INT8 was **not faster** than FP32 (`0.075 ms` vs `0.071 ms` in NumPy; `0.601 ms` vs `0.487 ms` in PyTorch) because runtime dequantization overhead outweighs 3-weight arithmetic savings. **`numpy_fp32`** is therefore the preferred CPU backend for `thermal_only__logistic_regression__seed42`.
