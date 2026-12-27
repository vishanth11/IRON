# Phase 6 Export & Numerical Consistency Report

**Model:** `thermal_only__logistic_regression__seed42` (`3` inputs, `2` classes)  
**Evaluation Population:** Validation split (`n = 2,216`, `3` positives; `test_labels_used = false`)  
**Source Data:** `reports/phase6_export_consistency.json`

## 1. Export Status by Target Format
- **ONNX (`skl2onnx` / `onnx` / `onnxruntime`):** `unavailable_dependency` (`skl2onnx` and `onnx` are not installed in the active Windows Python environment; `src/deployment/onnx_export.py` implements full export + `onnx.checker` validation for environments where those packages are installed).
- **NumPy FP32 (`model_fp32.npz`):** `exported` (`2,516 bytes`, includes vectorized Mahalanobis OOD parameters).
- **PyTorch ExportedProgram FP32 (`model_fp32.pt2`):** `exported` (`12,248 bytes`).
- **NumPy INT8 (`model_int8.npz`):** `quantized` (`1,697 bytes`, `int8` weights).
- **PyTorch INT8 Weight-Packed (`model_int8.pt2`):** `quantized` (`16,102 bytes`, `torch.int8` buffer).

## 2. Numerical Consistency vs. Original Scikit-Learn Checkpoint

| Variant | Prediction Agreement | Per-Class Agreement (0 / 1) | Max Abs Prob Error | Mean Abs Prob Error | Within Tolerance? | Val Macro-F1 | Val Bal. Acc. |
|---|---:|---|---:|---:|---|---:|---:|
| `sklearn_joblib` | `1.0000` | `1.000 / 1.000` | `6.06e-07` | `2.29e-07` | `True` (`atol=1e-4`) | `0.4796` | `0.9406` |
| `numpy_fp32` | `1.0000` | `1.000 / 1.000` | `6.06e-07` | `2.26e-07` | `True` (`atol=1e-4`) | `0.4796` | `0.9406` |
| `torchscript_fp32` | `1.0000` | `1.000 / 1.000` | `6.06e-07` | `2.27e-07` | `True` (`atol=1e-4`) | `0.4796` | `0.9406` |
| `numpy_int8` | `1.0000` | `1.000 / 1.000` | `1.67e-03` | `4.66e-04` | `True` (`atol=0.02`) | `0.4796` | `0.9406` |
| `torchscript_int8_dynamic` | `1.0000` | `1.000 / 1.000` | `1.67e-03` | `4.66e-04` | `True` (`atol=0.02`) | `0.4796` | `0.9406` |

## 3. Preprocessing Equivalence
`PrecomputedStandardizer` (`src/deployment/preprocessing_opt.py`) matched `sklearn.preprocessing.StandardScaler` with `max_abs_scaled_feature_diff = 0.0` across all `2,216` validation rows while cutting single-row scaling latency from `0.688 ms` to `0.0079 ms` (`~87x` faster).
