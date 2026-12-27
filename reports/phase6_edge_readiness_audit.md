# Phase 6 Edge Readiness Audit

**Audit Date:** 2026-12-27  
**Target Edge Platform:** Raspberry Pi 5 (ARM64 CPU, no hardware device currently connected)  
**Development Host:** Windows 11 x86_64 CPU (`Python 3.12.10`, `torch 2.16.0+cpu`, `scikit-learn 1.10.0`, `numpy 2.5.5`; no CUDA GPU)

---

## 1. Selected Model & Artifact Inventory

| Component | Path / State | Verification |
|---|---|---|
| Selected Phase 3 winner | `models/selected/` | **Empty** — Phase 3 declined formal winner (`3` validation positives). Phase 4/5 fixed compact linear reference is **`thermal_only__logistic_regression__seed42`**. |
| Checkpoint & size | `models/checkpoints/thermal_only__logistic_regression__seed42.joblib` | `1,738 bytes` (`StandardScaler` + `LogisticRegression`, `3` weights + `1` intercept) |
| Metadata & features | `models/metadata/thermal_only__logistic_regression__seed42.json` | `thermal_only`: `['Overview:WTI', 'Overview:ATI', 'Overview:OLI']` |
| Calibration status | `reports/phase4/uncertainty/calibration_summary.json` | `not_fitted_insufficient_class_support` (`uncalibrated` scores) |
| Phase 5 runtime & alerts | `src/runtime/`, `src/monitoring/` | Operational sequential replay + SQLite WAL (`inference ~1.8 ms`, `IsolationForest postproc ~120 ms`, `SQLite write ~51.5 ms`) |
| ONNX packages (`onnx`, `onnxruntime`, `skl2onnx`, `onnxscript`) | Active Python environment | **Not installed** (`unavailable_dependency`) |
| PyTorch (`torch 2.16.0+cpu` + `torch.ao.quantization`) | Active Python environment | **Installed** (CPU-only) |

---

## 2. Ten-Point Edge Readiness Verification

1. **Which model is currently selected:**  
   No Phase 3 winner exists (`models/selected/` is empty). Phase 6 uses the predeclared compact linear reference **`thermal_only__logistic_regression__seed42`** (and audits `multimodal__logistic_regression__seed42` as a comparison reference). CNN-GRU was **not** selected because Phase 3 rejected deep learning on low-rate telemetry with `23` training positives.
2. **Whether it supports ONNX export:**  
   Mathematically **yes** (`StandardScaler` + `LogisticRegression` maps cleanly to standard ONNX `Scaler`/`Sub`+`Div` + `LinearClassifier`/`Gemm` + `Softmax`). However, in this development environment `skl2onnx`, `onnx`, `onnxscript`, and `onnxruntime` are **not installed** (`unavailable_dependency`), so ONNX export code is implemented and guarded while training-free **NumPy FP32/INT8** and **PyTorch FP32/INT8 (`torch.ao.quantization`)** artifacts are exported and validated locally.
3. **Whether preprocessing can execute independently of the training environment:**  
   **Yes.** `StandardScaler` (`mean_`, `scale_`) can be folded or serialized directly into NumPy arrays / JSON contracts without requiring `scikit-learn` or training datasets at edge runtime.
4. **Whether all inference dependencies can run on CPU:**  
   **Yes.** `numpy`, `sqlite3`, `PyYAML`, `torch 2.16.0+cpu` (and `onnxruntime` on ARM64 Linux when installed) execute purely on CPU.
5. **Whether the model requires unsupported operators:**  
   **No.** Only element-wise affine scaling, matrix multiplication, addition, and logistic sigmoid/softmax are required.
6. **Whether the model size is suitable for the intended edge device:**  
   **Yes.** The scikit-learn checkpoint is `1,738 bytes` (`1.7 KB`), and folded NumPy weights are `< 1 KB`—trivial for Raspberry Pi 5 storage and L1 cache.
7. **Whether quantization is supported:**  
   **Yes** for PyTorch (`torch.ao.quantization.quantize_dynamic` INT8 on `nn.Linear`) and symmetric per-channel INT8 weight quantization in NumPy; `onnxruntime.quantization` is supported in code when `onnxruntime` is installed. (Note: quantizing a `3 × 2` linear layer is evaluated strictly for numerical verification rather than expecting speedup over FP32.)
8. **Whether reliability modules can execute on CPU:**  
   **Yes**, with an important Phase 5 finding: single-row `IsolationForest(n_estimators=200)` consumed `~120 ms` per step in Phase 5, whereas vectorized regularized **Mahalanobis distance OOD** (`src/reliability/ood_detection.py`) executes in **`< 0.1 ms`** on CPU.
9. **Whether the complete inference path is lightweight enough:**  
   Model inference itself (`~1.8 ms` in Phase 5) is already lightweight; optimizing preprocessing (`DataFrame` -> direct NumPy array), OOD (`IsolationForest` -> vectorized Mahalanobis), and SQLite persistence (single batched transaction per step) removes `> 95%` of end-to-end runtime overhead.
10. **Which components are unnecessary during edge inference:**  
    Training frameworks (`scikit-learn` fitting utilities, `scipy` stats shift/KS tests, `matplotlib` plotting, `pytest`, `kaggle`, `streamlit` UI rendering) are **not needed** in the headless edge inference service (`deployment/raspberry_pi/requirements-edge.txt`).
