# Known Project Limitations

1. **Sparse Positive Support & Single Source:** `56` positive `OTI_A`/`OTI_T` rows across one timeline (`23` train, `3` validation, `30` test); `models/selected/` remains empty, probability calibration is uncalibrated (`3 < 10`), and statistical significance is not claimed.
2. **Negative Multimodal Fusion Result:** Naive concatenation of `42` shifted/collinear electrical features with `3` thermal indicators degraded test Macro-F1 (`0.8402 -> 0.4995` LR; `0.9037 -> 0.4995` SVM).
3. **Undocumented Dataset Units:** Physical units of `ATI`, `OLI`, `OTI`, and electrical channels are unconfirmed in the Kaggle source; `WTI` is binary `{0, 1}` and constant `0.0` throughout train and validation.
4. **Absent Optional Tooling on Workstation:** `onnx`, `onnxruntime`, `skl2onnx`, `shap`, `streamlit`, `fastapi`, `pyserial`, `paho-mqtt`, `python-docx`, `python-pptx`, and `pio` (PlatformIO) are not installed on this workstation.
5. **No Physical Hardware Validation Yet:** Raspberry Pi 5, ESP32, isolated sensors, and physical power meters were unavailable locally; all edge latency benchmarks reflect the Windows x86_64 CPU, and bench sensor tests use `synthetic_test` frames.
6. **Safety Boundary:** Academic research prototype only; not a certified transformer protection system.
