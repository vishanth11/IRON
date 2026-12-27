"""High-level model exporter orchestrating FP32, quantized, and metadata exports."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.deployment.model_metadata_export import build_export_metadata, update_deployment_registry
from src.deployment.onnx_export import export_numpy_fp32, export_sklearn_to_onnx, export_torchscript_fp32
from src.deployment.quantization import quantize_numpy_int8, quantize_onnx_int8, quantize_pytorch_dynamic_int8
from src.reliability.ood_detection import fit_mahalanobis_detector


def export_checkpoint_bundle(
    model_id: str = "thermal_only__logistic_regression__seed42",
    *,
    root: str | Path = ".",
    export_dir: str | Path = "models/exported",
) -> dict[str, Any]:
    """Export a saved Phase 3 checkpoint into portable edge artifacts without modifying checkpoints."""
    r = Path(root)
    ckpt = r / "models" / "checkpoints" / f"{model_id}.joblib"
    meta_path = r / "models" / "metadata" / f"{model_id}.json"
    if not ckpt.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"Checkpoint or metadata missing for {model_id}")

    estimator = joblib.load(ckpt)
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    features = list(metadata["feature_list"])
    target_dir = r / export_dir / model_id
    target_dir.mkdir(parents=True, exist_ok=True)

    # Fit lightweight vectorized Mahalanobis OOD parameters strictly on training rows
    mah_detector = None
    train_arr = None
    manifest_path = r / "reports" / "paired_population_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        proc = r / manifest["processed_file"]
        if proc.is_file():
            df = pd.read_csv(proc)
            train_df = df[df["sample_id"].isin(set(metadata.get("train_sample_ids", [])))]
            if not train_df.empty and set(features).issubset(train_df.columns):
                x_tr = train_df[features].astype(float)
                train_arr = x_tr.to_numpy(dtype="float32")
                mah_detector = fit_mahalanobis_detector(x_tr, quantile=0.99, reg=1e-3)

    np_fp32 = export_numpy_fp32(
        estimator, target_dir / "model_fp32.npz", feature_names=features, mahalanobis_detector=mah_detector
    )
    ts_fp32 = export_torchscript_fp32(estimator, target_dir / "model_fp32.pt2", n_features=len(features))
    onnx_fp32 = export_sklearn_to_onnx(estimator, target_dir / "model_fp32.onnx", n_features=len(features))

    np_int8 = quantize_numpy_int8(estimator, target_dir / "model_int8.npz", feature_names=features)
    ts_int8 = quantize_pytorch_dynamic_int8(estimator, target_dir / "model_int8.pt2", n_features=len(features))
    onnx_fp32_path = Path(onnx_fp32["path"]) if onnx_fp32.get("path") else None
    onnx_int8 = quantize_onnx_int8(
        onnx_fp32_path, target_dir / "model_int8.onnx", calibration_data=train_arr, mode="dynamic"
    )

    exports = {
        "numpy_fp32": np_fp32,
        "torchscript_fp32": ts_fp32,
        "onnx_fp32": onnx_fp32,
        "numpy_int8": np_int8,
        "torchscript_int8_dynamic": ts_int8,
        "onnx_int8": onnx_int8,
    }
    quant_method = "numpy_symmetric_int8_weights + torch_ao_dynamic_qint8"
    if onnx_int8.get("status") == "quantized":
        quant_method += " + onnxruntime_dynamic_int8"

    export_meta = build_export_metadata(
        model_name=model_id,
        model_version=model_id,
        architecture=str(metadata.get("model_configuration", {}).get("family", "linear")),
        source_checkpoint=ckpt,
        metadata=metadata,
        exports=exports,
        quantization_method=quant_method,
        onnx_opset=onnx_fp32.get("opset"),
    )
    (target_dir / "export_metadata.json").write_text(json.dumps(export_meta, indent=2), encoding="utf-8")
    update_deployment_registry(r / export_dir / "deployment_manifest.json", export_meta)
    return export_meta
