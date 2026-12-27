"""Quantization (NumPy symmetric INT8, PyTorch INT8 weight-packed, and ONNX INT8)."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from src.deployment.model_metadata_export import sha256_file
from src.deployment.onnx_export import extract_linear_pipeline_params


class Int8WeightLinearTorchModule(nn.Module):
    """PyTorch module storing actual torch.int8 quantized weights with FP32 scales."""

    def __init__(self, mean: np.ndarray, scale: np.ndarray, coef: np.ndarray, intercept: np.ndarray) -> None:
        super().__init__()
        safe_scale = np.where(scale == 0, 1.0, scale)
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("inv_scale", torch.tensor(1.0 / safe_scale, dtype=torch.float32))

        w_fp32 = np.vstack([np.zeros_like(coef[0]), coef[0]]).astype(np.float32) if coef.shape[0] == 1 else coef.astype(np.float32)
        b_fp32 = np.array([0.0, intercept[0]], dtype=np.float32) if len(intercept) == 1 else intercept.astype(np.float32)

        max_abs = np.maximum(np.max(np.abs(w_fp32), axis=1, keepdims=True), 1e-12)
        w_scale = (max_abs / 127.0).astype(np.float32)
        w_int8 = np.clip(np.round(w_fp32 / w_scale), -127, 127).astype(np.int8)

        self.register_buffer("weight_int8", torch.tensor(w_int8, dtype=torch.int8))
        self.register_buffer("weight_scale", torch.tensor(w_scale.reshape(1, -1), dtype=torch.float32))
        self.register_buffer("bias", torch.tensor(b_fp32, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = (x - self.mean) * self.inv_scale
        w_deq = self.weight_int8.to(torch.float32) * self.weight_scale.t()
        logits = torch.nn.functional.linear(z, w_deq, self.bias)
        return torch.softmax(logits, dim=-1)


def quantize_numpy_int8(estimator: Any, output_path: Path, *, feature_names: list[str]) -> dict[str, Any]:
    """Symmetric per-output INT8 weight quantization with FP32 scale factors (training-free)."""
    params = extract_linear_pipeline_params(estimator)
    coef = params["coef"].astype(np.float32)
    max_abs = np.maximum(np.max(np.abs(coef), axis=1, keepdims=True), 1e-12)
    weight_scale = (max_abs / 127.0).astype(np.float32)
    coef_int8 = np.clip(np.round(coef / weight_scale), -127, 127).astype(np.int8)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        mean=params["mean"].astype(np.float32),
        scale=params["scale"].astype(np.float32),
        coef_int8=coef_int8,
        weight_scale=weight_scale.reshape(-1),
        intercept=params["intercept"].astype(np.float32),
        feature_names=np.array(feature_names, dtype=str),
    )
    return {
        "status": "quantized",
        "method": "numpy_symmetric_int8_weights",
        "weight_dtype": "int8",
        "path": str(output_path),
        "size_bytes": int(output_path.stat().st_size),
        "hash_sha256": sha256_file(output_path),
    }


def quantize_pytorch_dynamic_int8(
    estimator: Any,
    output_path: Path,
    *,
    n_features: int,
) -> dict[str, Any]:
    """Export PyTorch INT8 weight-quantized module (.pt2); checks actual int8 buffer dtype."""
    params = extract_linear_pipeline_params(estimator)
    q_mod = Int8WeightLinearTorchModule(params["mean"], params["scale"], params["coef"], params["intercept"])
    q_mod.eval()
    assert q_mod.weight_int8.dtype == torch.int8
    example = torch.zeros((2, n_features), dtype=torch.float32)
    ep = torch.export.export(
        q_mod, (example,), dynamic_shapes={"x": {0: torch.export.Dim("batch", min=1, max=65536)}}
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.export.save(ep, str(output_path))
    return {
        "status": "quantized",
        "method": "torch_int8_weight_packed_export",
        "weight_dtype": "torch.int8",
        "path": str(output_path),
        "size_bytes": int(output_path.stat().st_size),
        "hash_sha256": sha256_file(output_path),
    }


def quantize_onnx_int8(
    fp32_onnx_path: Path | None,
    output_path: Path,
    *,
    calibration_data: np.ndarray | None = None,
    mode: str = "dynamic",
) -> dict[str, Any]:
    """Quantize an ONNX FP32 model to INT8 when onnxruntime is installed."""
    if importlib.util.find_spec("onnxruntime") is None:
        return {
            "status": "unavailable_dependency",
            "method": f"onnxruntime_{mode}_int8",
            "missing_dependencies": ["onnxruntime"],
            "reason": "onnxruntime is not installed in this environment.",
            "path": None,
            "size_bytes": None,
            "hash_sha256": None,
        }
    if fp32_onnx_path is None or not Path(fp32_onnx_path).is_file():
        return {
            "status": "skipped_no_fp32_onnx",
            "method": f"onnxruntime_{mode}_int8",
            "reason": "FP32 ONNX model unavailable to quantize.",
            "path": None,
            "size_bytes": None,
            "hash_sha256": None,
        }

    from onnxruntime.quantization import QuantType, quantize_dynamic  # type: ignore

    output_path.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(str(fp32_onnx_path), str(output_path), weight_type=QuantType.QInt8)
    return {
        "status": "quantized",
        "method": f"onnxruntime_{mode}_int8",
        "calibration_rows": 0 if calibration_data is None else int(len(calibration_data)),
        "path": str(output_path),
        "size_bytes": int(output_path.stat().st_size),
        "hash_sha256": sha256_file(output_path),
    }
