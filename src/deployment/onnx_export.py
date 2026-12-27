"""ONNX, PyTorch TorchScript, and training-free NumPy FP32 export utilities."""
from __future__ import annotations

import importlib.util
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from src.deployment.model_metadata_export import sha256_file

logger = logging.getLogger(__name__)


class ScaledLinearTorchModule(nn.Module):
    """Exact PyTorch equivalent of sklearn Pipeline([StandardScaler, LogisticRegression])."""

    def __init__(self, mean: np.ndarray, scale: np.ndarray, coef: np.ndarray, intercept: np.ndarray) -> None:
        super().__init__()
        safe_scale = np.where(scale == 0, 1.0, scale)
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("inv_scale", torch.tensor(1.0 / safe_scale, dtype=torch.float32))
        # Binary LogisticRegression computes sigmoid(w*z + b) == softmax([0, w*z + b])
        w = np.vstack([np.zeros_like(coef[0]), coef[0]]).astype(np.float32) if coef.shape[0] == 1 else coef.astype(np.float32)
        b = np.array([0.0, intercept[0]], dtype=np.float32) if len(intercept) == 1 else intercept.astype(np.float32)
        self.linear = nn.Linear(w.shape[1], w.shape[0])
        with torch.no_grad():
            self.linear.weight.copy_(torch.from_numpy(w))
            self.linear.bias.copy_(torch.from_numpy(b))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = (x - self.mean) * self.inv_scale
        logits = self.linear(z)
        return torch.softmax(logits, dim=-1)


def onnx_dependencies_status() -> dict[str, bool]:
    """Check availability of ONNX export and runtime libraries without fabricating support."""
    return {
        "onnx": importlib.util.find_spec("onnx") is not None,
        "onnxruntime": importlib.util.find_spec("onnxruntime") is not None,
        "skl2onnx": importlib.util.find_spec("skl2onnx") is not None,
        "onnxscript": importlib.util.find_spec("onnxscript") is not None,
    }


def extract_linear_pipeline_params(estimator: Any) -> dict[str, np.ndarray]:
    """Extract scaler and linear classifier parameters from an sklearn Pipeline."""
    if hasattr(estimator, "named_steps") and "scaler" in estimator.named_steps and "model" in estimator.named_steps:
        scaler = estimator.named_steps["scaler"]
        model = estimator.named_steps["model"]
        mean = np.asarray(scaler.mean_, dtype=np.float64)
        scale = np.asarray(scaler.scale_, dtype=np.float64)
    else:
        model = estimator
        if not hasattr(model, "coef_"):
            raise NotImplementedError(f"Estimator {type(model).__name__} is not a linear pipeline")
        n_f = np.asarray(model.coef_).shape[1]
        mean = np.zeros(n_f, dtype=np.float64)
        scale = np.ones(n_f, dtype=np.float64)

    if not hasattr(model, "coef_") or not hasattr(model, "intercept_"):
        raise NotImplementedError(f"Estimator {type(model).__name__} lacks coef_/intercept_")
    return {
        "mean": mean,
        "scale": scale,
        "coef": np.asarray(model.coef_, dtype=np.float64),
        "intercept": np.asarray(model.intercept_, dtype=np.float64),
    }


def export_numpy_fp32(
    estimator: Any,
    output_path: Path,
    *,
    feature_names: list[str],
    mahalanobis_detector: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export training-free pure-NumPy FP32 artifact (zero sklearn/torch runtime dependency)."""
    params = extract_linear_pipeline_params(estimator)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "mean": params["mean"].astype(np.float32),
        "scale": params["scale"].astype(np.float32),
        "coef": params["coef"].astype(np.float32),
        "intercept": params["intercept"].astype(np.float32),
        "feature_names": np.array(feature_names, dtype=str),
    }
    if mahalanobis_detector is not None:
        payload["ood_mean"] = np.asarray(mahalanobis_detector["mean"], dtype=np.float32)
        payload["ood_safe_std"] = np.asarray(mahalanobis_detector["safe_std"], dtype=np.float32)
        payload["ood_inv_cov"] = np.asarray(mahalanobis_detector["inv_cov"], dtype=np.float32)
        payload["ood_threshold"] = np.array([float(mahalanobis_detector["threshold"])], dtype=np.float32)
    np.savez(output_path, **payload)
    return {
        "status": "exported",
        "format": "numpy_fp32_npz",
        "path": str(output_path),
        "size_bytes": int(output_path.stat().st_size),
        "hash_sha256": sha256_file(output_path),
    }


def export_torchscript_fp32(estimator: Any, output_path: Path, *, n_features: int) -> dict[str, Any]:
    """Export a PyTorch ExportedProgram (.pt2) FP32 model equivalent to the sklearn pipeline."""
    params = extract_linear_pipeline_params(estimator)
    module = ScaledLinearTorchModule(params["mean"], params["scale"], params["coef"], params["intercept"])
    module.eval()
    example = torch.zeros((2, n_features), dtype=torch.float32)
    ep = torch.export.export(module, (example,), dynamic_shapes={"x": {0: torch.export.Dim("batch", min=1, max=65536)}})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.export.save(ep, str(output_path))
    return {
        "status": "exported",
        "format": "torch_exported_program_fp32",
        "path": str(output_path),
        "size_bytes": int(output_path.stat().st_size),
        "hash_sha256": sha256_file(output_path),
    }


def export_sklearn_to_onnx(
    estimator: Any,
    output_path: Path,
    *,
    n_features: int,
    opset: int = 17,
) -> dict[str, Any]:
    """Export scikit-learn pipeline via skl2onnx when installed; report missing deps explicitly."""
    deps = onnx_dependencies_status()
    if not (deps["skl2onnx"] and deps["onnx"]):
        missing = [k for k in ("skl2onnx", "onnx") if not deps[k]]
        logger.info("Skipping skl2onnx export; missing dependencies: %s", missing)
        return {
            "status": "unavailable_dependency",
            "format": "onnx_fp32",
            "missing_dependencies": missing,
            "reason": f"ONNX export packages {missing} are not installed in this environment.",
            "path": None,
            "size_bytes": None,
            "hash_sha256": None,
            "opset": opset,
        }

    from skl2onnx import convert_sklearn  # type: ignore
    from skl2onnx.common.data_types import FloatTensorType  # type: ignore
    import onnx  # type: ignore

    initial_types = [("float_input", FloatTensorType([None, n_features]))]
    onnx_model = convert_sklearn(
        estimator,
        initial_types=initial_types,
        target_opset=opset,
        options={id(estimator): {"zipmap": False}},
    )
    onnx.checker.check_model(onnx_model)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(onnx_model.SerializeToString())
    return {
        "status": "exported",
        "format": "onnx_fp32",
        "path": str(output_path),
        "size_bytes": int(output_path.stat().st_size),
        "hash_sha256": sha256_file(output_path),
        "opset": opset,
    }


def export_pytorch_to_onnx(
    module: nn.Module,
    output_path: Path,
    *,
    n_features: int,
    opset: int = 17,
) -> dict[str, Any]:
    """Export PyTorch nn.Module to ONNX with dynamic batch axis when onnx/onnxscript exist."""
    deps = onnx_dependencies_status()
    if not (deps["onnx"] and (deps["onnxscript"] or deps["onnx"])):
        return {
            "status": "unavailable_dependency",
            "format": "onnx_fp32_pytorch",
            "missing_dependencies": [k for k in ("onnx", "onnxscript") if not deps[k]],
            "reason": "PyTorch ONNX exporter requires `onnx` (and `onnxscript` for dynamo).",
            "path": None,
            "size_bytes": None,
            "hash_sha256": None,
            "opset": opset,
        }
    module.eval()
    dummy = torch.zeros((1, n_features), dtype=torch.float32)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        torch.onnx.export(
            module,
            dummy,
            str(output_path),
            input_names=["input"],
            output_names=["probabilities"],
            dynamic_axes={"input": {0: "batch_size"}, "probabilities": {0: "batch_size"}},
            opset_version=opset,
            dynamo=False,
        )
        return {
            "status": "exported",
            "format": "onnx_fp32_pytorch",
            "path": str(output_path),
            "size_bytes": int(output_path.stat().st_size),
            "hash_sha256": sha256_file(output_path),
            "opset": opset,
        }
    except Exception as exc:
        return {
            "status": "unavailable_dependency",
            "format": "onnx_fp32_pytorch",
            "reason": str(exc),
            "path": None,
            "size_bytes": None,
            "hash_sha256": None,
            "opset": opset,
        }
