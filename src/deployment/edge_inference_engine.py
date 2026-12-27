"""Unified CPU-only edge inference engine supporting NumPy, TorchScript, ONNX, and sklearn."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch

from src.deployment.input_adapter import EdgeInputAdapter
from src.deployment.model_loader import load_exported_metadata


def _sigmoid_probs(margin: np.ndarray) -> np.ndarray:
    m = np.clip(margin.astype(np.float64), -40.0, 40.0)
    p1 = 1.0 / (1.0 + np.exp(-m))
    p0 = 1.0 - p1
    return np.column_stack([p0, p1]).astype(np.float32)


class EdgeInferenceEngine:
    """Portable CPU-only inference wrapper with consistent load/validate/predict/close API."""

    SUPPORTED_BACKENDS = {
        "numpy_fp32",
        "numpy_int8",
        "torchscript_fp32",
        "torchscript_int8_dynamic",
        "onnx_fp32",
        "onnx_int8",
        "sklearn_joblib",
    }

    def __init__(
        self,
        *,
        model_id: str,
        backend: str = "numpy_fp32",
        exported_dir: str | Path = "models/exported",
        checkpoint_dir: str | Path = "models/checkpoints",
        root: str | Path = ".",
        intra_op_threads: int = 2,
        inter_op_threads: int = 1,
        verify_hashes: bool = True,
    ) -> None:
        if backend not in self.SUPPORTED_BACKENDS:
            raise ValueError(f"Unsupported edge backend: {backend}")
        r = Path(root)
        self.model_id = model_id
        self.backend = backend
        self.exported_dir = Path(exported_dir) if Path(exported_dir).is_absolute() else (r / exported_dir)
        self.checkpoint_dir = Path(checkpoint_dir) if Path(checkpoint_dir).is_absolute() else (r / checkpoint_dir)
        self.intra_op_threads = int(intra_op_threads)
        self.inter_op_threads = int(inter_op_threads)
        self.verify_hashes = bool(verify_hashes)

        self._meta: dict[str, Any] = {}
        self._adapter: EdgeInputAdapter | None = None
        self._artifact: Any = None
        self._loaded = False

    def load_model(self) -> dict[str, Any]:
        """Load the selected backend artifact on CPU and configure thread limits."""
        self._meta = load_exported_metadata(
            self.model_id, exported_dir=self.exported_dir, verify_hashes=self.verify_hashes
        )
        self._adapter = EdgeInputAdapter(self._meta["feature_names"])

        if self.backend == "sklearn_joblib":
            ckpt = self.checkpoint_dir / f"{self.model_id}.joblib"
            if not ckpt.is_file():
                raise FileNotFoundError(f"Checkpoint missing: {ckpt}")
            self._artifact = joblib.load(ckpt)
        elif self.backend in {"numpy_fp32", "numpy_int8"}:
            info = self._meta["exports"][self.backend]
            npz = np.load(info["path"], allow_pickle=False)
            data = {k: npz[k] for k in npz.files}
            npz.close()
            if self.backend == "numpy_int8":
                data["coef"] = data["coef_int8"].astype(np.float32) * data["weight_scale"].reshape(-1, 1)
            safe_scale = np.where(data["scale"] == 0, 1.0, data["scale"])
            data["inv_scale"] = (1.0 / safe_scale).astype(np.float32)
            self._artifact = data
        elif self.backend in {"torchscript_fp32", "torchscript_int8_dynamic"}:
            torch.set_num_threads(max(1, self.intra_op_threads))
            info = self._meta["exports"][self.backend]
            if info.get("status") not in {"exported", "quantized"} or not info.get("path"):
                raise RuntimeError(f"Backend {self.backend} unavailable: {info.get('reason')}")
            ep = torch.export.load(info["path"])
            self._artifact = ep.module()
        elif self.backend in {"onnx_fp32", "onnx_int8"}:
            if importlib.util.find_spec("onnxruntime") is None:
                raise ImportError("onnxruntime is not installed in this environment")
            info = self._meta["exports"][self.backend]
            if info.get("status") not in {"exported", "quantized"} or not info.get("path"):
                raise RuntimeError(f"ONNX backend {self.backend} unavailable: {info.get('reason')}")
            import onnxruntime as ort  # type: ignore

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = max(1, self.intra_op_threads)
            opts.inter_op_num_threads = max(1, self.inter_op_threads)
            self._artifact = ort.InferenceSession(
                info["path"], sess_options=opts, providers=["CPUExecutionProvider"]
            )

        self._loaded = True
        return self.get_metadata()

    def validate_input(self, data: Any) -> np.ndarray:
        if not self._loaded or self._adapter is None:
            raise RuntimeError("Model must be loaded before validating input")
        return self._adapter.adapt(data)

    def predict_proba(self, data: Any) -> np.ndarray:
        """Return (batch, 2) probabilities if supported by the loaded model."""
        x = self.validate_input(data)
        if self.backend == "sklearn_joblib":
            if not hasattr(self._artifact, "predict_proba"):
                raise NotImplementedError(f"{self.model_id} does not support probability outputs")
            import pandas as pd

            df = pd.DataFrame(x, columns=self._meta["feature_names"])
            return np.asarray(self._artifact.predict_proba(df), dtype=np.float32)

        if self.backend in {"numpy_fp32", "numpy_int8"}:
            d = self._artifact
            z = (x - d["mean"]) * d["inv_scale"]
            margin = z @ d["coef"].T + d["intercept"]
            return _sigmoid_probs(margin.reshape(-1))

        if self.backend in {"torchscript_fp32", "torchscript_int8_dynamic"}:
            with torch.no_grad():
                out = self._artifact(torch.tensor(x, dtype=torch.float32))
                return out.cpu().numpy().astype(np.float32)

        if self.backend in {"onnx_fp32", "onnx_int8"}:
            in_name = self._artifact.get_inputs()[0].name
            outputs = self._artifact.run(None, {in_name: x})
            return np.asarray(outputs[-1], dtype=np.float32)

        raise AssertionError("unreachable")

    def predict(self, data: Any) -> np.ndarray:
        probs = self.predict_proba(data)
        return np.argmax(probs, axis=1).astype(int)

    def compute_ood_mahalanobis(self, data: Any) -> dict[str, Any] | None:
        """Ultra-fast vectorized Mahalanobis OOD check if exported inside numpy_fp32."""
        if self.backend != "numpy_fp32" or not isinstance(self._artifact, dict):
            return None
        d = self._artifact
        if "ood_inv_cov" not in d:
            return None
        x = self.validate_input(data)
        z = (x - d["ood_mean"]) / d["ood_safe_std"]
        dists = np.sqrt(np.maximum(0.0, np.einsum("ij,jk,ik->i", z, d["ood_inv_cov"], z)))
        thresh = float(d["ood_threshold"][0])
        return {
            "mahalanobis_distance": dists.astype(float),
            "is_unfamiliar": (dists > thresh),
            "threshold": thresh,
        }

    def get_metadata(self) -> dict[str, Any]:
        if not self._loaded:
            raise RuntimeError("Model not loaded")
        return {
            "model_version": self.model_id,
            "backend": self.backend,
            "device": "cpu",
            "features": self._meta["feature_names"],
            "calibration_status": "uncalibrated",
            "export_info": self._meta["exports"].get(self.backend, {}),
        }

    def close(self) -> None:
        self._artifact = None
        self._loaded = False
