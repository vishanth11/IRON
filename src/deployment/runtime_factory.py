"""Factory constructing a configured EdgeInferenceEngine from edge_runtime.yaml."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from src.deployment.edge_inference_engine import EdgeInferenceEngine


def load_edge_config(path: str | Path = "configs/edge_runtime.yaml") -> dict[str, Any]:
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Edge runtime config missing: {cfg_path}")
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}


def create_edge_engine(
    config_path: str | Path = "configs/edge_runtime.yaml",
    *,
    backend_override: str | None = None,
    root: str | Path = ".",
) -> EdgeInferenceEngine:
    cfg = load_edge_config(Path(root) / config_path)
    rt = cfg.get("runtime", {})
    mdl = cfg.get("model", {})
    backend = backend_override or str(rt.get("preferred_backend", "numpy_fp32"))
    engine = EdgeInferenceEngine(
        model_id=str(mdl.get("model_id", "thermal_only__logistic_regression__seed42")),
        backend=backend,
        exported_dir=Path(root) / str(mdl.get("exported_dir", "models/exported")),
        checkpoint_dir=Path(root) / "models/checkpoints",
        intra_op_threads=int(rt.get("intra_op_threads", 2)),
        inter_op_threads=int(rt.get("inter_op_threads", 1)),
        verify_hashes=bool(mdl.get("enforce_hash_verification", True)),
    )
    engine.load_model()
    return engine
