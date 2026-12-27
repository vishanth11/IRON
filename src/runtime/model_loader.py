"""Checkpoint, metadata, OOD-detector, and optional ensemble loader for runtime inference."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.reliability.ood_detection import fit_ood_detector


class ModelLoadError(RuntimeError):
    """Raised when a model checkpoint or its metadata cannot be loaded or verified."""


@dataclass
class LoadedModelBundle:
    """Authoritative runtime bundle tied to a single saved Phase 3 checkpoint."""

    model_version: str
    checkpoint_path: Path
    estimator: Any
    metadata: dict[str, Any]
    input_modality: str
    feature_list: list[str]
    target_column: str
    target_mapping: dict[str, str]
    calibration_status: str
    ood_detector: Any | None
    train_background: pd.DataFrame | None


def load_runtime_model(
    model_id: str = "thermal_only__logistic_regression__seed42",
    *,
    root: str | Path = ".",
    fit_ood: bool = True,
) -> LoadedModelBundle:
    """Load a saved checkpoint and its exact feature/metadata contract."""
    r = Path(root)
    ckpt_path = r / "models" / "checkpoints" / f"{model_id}.joblib"
    meta_path = r / "models" / "metadata" / f"{model_id}.json"
    if not ckpt_path.is_file():
        raise ModelLoadError(f"Model checkpoint missing: {ckpt_path}")
    if not meta_path.is_file():
        raise ModelLoadError(f"Model metadata missing: {meta_path}")

    try:
        estimator = joblib.load(ckpt_path)
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ModelLoadError(f"Failed loading model bundle '{model_id}': {exc}") from exc

    features = list(metadata.get("feature_list", []))
    modality = str(metadata.get("input_modality", "unknown"))
    if not features or modality not in {"electrical_only", "thermal_only", "multimodal"}:
        raise ModelLoadError(f"Invalid metadata contract for '{model_id}'")

    ood_detector = None
    train_bg = None
    manifest_path = r / "reports" / "paired_population_manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            processed_path = r / manifest["processed_file"]
            if processed_path.is_file():
                df = pd.read_csv(processed_path)
                train_ids = set(metadata.get("train_sample_ids", []))
                train_df = df[df["sample_id"].isin(train_ids)]
                if not train_df.empty and set(features).issubset(train_df.columns):
                    train_bg = train_df[features].astype(float)
                    if fit_ood:
                        ood_detector = fit_ood_detector(train_bg, seed=int(metadata.get("random_seed", 42)))
        except Exception as exc:
            raise ModelLoadError(f"Failed preparing OOD/background state for '{model_id}': {exc}") from exc

    return LoadedModelBundle(
        model_version=model_id,
        checkpoint_path=ckpt_path,
        estimator=estimator,
        metadata=metadata,
        input_modality=modality,
        feature_list=features,
        target_column=str(metadata.get("target", "recorded_oti_alarm_or_trip")),
        target_mapping=dict(metadata.get("target_mapping", {"0": "no recorded OTI alarm or trip", "1": "recorded OTI alarm or trip"})),
        calibration_status="uncalibrated",
        ood_detector=ood_detector,
        train_background=train_bg,
    )
