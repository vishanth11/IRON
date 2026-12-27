"""Serializable, comparable modality experiment records."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def create_experiment_manifest(*, experiment_id: str, modality: str, dataset_version: str | None,
                               sample_ids: list[str], target_definition: str | None,
                               feature_list: list[str], split_periods: dict[str, Any],
                               preprocessing_version: str, random_seed: int,
                               missing_data_policy: str) -> dict[str, Any]:
    if modality not in {"electrical", "thermal", "multimodal"}:
        raise ValueError("Unsupported modality")
    return {
        "experiment_id": experiment_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_modality": modality,
        "dataset_version": dataset_version,
        "sample_ids": sample_ids,
        "target_definition": target_definition,
        "feature_list": feature_list,
        "split_periods": split_periods,
        "preprocessing_version": preprocessing_version,
        "random_seed": random_seed,
        "missing_data_policy": missing_data_policy,
        "status": "configured_not_trained",
    }
