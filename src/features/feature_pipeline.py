"""Consistent modality-specific feature construction."""
from __future__ import annotations

from src.features.electrical_features import extract_electrical_features
from src.features.thermal_features import extract_thermal_features


def build_modality_features(frame, modality: str, *, electrical_columns=None,
                            thermal_columns=None, indicator_columns=None):
    if modality == "electrical":
        return extract_electrical_features(frame, electrical_columns or [])
    if modality == "thermal":
        return extract_thermal_features(frame, continuous_columns=thermal_columns or [],
                                        indicator_columns=indicator_columns or [])
    if modality == "multimodal":
        electrical = extract_electrical_features(frame, electrical_columns or [])
        thermal = extract_thermal_features(frame, continuous_columns=thermal_columns or [],
                                           indicator_columns=indicator_columns or [])
        return electrical.join(thermal, how="inner")
    raise ValueError(f"Unknown modality: {modality}")
