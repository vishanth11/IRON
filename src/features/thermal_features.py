"""Thermal/condition feature facade with distinct numeric and indicator paths."""
from src.preprocessing.thermal import process_thermal


def extract_thermal_features(frame, continuous_columns=None, indicator_columns=None, rolling_window=3):
    return process_thermal(frame, continuous_columns=continuous_columns,
                           indicator_columns=indicator_columns, rolling_window=rolling_window)
