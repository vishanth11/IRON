"""Dataset and modality availability summaries."""


def modality_availability(frame, electrical_columns, thermal_columns):
    def state(columns):
        available = [c for c in columns if c in frame]
        if not available:
            return "missing", 0
        count = int(frame[available].notna().all(axis=1).sum())
        return ("available" if count else "invalid"), count
    electrical_state, electrical_count = state(electrical_columns)
    thermal_state, thermal_count = state(thermal_columns)
    paired = int(frame[[c for c in electrical_columns + thermal_columns if c in frame]].notna().all(axis=1).sum()) if electrical_state != "missing" and thermal_state != "missing" else 0
    return {"electrical": electrical_state, "electrical_complete_rows": electrical_count,
            "thermal": thermal_state, "thermal_complete_rows": thermal_count, "paired_rows": paired}
