"""Dashboard bridge for Phase 7 Hardware Monitoring Center."""
from __future__ import annotations

from pathlib import Path
import threading
from typing import Any

import pandas as pd

from src.acquisition.esp32_client import SimulatedHardwareTestSource
from src.runtime.hardware_pipeline import HardwareAcquisitionPipeline


class HardwareDashboardBridge:
    """Keeps hardware/test acquisition state separated from Streamlit reruns."""

    def __init__(self, *, root: str | Path = ".") -> None:
        self.root = Path(root)
        self.pipeline = HardwareAcquisitionPipeline(root=self.root, operating_mode="synthetic_test")
        self.sim_source = SimulatedHardwareTestSource()
        self.seq_counter = 0

    def step_simulated_bench_packet(
        self,
        *,
        voltage_v: float = 12.0,
        current_a: float = 0.5,
        surface_temp_c: float = 31.5,
        ambient_temp_c: float = 25.0,
        disconnected_channel: str | None = None,
    ) -> dict[str, Any]:
        self.seq_counter += 1
        frame = self.sim_source.generate_test_frame(
            sequence_number=self.seq_counter,
            voltage_v=voltage_v,
            current_a=current_a,
            surface_temp_c=surface_temp_c,
            ambient_temp_c=ambient_temp_c,
            disconnected_channel=disconnected_channel,
        )
        return self.pipeline.ingest_esp32_frame(frame, self.sim_source)

    def status_snapshot(self) -> dict[str, Any]:
        return {
            "operating_mode": self.pipeline.operating_mode,
            "session_id": self.pipeline.session_id,
            "health": self.pipeline.health.snapshot(storage_path=self.root),
            "compatibility": self.pipeline.latest_compatibility,
            "ai_result": self.pipeline.latest_inference,
            "active_hardware_alerts": self.pipeline.db.get_alerts(
                session_id=self.pipeline.session_id, active_only=True, limit=100
            ),
        }

    def recent_measurements_frame(self) -> pd.DataFrame:
        rows = self.pipeline.db.get_hardware_measurements(session_id=self.pipeline.session_id, limit=200)
        return pd.DataFrame(rows)


_HW_LOCK = threading.Lock()
_HW_BRIDGE: HardwareDashboardBridge | None = None


def get_shared_hardware_bridge(root: str | Path = ".") -> HardwareDashboardBridge:
    global _HW_BRIDGE
    with _HW_LOCK:
        if _HW_BRIDGE is None:
            _HW_BRIDGE = HardwareDashboardBridge(root=root)
        return _HW_BRIDGE
