"""CPU-time and environment benchmark helpers (never claims energy without hardware meters)."""
from __future__ import annotations

import os
import platform
import time
from typing import Any, Callable


def get_environment_identity() -> dict[str, Any]:
    """Record explicit development host specs so measurements are never mislabeled as Pi 5."""
    return {
        "environment_label": "Development workstation (Windows CPU)",
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "logical_cpu_count": os.cpu_count(),
        "energy_measurement_status": "unavailable_no_physical_power_meter",
    }


def measure_cpu_utilization(fn: Callable[[], Any], *, iterations: int = 200) -> dict[str, float]:
    """Measure process CPU seconds vs wall seconds over repeated work."""
    w0 = time.perf_counter()
    c0 = time.process_time()
    for _ in range(max(1, iterations)):
        fn()
    wall_s = max(1e-9, time.perf_counter() - w0)
    cpu_s = max(0.0, time.process_time() - c0)
    return {
        "wall_seconds": float(wall_s),
        "cpu_seconds": float(cpu_s),
        "cpu_utilization_pct": float(min(100.0, 100.0 * cpu_s / wall_s)),
    }
