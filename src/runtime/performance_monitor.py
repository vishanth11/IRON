"""Runtime stage-latency, throughput, CPU, and memory instrumentation."""
from __future__ import annotations

from dataclasses import dataclass, field
import os
import statistics
import time
import tracemalloc
from typing import Any

import numpy as np


def _process_rss_mb() -> float | None:
    """Return current process RSS in MB using psutil if installed or Windows/OS fallback."""
    try:
        import psutil  # type: ignore

        return float(psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0))
    except Exception:
        pass
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            k32.K32GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                wintypes.DWORD,
            ]
            k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
            handle = k32.GetCurrentProcess()
            if k32.K32GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                return float(pmc.WorkingSetSize / (1024.0 * 1024.0))
        except Exception:
            return None
    return None


@dataclass
class StepTiming:
    data_read_ms: float = 0.0
    buffer_window_ms: float = 0.0
    preprocessing_ms: float = 0.0
    inference_ms: float = 0.0
    postprocessing_ms: float = 0.0
    alert_ms: float = 0.0
    db_write_ms: float = 0.0
    end_to_end_ms: float = 0.0


class RuntimePerformanceMonitor:
    """Records per-stage replay latencies without misstating physical sensor throughput."""

    def __init__(self) -> None:
        self.timings: list[StepTiming] = []
        self.started_wall: float | None = None
        self.started_cpu: float | None = None
        self.error_count: int = 0
        if not tracemalloc.is_tracing():
            tracemalloc.start()

    def reset(self) -> None:
        self.timings.clear()
        self.started_wall = time.perf_counter()
        self.started_cpu = time.process_time()
        self.error_count = 0

    def start_run(self) -> None:
        if self.started_wall is None:
            self.started_wall = time.perf_counter()
            self.started_cpu = time.process_time()

    def record(self, timing: StepTiming) -> None:
        self.timings.append(timing)

    def record_error(self) -> None:
        self.error_count += 1

    @staticmethod
    def _stats(values: list[float]) -> dict[str, float]:
        if not values:
            return {"median_ms": 0.0, "p95_ms": 0.0, "mean_ms": 0.0, "max_ms": 0.0}
        return {
            "median_ms": float(statistics.median(values)),
            "p95_ms": float(np.percentile(values, 95)),
            "mean_ms": float(statistics.fmean(values)),
            "max_ms": float(max(values)),
        }

    def summary(
        self,
        *,
        windows_generated: int = 0,
        predictions_generated: int = 0,
        active_alerts: int = 0,
        queue_size: int = 0,
    ) -> dict[str, Any]:
        wall_elapsed = max(1e-6, time.perf_counter() - (self.started_wall or time.perf_counter()))
        cpu_elapsed = max(0.0, time.process_time() - (self.started_cpu or time.process_time()))
        n = len(self.timings)
        _, peak_traced_bytes = tracemalloc.get_traced_memory()
        return {
            "records_timed": n,
            "wall_elapsed_seconds": float(wall_elapsed),
            "cpu_time_seconds": float(cpu_elapsed),
            "cpu_utilization_approx_pct": float(min(100.0, 100.0 * cpu_elapsed / wall_elapsed)),
            "replay_records_per_second": float(n / wall_elapsed) if n else 0.0,
            "windows_per_minute": float(windows_generated / (wall_elapsed / 60.0)) if n else 0.0,
            "predictions_per_minute": float(predictions_generated / (wall_elapsed / 60.0)) if n else 0.0,
            "active_alert_count": int(active_alerts),
            "queue_size": int(queue_size),
            "processing_errors": int(self.error_count),
            "rss_memory_mb": _process_rss_mb(),
            "tracemalloc_peak_mb": float(peak_traced_bytes / (1024.0 * 1024.0)),
            "throughput_disclaimer": "Accelerated recorded-data replay throughput; not physical hardware acquisition rate.",
            "stages": {
                "data_read": self._stats([t.data_read_ms for t in self.timings]),
                "buffer_and_window": self._stats([t.buffer_window_ms for t in self.timings]),
                "preprocessing": self._stats([t.preprocessing_ms for t in self.timings]),
                "inference": self._stats([t.inference_ms for t in self.timings]),
                "reliability_postprocessing": self._stats([t.postprocessing_ms for t in self.timings]),
                "alert_processing": self._stats([t.alert_ms for t in self.timings]),
                "database_write": self._stats([t.db_write_ms for t in self.timings]),
                "end_to_end": self._stats([t.end_to_end_ms for t in self.timings]),
            },
        }
