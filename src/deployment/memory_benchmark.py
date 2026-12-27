"""Memory footprint benchmarking using tracemalloc and OS process RSS."""
from __future__ import annotations

import tracemalloc
from typing import Any, Callable

from src.runtime.performance_monitor import _process_rss_mb


def measure_memory_footprint(
    fn: Callable[[], Any],
) -> dict[str, float | None]:
    """Measure Python allocation delta/peak and process RSS around an operation."""
    rss_before = _process_rss_mb()
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    tracemalloc.reset_peak()
    cur_before, _ = tracemalloc.get_traced_memory()
    fn()
    cur_after, peak_bytes = tracemalloc.get_traced_memory()
    rss_after = _process_rss_mb()
    return {
        "traced_delta_kb": float((cur_after - cur_before) / 1024.0),
        "traced_peak_kb": float(peak_bytes / 1024.0),
        "rss_before_mb": rss_before,
        "rss_after_mb": rss_after,
    }
