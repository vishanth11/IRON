"""Batch and single-sample CPU throughput benchmarking."""
from __future__ import annotations

import time
from typing import Any, Callable


def measure_throughput(
    predict_fn: Callable[[Any], Any],
    batch_input: Any,
    *,
    batch_size: int,
    repeats: int = 100,
) -> dict[str, float]:
    """Measure predictions per second for a fixed input batch."""
    predict_fn(batch_input)
    t0 = time.perf_counter()
    for _ in range(max(1, repeats)):
        predict_fn(batch_input)
    elapsed = max(1e-9, time.perf_counter() - t0)
    total_samples = batch_size * max(1, repeats)
    return {
        "batch_size": int(batch_size),
        "repeats": int(repeats),
        "elapsed_seconds": float(elapsed),
        "samples_per_second": float(total_samples / elapsed),
    }
