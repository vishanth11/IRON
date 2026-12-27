"""Cold-start, first-inference, and warmed single-sample inference latency benchmarks."""
from __future__ import annotations

import statistics
import time
from typing import Any, Callable

import numpy as np


def measure_inference_latency(
    load_fn: Callable[[], Any],
    predict_fn: Callable[[Any, Any], Any],
    single_input: Any,
    *,
    warmup: int = 20,
    repeats: int = 300,
) -> dict[str, float]:
    """Measure model-loading time, cold first inference, and warmed median/mean/p95/p99 latency."""
    t_load0 = time.perf_counter_ns()
    handle = load_fn()
    load_ms = (time.perf_counter_ns() - t_load0) / 1e6

    t_first0 = time.perf_counter_ns()
    predict_fn(handle, single_input)
    first_inf_ms = (time.perf_counter_ns() - t_first0) / 1e6

    for _ in range(max(1, warmup)):
        predict_fn(handle, single_input)

    samples_ms: list[float] = []
    for _ in range(max(10, repeats)):
        t0 = time.perf_counter_ns()
        predict_fn(handle, single_input)
        samples_ms.append((time.perf_counter_ns() - t0) / 1e6)

    return {
        "model_load_ms": float(load_ms),
        "first_inference_ms": float(first_inf_ms),
        "warm_median_ms": float(statistics.median(samples_ms)),
        "warm_mean_ms": float(statistics.fmean(samples_ms)),
        "warm_p95_ms": float(np.percentile(samples_ms, 95)),
        "warm_p99_ms": float(np.percentile(samples_ms, 99)),
        "repeats": int(repeats),
    }
