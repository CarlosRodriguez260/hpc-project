"""Per-stage timing helper (same interface as the baseline `timing.py`)."""

import time


def measure(stage: str, fn, *args, **kwargs):
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    elapsed = time.perf_counter() - t0
    return result, {stage: elapsed}
