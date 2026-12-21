"""Monotonic clock helpers for runtime timing measurements."""

from __future__ import annotations

import time


def now_ns() -> int:
    """Return current monotonic timestamp in nanoseconds."""
    return time.perf_counter_ns()


def elapsed_ms(start_ns: int, end_ns: int | None = None) -> float:
    """Return elapsed milliseconds between monotonic nanosecond timestamps."""
    stop = now_ns() if end_ns is None else end_ns
    return max(0.0, (stop - start_ns) / 1_000_000.0)
