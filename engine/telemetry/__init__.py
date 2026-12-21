"""Lightweight runtime telemetry helpers (timing and atomic counters)."""

from engine.telemetry.statistics import RuntimeCounters
from engine.telemetry.timing import elapsed_ms, now_ns

__all__ = ["RuntimeCounters", "elapsed_ms", "now_ns"]
