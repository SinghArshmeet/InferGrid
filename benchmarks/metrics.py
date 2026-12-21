"""Pure-Python statistical and throughput calculations for benchmarks."""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass

EXPLORATORY_P99_MIN_SAMPLES = 100


@dataclass(frozen=True)
class LatencyStats:
    """Summary statistics over raw latency samples in milliseconds."""

    count: int
    min_ms: float
    max_ms: float
    mean_ms: float
    median_ms: float
    p90_ms: float
    p95_ms: float
    p99_ms: float
    std_ms: float
    cv: float
    p99_exploratory: bool


def percentile(sorted_values: Sequence[float], q: float) -> float:
    """Compute linear-interpolated percentile ``q`` in ``[0, 100]``.

    Matches NumPy's default ``method="linear"`` quantile definition without
    requiring NumPy so unit tests run inside the lightweight CPU CI environment.
    """
    if not sorted_values:
        raise ValueError("sorted_values must not be empty")
    if not (0.0 <= q <= 100.0):
        raise ValueError("percentile q must be between 0 and 100")

    n = len(sorted_values)
    if n == 1:
        return float(sorted_values[0])

    rank = (q / 100.0) * (n - 1)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return float(sorted_values[lower])
    fraction = rank - lower
    return float(sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * fraction)


def compute_latency_stats(samples_ms: Sequence[float]) -> LatencyStats:
    """Compute full latency distribution metrics from millisecond samples."""
    if not samples_ms:
        raise ValueError("samples_ms must not be empty")
    if any(not math.isfinite(x) or x < 0.0 for x in samples_ms):
        raise ValueError("all latency samples must be finite and non-negative")

    ordered = sorted(float(x) for x in samples_ms)
    count = len(ordered)
    mean_val = float(statistics.fmean(ordered))
    std_val = float(statistics.stdev(ordered)) if count >= 2 else 0.0
    cv_val = (std_val / mean_val) if mean_val > 0.0 else 0.0

    return LatencyStats(
        count=count,
        min_ms=ordered[0],
        max_ms=ordered[-1],
        mean_ms=mean_val,
        median_ms=percentile(ordered, 50.0),
        p90_ms=percentile(ordered, 90.0),
        p95_ms=percentile(ordered, 95.0),
        p99_ms=percentile(ordered, 99.0),
        std_ms=std_val,
        cv=cv_val,
        p99_exploratory=count < EXPLORATORY_P99_MIN_SAMPLES,
    )


def compute_throughput(
    total_samples: int,
    total_batches: int,
    total_elapsed_s: float,
) -> tuple[float, float]:
    """Return ``(samples_per_second, batches_per_second)`` for elapsed seconds."""
    if total_samples < 0 or total_batches < 0:
        raise ValueError("total_samples and total_batches must be non-negative")
    if not math.isfinite(total_elapsed_s) or total_elapsed_s <= 0.0:
        raise ValueError("total_elapsed_s must be finite and positive")
    return total_samples / total_elapsed_s, total_batches / total_elapsed_s


def compute_speedup(reference_ms: float, candidate_ms: float) -> float:
    """Return speedup factor ``reference_ms / candidate_ms``."""
    if not math.isfinite(reference_ms) or reference_ms <= 0.0:
        raise ValueError("reference_ms must be finite and positive")
    if not math.isfinite(candidate_ms) or candidate_ms <= 0.0:
        raise ValueError("candidate_ms must be finite and positive")
    return reference_ms / candidate_ms
