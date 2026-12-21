"""Synchronized CPU and CUDA timing utilities."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TimingResult:
    """Raw per-iteration latency samples and total elapsed wall-clock duration."""

    latencies_ms: list[float]
    total_elapsed_s: float
    method: str


def measure_cpu(
    fn: Callable[[], Any],
    warmup_iterations: int,
    measured_iterations: int,
) -> TimingResult:
    """Measure synchronous CPU execution using ``time.perf_counter_ns()``."""
    if warmup_iterations < 0 or measured_iterations <= 0:
        raise ValueError("warmup must be >= 0 and measured_iterations must be > 0")

    for _ in range(warmup_iterations):
        fn()

    samples_ms: list[float] = []
    suite_start = time.perf_counter_ns()
    for _ in range(measured_iterations):
        start = time.perf_counter_ns()
        fn()
        end = time.perf_counter_ns()
        samples_ms.append((end - start) / 1_000_000.0)
    suite_end = time.perf_counter_ns()

    return TimingResult(
        latencies_ms=samples_ms,
        total_elapsed_s=(suite_end - suite_start) / 1_000_000_000.0,
        method="perf_counter_ns",
    )


def measure_cuda_model_only(
    fn: Callable[[], Any],
    warmup_iterations: int,
    measured_iterations: int,
) -> TimingResult:
    """Measure device-resident GPU execution using ``torch.cuda.Event``.

    Records start and end events around each iteration without synchronizing
    mid-loop, then synchronizes once after the loop finishes to collect exact
    GPU kernel timings and wall-clock throughput duration.
    """
    import torch

    if warmup_iterations < 0 or measured_iterations <= 0:
        raise ValueError("warmup must be >= 0 and measured_iterations must be > 0")

    for _ in range(warmup_iterations):
        fn()
    torch.cuda.synchronize()

    starts = [
        torch.cuda.Event(enable_timing=True)  # type: ignore[no-untyped-call]
        for _ in range(measured_iterations)
    ]
    ends = [
        torch.cuda.Event(enable_timing=True)  # type: ignore[no-untyped-call]
        for _ in range(measured_iterations)
    ]

    suite_start_evt = torch.cuda.Event(enable_timing=True)  # type: ignore[no-untyped-call]
    suite_end_evt = torch.cuda.Event(enable_timing=True)  # type: ignore[no-untyped-call]

    suite_start_evt.record()
    for i in range(measured_iterations):
        starts[i].record()
        fn()
        ends[i].record()
    suite_end_evt.record()

    torch.cuda.synchronize()

    samples_ms = [float(starts[i].elapsed_time(ends[i])) for i in range(measured_iterations)]
    total_elapsed_s = float(suite_start_evt.elapsed_time(suite_end_evt)) / 1000.0

    return TimingResult(
        latencies_ms=samples_ms,
        total_elapsed_s=total_elapsed_s,
        method="cuda_event",
    )


def measure_cuda_end_to_end(
    fn: Callable[[], Any],
    warmup_iterations: int,
    measured_iterations: int,
) -> TimingResult:
    """Measure synchronized H2D + inference + D2H wall-clock pipeline latency."""
    import torch

    if warmup_iterations < 0 or measured_iterations <= 0:
        raise ValueError("warmup must be >= 0 and measured_iterations must be > 0")

    for _ in range(warmup_iterations):
        fn()
    torch.cuda.synchronize()

    samples_ms: list[float] = []
    suite_start = time.perf_counter_ns()
    for _ in range(measured_iterations):
        start = time.perf_counter_ns()
        fn()
        torch.cuda.synchronize()
        end = time.perf_counter_ns()
        samples_ms.append((end - start) / 1_000_000.0)
    suite_end = time.perf_counter_ns()

    return TimingResult(
        latencies_ms=samples_ms,
        total_elapsed_s=(suite_end - suite_start) / 1_000_000_000.0,
        method="synchronized_wall_clock",
    )
