"""Latency, throughput, memory, and efficiency-comparison calculations."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from evaluation.contracts import EfficiencyMetrics


def _percentiles(values_ms: Sequence[float]) -> tuple[float, float, float, float]:
    if not values_ms:
        return 0.0, 0.0, 0.0, 0.0
    arr = np.asarray(values_ms, dtype=np.float64)
    return (
        float(np.quantile(arr, 0.50)),
        float(np.quantile(arr, 0.95)),
        float(np.quantile(arr, 0.99)),
        float(np.mean(arr)),
    )


def compute_efficiency_metrics(
    *,
    model_load_time_s: float,
    steady_state_elapsed_s: float,
    num_samples: int,
    top1_correct: int,
    batch_size: int,
    timing_method: str,
    model_only_batch_ms: Sequence[float],
    end_to_end_batch_ms: Sequence[float],
    data_load_batch_ms: Sequence[float],
    preprocess_batch_ms: Sequence[float],
    h2d_batch_ms: Sequence[float],
    d2h_batch_ms: Sequence[float],
    peak_gpu_allocated_mib: float | None = None,
    peak_gpu_reserved_mib: float | None = None,
    mean_cpu_util_pct: float | None = None,
    mean_gpu_util_pct: float | None = None,
) -> EfficiencyMetrics:
    """Aggregate raw per-batch timings into steady-state throughput and percentiles."""
    elapsed = max(steady_state_elapsed_s, 1e-12)
    ips = float(num_samples) / elapsed
    correct_per_sec = float(top1_correct) / elapsed

    m_p50, m_p95, m_p99, m_mean = _percentiles(model_only_batch_ms)
    e_p50, e_p95, e_p99, e_mean = _percentiles(end_to_end_batch_ms)

    return EfficiencyMetrics(
        model_load_time_s=float(model_load_time_s),
        steady_state_elapsed_s=float(steady_state_elapsed_s),
        num_samples=num_samples,
        batch_size=batch_size,
        timing_method=timing_method,
        images_per_sec=ips,
        correct_predictions_per_sec=correct_per_sec,
        model_only_p50_ms=m_p50,
        model_only_p95_ms=m_p95,
        model_only_p99_ms=m_p99,
        model_only_mean_ms=m_mean,
        end_to_end_p50_ms=e_p50,
        end_to_end_p95_ms=e_p95,
        end_to_end_p99_ms=e_p99,
        end_to_end_mean_ms=e_mean,
        mean_data_load_ms=float(np.mean(data_load_batch_ms)) if data_load_batch_ms else 0.0,
        mean_preprocess_ms=float(np.mean(preprocess_batch_ms)) if preprocess_batch_ms else 0.0,
        mean_h2d_ms=float(np.mean(h2d_batch_ms)) if h2d_batch_ms else 0.0,
        mean_d2h_ms=float(np.mean(d2h_batch_ms)) if d2h_batch_ms else 0.0,
        peak_gpu_allocated_mib=peak_gpu_allocated_mib,
        peak_gpu_reserved_mib=peak_gpu_reserved_mib,
        mean_cpu_util_pct=mean_cpu_util_pct,
        mean_gpu_util_pct=mean_gpu_util_pct,
    )


def compute_efficiency_comparison(
    reference: EfficiencyMetrics,
    candidate: EfficiencyMetrics,
) -> dict[str, float | None]:
    """Compute speedup, latency/VRAM reduction, and throughput improvement vs reference."""
    speedup: float | None = None
    lat_red: float | None = None
    if candidate.model_only_p50_ms > 0.0 and reference.model_only_p50_ms > 0.0:
        speedup = reference.model_only_p50_ms / candidate.model_only_p50_ms
        lat_red = (
            (reference.model_only_p50_ms - candidate.model_only_p50_ms)
            / reference.model_only_p50_ms
        ) * 100.0

    thr_imp: float | None = None
    if reference.images_per_sec > 0.0:
        thr_imp = (
            (candidate.images_per_sec - reference.images_per_sec) / reference.images_per_sec
        ) * 100.0

    vram_red: float | None = None
    if (
        reference.peak_gpu_allocated_mib is not None
        and reference.peak_gpu_allocated_mib > 0.0
        and candidate.peak_gpu_allocated_mib is not None
    ):
        vram_red = (
            (reference.peak_gpu_allocated_mib - candidate.peak_gpu_allocated_mib)
            / reference.peak_gpu_allocated_mib
        ) * 100.0

    return {
        "speedup": speedup,
        "latency_reduction_pct": lat_red,
        "throughput_improvement_pct": thr_imp,
        "vram_reduction_pct": vram_red,
    }
