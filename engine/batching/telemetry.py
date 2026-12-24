"""Bounded, thread-safe telemetry accumulator for the dynamic batch scheduler."""

from __future__ import annotations

import threading
from collections import deque

from engine.batching.contracts import BatchingConfig, BatchSchedulerMetrics

_WINDOW_SIZE = 1024


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 4)
    idx = (pct / 100.0) * (len(ordered) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * frac, 4)


class BatchSchedulerTelemetry:
    """Maintains bounded counters, histograms, and rolling latency windows."""

    def __init__(self, config: BatchingConfig, *, start_ns: int) -> None:
        self._config = config
        self._start_ns = start_ns
        self._lock = threading.Lock()
        self._submitted = 0
        self._completed = 0
        self._rejected = 0
        self._failed = 0
        self._cancelled = 0
        self._timed_out = 0
        self._memory_batch_reductions = 0
        self._memory_batch_rejections = 0
        self._batches_executed = 0
        self._samples_completed = 0
        self._batch_samples_total = 0
        self._batch_cap_total = 0
        self._batch_size_hist: dict[int, int] = {}
        self._queue_wait_ms: deque[float] = deque(maxlen=_WINDOW_SIZE)
        self._formation_ms: deque[float] = deque(maxlen=_WINDOW_SIZE)
        self._batch_exec_ms: deque[float] = deque(maxlen=_WINDOW_SIZE)
        self._request_latency_ms: deque[float] = deque(maxlen=_WINDOW_SIZE)

    def inc_submitted(self) -> None:
        with self._lock:
            self._submitted += 1

    def inc_rejected(self) -> None:
        with self._lock:
            self._rejected += 1

    def inc_cancelled(self) -> None:
        with self._lock:
            self._cancelled += 1

    def inc_timed_out(self) -> None:
        with self._lock:
            self._timed_out += 1

    def inc_failed(self) -> None:
        with self._lock:
            self._failed += 1

    def inc_memory_batch_reduction(self) -> None:
        with self._lock:
            self._memory_batch_reductions += 1

    def inc_memory_batch_rejection(self) -> None:
        with self._lock:
            self._memory_batch_rejections += 1

    def record_completed_request(
        self,
        *,
        sample_count: int,
        queue_wait_ms: float,
        latency_ms: float,
    ) -> None:
        with self._lock:
            self._completed += 1
            self._samples_completed += sample_count
            self._queue_wait_ms.append(max(0.0, queue_wait_ms))
            self._request_latency_ms.append(max(0.0, latency_ms))

    def record_batch_executed(
        self,
        *,
        batch_size: int,
        effective_max_batch_size: int,
        formation_ms: float,
        batch_exec_ms: float,
    ) -> None:
        with self._lock:
            self._batches_executed += 1
            self._batch_samples_total += batch_size
            self._batch_cap_total += max(1, effective_max_batch_size)
            self._batch_size_hist[batch_size] = self._batch_size_hist.get(batch_size, 0) + 1
            self._formation_ms.append(max(0.0, formation_ms))
            self._batch_exec_ms.append(max(0.0, batch_exec_ms))

    def snapshot(
        self,
        *,
        now_ns: int,
        queued_requests: int,
        queued_tensor_bytes: int,
        in_flight_batches: int,
        outstanding_requests: int,
    ) -> BatchSchedulerMetrics:
        with self._lock:
            uptime_s = max(1e-6, (now_ns - self._start_ns) / 1_000_000_000.0)
            mean_bs = (
                self._batch_samples_total / self._batches_executed
                if self._batches_executed > 0
                else 0.0
            )
            fill_ratio = (
                self._batch_samples_total / self._batch_cap_total
                if self._batch_cap_total > 0
                else 0.0
            )
            q_wait = list(self._queue_wait_ms)
            form = list(self._formation_ms)
            b_exec = list(self._batch_exec_ms)
            req_lat = list(self._request_latency_ms)
            return BatchSchedulerMetrics(
                enabled=self._config.enabled,
                submitted_requests=self._submitted,
                completed_requests=self._completed,
                rejected_requests=self._rejected,
                failed_requests=self._failed,
                cancelled_requests=self._cancelled,
                timed_out_requests=self._timed_out,
                outstanding_requests=outstanding_requests,
                queued_requests=queued_requests,
                queued_tensor_bytes=queued_tensor_bytes,
                in_flight_batches=in_flight_batches,
                total_batches_executed=self._batches_executed,
                total_samples_completed=self._samples_completed,
                mean_effective_batch_size=round(mean_bs, 3),
                batch_fill_ratio=round(fill_ratio, 4),
                batch_size_distribution=dict(sorted(self._batch_size_hist.items())),
                queue_wait_ms_p50=_percentile(q_wait, 50.0),
                queue_wait_ms_p95=_percentile(q_wait, 95.0),
                queue_wait_ms_p99=_percentile(q_wait, 99.0),
                batch_formation_ms_p50=_percentile(form, 50.0),
                batch_formation_ms_p95=_percentile(form, 95.0),
                batch_exec_ms_p50=_percentile(b_exec, 50.0),
                batch_exec_ms_p95=_percentile(b_exec, 95.0),
                request_latency_ms_p50=_percentile(req_lat, 50.0),
                request_latency_ms_p95=_percentile(req_lat, 95.0),
                request_latency_ms_p99=_percentile(req_lat, 99.0),
                requests_per_sec=round(self._completed / uptime_s, 3),
                samples_per_sec=round(self._samples_completed / uptime_s, 3),
                max_batch_size=self._config.max_batch_size,
                max_queue_delay_ms=self._config.max_queue_delay_ms,
                max_queue_requests=self._config.max_queue_requests,
                max_queue_tensor_bytes=self._config.max_queue_tensor_bytes,
                uptime_s=round(uptime_s, 3),
                memory_batch_reductions=self._memory_batch_reductions,
                memory_batch_rejections=self._memory_batch_rejections,
            )
