"""Opt-in, bounded, credential-free request-stage profiling and event-loop lag telemetry.

When disabled (the default), ``get_active_stage_record()`` returns ``None``
with a single ``ContextVar`` lookup and zero allocations or DB hooks.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from collections import deque
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import Any

_DEFAULT_MAX_SAMPLES = 4096

# Timing stages recorded in milliseconds (some overlap; documented in snapshot()).
STAGE_NAMES: tuple[str, ...] = (
    "total_ms",
    "body_read_ms",
    "binary_decode_ms",
    "input_validate_ms",
    "auth_total_ms",
    "auth_db_acquire_ms",
    "auth_jwt_ms",
    "auth_api_key_lookup_ms",
    "auth_verify_ms",
    "auth_owner_lookup_ms",
    "auth_last_used_update_ms",
    "auth_tx_commit_ms",
    "rate_limit_api_ms",
    "rate_limit_inference_ms",
    "meta_db_total_ms",
    "meta_db_acquire_ms",
    "model_lookup_ms",
    "deployment_route_ms",
    "version_lookup_ms",
    "artifact_lookup_ms",
    "validation_lookup_ms",
    "meta_tx_commit_ms",
    "eligibility_check_ms",
    "lease_acquire_ms",
    "runtime_total_ms",
    "scheduler_queue_ms",
    "worker_total_ms",
    "gpu_exec_ms",
    "worker_ipc_overhead_ms",
    "response_serialize_ms",
    "sql_exec_ms",
    "db_hold_ms",
)

# Mutually exclusive wall-time components used for stacked breakdown charts.
EXCLUSIVE_STAGES: tuple[str, ...] = (
    "auth_total_ms",
    "rate_limit_api_ms",
    "rate_limit_inference_ms",
    "body_read_ms",
    "binary_decode_ms",
    "input_validate_ms",
    "meta_db_total_ms",
    "eligibility_check_ms",
    "lease_acquire_ms",
    "scheduler_queue_ms",
    "worker_total_ms",
    "worker_ipc_overhead_ms",
    "response_serialize_ms",
)

_ACTIVE_STAGE: ContextVar[RequestStageRecord | None] = ContextVar(
    "infergrid_active_stage_record", default=None
)


def _pct(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (pct / 100.0) * (len(ordered) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo), 4)


@dataclass
class RequestStageRecord:
    """Mutable per-request stage timing and DB-counter record (no secrets or payloads)."""

    path: str = ""
    method: str = ""
    status_code: int = 0
    auth_method: str = ""
    batch_size: int = 0
    is_batched: bool = False
    metadata_cache_hit: bool | None = None
    validation_cache_hit: bool | None = None
    sql_queries: int = 0
    db_checkouts: int = 0
    tx_commits: int = 0
    tx_rollbacks: int = 0
    stages_ms: dict[str, float] = field(default_factory=dict)

    def add_ms(self, stage: str, elapsed_ms: float) -> None:
        if elapsed_ms < 0.0:
            elapsed_ms = 0.0
        self.stages_ms[stage] = self.stages_ms.get(stage, 0.0) + elapsed_ms

    def set_ms(self, stage: str, elapsed_ms: float) -> None:
        self.stages_ms[stage] = max(0.0, elapsed_ms)

    def record_sql(self, elapsed_ms: float) -> None:
        self.sql_queries += 1
        self.add_ms("sql_exec_ms", elapsed_ms)

    def record_db_checkout(self, acquire_ms: float, *, bucket: str | None = None) -> None:
        self.db_checkouts += 1
        if bucket == "auth":
            self.add_ms("auth_db_acquire_ms", acquire_ms)
        elif bucket == "meta":
            self.add_ms("meta_db_acquire_ms", acquire_ms)

    def record_db_hold(self, hold_ms: float) -> None:
        self.add_ms("db_hold_ms", hold_ms)

    def record_commit(self, elapsed_ms: float, *, bucket: str | None = None) -> None:
        self.tx_commits += 1
        if bucket == "auth":
            self.add_ms("auth_tx_commit_ms", elapsed_ms)
        elif bucket == "meta":
            self.add_ms("meta_tx_commit_ms", elapsed_ms)

    def record_rollback(self) -> None:
        self.tx_rollbacks += 1


def get_active_stage_record() -> RequestStageRecord | None:
    """Return the active per-request timing record, or ``None`` when profiling is off."""
    return _ACTIVE_STAGE.get()


def set_active_stage_record(record: RequestStageRecord | None) -> Token[RequestStageRecord | None]:
    return _ACTIVE_STAGE.set(record)


def reset_active_stage_record(token: Token[RequestStageRecord | None]) -> None:
    _ACTIVE_STAGE.reset(token)


class _NullTimer:
    __slots__ = ()

    def __enter__(self) -> None:
        return None

    def __exit__(self, *_exc: object) -> None:
        return None


_NULL_TIMER = _NullTimer()


class StageTimer:
    """Lightweight context manager recording elapsed ms into ``RequestStageRecord``."""

    __slots__ = ("_accumulate", "_rec", "_stage", "_t0")

    def __init__(self, rec: RequestStageRecord, stage: str, *, accumulate: bool = True) -> None:
        self._rec = rec
        self._stage = stage
        self._accumulate = accumulate
        self._t0 = 0.0

    def __enter__(self) -> None:
        self._t0 = time.perf_counter()

    def __exit__(self, *_exc: object) -> None:
        elapsed_ms = (time.perf_counter() - self._t0) * 1000.0
        if self._accumulate:
            self._rec.add_ms(self._stage, elapsed_ms)
        else:
            self._rec.set_ms(self._stage, elapsed_ms)


def time_stage(stage: str, *, accumulate: bool = True) -> StageTimer | _NullTimer:
    """Return a zero-cost no-op timer when profiling is disabled for this request."""
    rec = _ACTIVE_STAGE.get()
    if rec is None:
        return _NULL_TIMER
    return StageTimer(rec, stage, accumulate=accumulate)


class RequestProfiler:
    """Thread-safe bounded aggregator of per-request stage timing snapshots."""

    def __init__(self, *, max_samples: int = _DEFAULT_MAX_SAMPLES) -> None:
        self._lock = threading.Lock()
        self._max_samples = max_samples
        self._samples: deque[RequestStageRecord] = deque(maxlen=max_samples)
        self._total_recorded = 0

    def record(self, sample: RequestStageRecord) -> None:
        with self._lock:
            self._samples.append(sample)
            self._total_recorded += 1

    def reset(self) -> None:
        with self._lock:
            self._samples.clear()
            self._total_recorded = 0

    def snapshot(self, *, path_contains: str | None = None) -> dict[str, Any]:
        with self._lock:
            rows = list(self._samples)
            total_recorded = self._total_recorded
        if path_contains is not None:
            rows = [r for r in rows if path_contains in r.path]
        n = len(rows)
        stages_summary: dict[str, dict[str, float | int]] = {}
        for name in STAGE_NAMES:
            vals = [r.stages_ms[name] for r in rows if name in r.stages_ms]
            if vals:
                stages_summary[name] = {
                    "count": len(vals),
                    "mean_ms": round(sum(vals) / len(vals), 4),
                    "p50_ms": _pct(vals, 50.0),
                    "p95_ms": _pct(vals, 95.0),
                    "p99_ms": _pct(vals, 99.0),
                    "max_ms": round(max(vals), 4),
                }
        sql_counts = [float(r.sql_queries) for r in rows]
        checkout_counts = [float(r.db_checkouts) for r in rows]
        commit_counts = [float(r.tx_commits) for r in rows]
        meta_hits = [r.metadata_cache_hit for r in rows if r.metadata_cache_hit is not None]
        val_hits = [r.validation_cache_hit for r in rows if r.validation_cache_hit is not None]
        batch_sizes = [float(r.batch_size) for r in rows if r.batch_size > 0]
        return {
            "total_recorded": total_recorded,
            "window_samples": n,
            "sql_queries_per_req_mean": round(sum(sql_counts) / n, 3) if n else 0.0,
            "sql_queries_per_req_p50": _pct(sql_counts, 50.0),
            "sql_queries_per_req_p95": _pct(sql_counts, 95.0),
            "sql_queries_per_req_max": round(max(sql_counts), 1) if sql_counts else 0.0,
            "db_checkouts_per_req_mean": round(sum(checkout_counts) / n, 3) if n else 0.0,
            "tx_commits_per_req_mean": round(sum(commit_counts) / n, 3) if n else 0.0,
            "metadata_cache_samples": len(meta_hits),
            "metadata_cache_hit_ratio": (
                round(sum(1 for h in meta_hits if h) / len(meta_hits), 4) if meta_hits else None
            ),
            "validation_cache_samples": len(val_hits),
            "validation_cache_hit_ratio": (
                round(sum(1 for h in val_hits if h) / len(val_hits), 4) if val_hits else None
            ),
            "batch_size_mean": round(sum(batch_sizes) / len(batch_sizes), 3)
            if batch_sizes
            else 0.0,
            "stages": stages_summary,
            "exclusive_stages": list(EXCLUSIVE_STAGES),
        }


class EventLoopLagMonitor:
    """Samples asyncio event-loop scheduling lag at fixed intervals."""

    def __init__(
        self, *, interval_s: float = 0.01, max_samples: int = _DEFAULT_MAX_SAMPLES
    ) -> None:
        self._interval_s = interval_s
        self._samples_ms: deque[float] = deque(maxlen=max_samples)
        self._task: asyncio.Task[None] | None = None
        self._running = False

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._run(), name="event_loop_lag_monitor")

    async def stop(self) -> None:
        self._running = False
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    def reset(self) -> None:
        self._samples_ms.clear()

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        while self._running:
            expected = loop.time() + self._interval_s
            await asyncio.sleep(self._interval_s)
            lag_ms = max(0.0, (loop.time() - expected) * 1000.0)
            self._samples_ms.append(lag_ms)

    def snapshot(self) -> dict[str, float | int]:
        vals = list(self._samples_ms)
        return {
            "samples": len(vals),
            "mean_ms": round(sum(vals) / len(vals), 4) if vals else 0.0,
            "p50_ms": _pct(vals, 50.0),
            "p95_ms": _pct(vals, 95.0),
            "p99_ms": _pct(vals, 99.0),
            "max_ms": round(max(vals), 4) if vals else 0.0,
        }
