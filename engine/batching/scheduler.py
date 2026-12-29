"""Asynchronous, bounded, starvation-resistant dynamic batching scheduler."""

from __future__ import annotations

import asyncio
import contextlib
import math
import threading
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import Any

from engine.batching.contracts import (
    BatchCompatibilityKey,
    BatchingConfig,
    BatchSchedulerMetrics,
    QueuedInferenceRequest,
    ScheduledBatch,
)
from engine.batching.telemetry import BatchSchedulerTelemetry
from engine.contracts.configuration import ExecutionMode, ModelSpec, PrecisionKind
from engine.contracts.native_exec import CompactTopKOutput
from engine.contracts.requests import InferenceRequest, TensorPayload
from engine.contracts.responses import InferenceResponse, InferenceTiming
from engine.runtime.exceptions import EngineError, EngineErrorCode
from engine.runtime.precision import (
    ArtifactBatchValidationSnapshot,
    enforce_artifact_batch_eligibility,
    enforce_native_exec_eligibility,
    format_execution_config_signature,
)
from engine.runtime.validation import validate_input_payload
from engine.workers.protocol import MAX_FRAME_BYTES

_IPC_HEADER_MARGIN_BYTES = 1024 * 1024  # 1 MiB margin for JSON headers
_STARVATION_SKIP_LIMIT = 4

BatchExecutorFn = Callable[..., Awaitable[InferenceResponse]]
SnapshotProviderFn = Callable[[str], ArtifactBatchValidationSnapshot | None]
WorkerSlotCheckFn = Callable[[], bool]
MemoryBudgetCheckFn = Callable[[BatchCompatibilityKey, ModelSpec, int, int], tuple[bool, str]]
MemoryReserveFn = Callable[[BatchCompatibilityKey, ModelSpec, int, int, str], tuple[bool, str]]
MemoryReleaseFn = Callable[[str], None]


def _default_clock_ns() -> int:
    return time.monotonic_ns()


class DynamicBatchScheduler:
    """Aggregates compatible async inference requests without holding locks during GPU work.

    Design properties:
    - Exact compatibility isolation via ``BatchCompatibilityKey``.
    - FIFO ordering inside each compatible queue; no splitting of individual requests.
    - Fair, starvation-resistant scheduling across queues (deadline urgency + round-robin).
    - Zero busy-polling: sleeps on an event until the next enqueue or earliest deadline.
    - Validates final aggregate batch size against precision eligibility and IPC limits.
    - Separates caller cancellation from worker execution ownership: cancelling one caller
      never cancels unrelated requests in the same batch and never leaks leases.
    """

    def __init__(
        self,
        config: BatchingConfig,
        executor: BatchExecutorFn,
        *,
        clock_ns: Callable[[], int] | None = None,
        snapshot_provider: SnapshotProviderFn | None = None,
        worker_slot_available: WorkerSlotCheckFn | None = None,
        memory_budget_check: MemoryBudgetCheckFn | None = None,
        memory_reserve_fn: MemoryReserveFn | None = None,
        memory_release_fn: MemoryReleaseFn | None = None,
        max_frame_bytes: int = MAX_FRAME_BYTES,
        has_execution_hook: bool = False,
    ) -> None:
        self._config = config
        self._executor = executor
        self._clock_ns = clock_ns if clock_ns is not None else _default_clock_ns
        self._snapshot_provider = snapshot_provider
        self._worker_slot_available = worker_slot_available
        self._memory_budget_check = memory_budget_check
        self._memory_reserve_fn = memory_reserve_fn
        self._memory_release_fn = memory_release_fn
        self._max_frame_bytes = max_frame_bytes
        self._has_execution_hook = has_execution_hook
        self._state_lock = threading.Lock()
        self._telemetry = BatchSchedulerTelemetry(config, start_ns=self._clock_ns())

        self._queues: dict[BatchCompatibilityKey, deque[QueuedInferenceRequest]] = {}
        self._queue_order: list[BatchCompatibilityKey] = []
        self._skip_counts: dict[BatchCompatibilityKey, int] = {}
        self._last_dispatched_idx = -1

        self._queued_requests = 0
        self._queued_bytes = 0
        self._queued_by_runtime_key: dict[str, int] = {}
        self._in_flight_by_runtime_key: dict[str, int] = {}
        self._in_flight_batches = 0
        self._outstanding_requests = 0
        self._active_request_ids: set[str] = set()

        self._wakeup = asyncio.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._dispatcher_task: asyncio.Task[None] | None = None
        self._batch_tasks: set[asyncio.Task[None]] = set()
        self._started = False
        self._closing = False

    @property
    def config(self) -> BatchingConfig:
        return self._config

    @property
    def is_running(self) -> bool:
        return self._started and not self._closing

    def start(self) -> None:
        """Start the background dispatcher task inside the running event loop."""
        loop = asyncio.get_running_loop()
        if self._started and not self._closing and self._loop is loop:
            return
        self._loop = loop
        self._closing = False
        self._started = True
        self._wakeup = asyncio.Event()
        self._dispatcher_task = loop.create_task(
            self._dispatch_loop(), name="infergrid-dynamic-batcher"
        )

    def notify(self) -> None:
        """Wake the dispatcher loop promptly (e.g., after a worker slot frees or clock advance)."""
        if self._started and not self._closing:
            self._wakeup.set()

    def active_requests_for_key(self, runtime_key: str) -> int:
        """Return total queued + in-flight requests owned by ``runtime_key``."""
        return self._queued_by_runtime_key.get(runtime_key, 0) + self._in_flight_by_runtime_key.get(
            runtime_key, 0
        )

    def queued_requests_for_key(self, runtime_key: str) -> int:
        """Return queued requests waiting for batch formation for ``runtime_key``."""
        return self._queued_by_runtime_key.get(runtime_key, 0)

    def metrics(self) -> BatchSchedulerMetrics:
        """Return a bounded, point-in-time snapshot of scheduler telemetry."""
        return self._telemetry.snapshot(
            now_ns=self._clock_ns(),
            queued_requests=self._queued_requests,
            queued_tensor_bytes=self._queued_bytes,
            in_flight_batches=self._in_flight_batches,
            outstanding_requests=self._outstanding_requests,
        )

    async def submit(
        self,
        request: InferenceRequest,
        spec: ModelSpec,
        *,
        admission_ns: int | None = None,
        timeout_s: float | None = None,
        on_execution_complete: Callable[[], None] | None = None,
    ) -> InferenceResponse:
        """Admit a validated request into its compatible batch queue and await result."""
        if self._closing:
            self._telemetry.inc_rejected()
            raise EngineError(
                EngineErrorCode.SCHEDULER_UNAVAILABLE,
                "Dynamic batch scheduler is shutting down.",
                retryable=True,
            )
        if not self._started or self._loop is None or self._loop is not asyncio.get_running_loop():
            self.start()

        now = self._clock_ns()
        eff_admission_ns = admission_ns if admission_ns is not None else now
        req_id = request.request_id
        req_bytes = request.tensor.byte_size

        if req_id in self._active_request_ids:
            self._telemetry.inc_rejected()
            raise EngineError(
                EngineErrorCode.DUPLICATE_REQUEST_ID,
                f"Duplicate active request_id '{req_id}'.",
            )

        compat_key = BatchCompatibilityKey.from_spec_and_request(spec, request)
        eff_native = request.native_exec if request.native_exec is not None else spec.native_exec
        eff_mode_req = (
            request.execution_mode
            if request.execution_mode is not None
            else spec.backend_config.precision.execution_mode
        )
        out_cls = (
            int(spec.output_spec.shape[-1])
            if spec.output_spec.shape and spec.output_spec.shape[-1] > 0
            else 0
        )
        try:
            enforce_native_exec_eligibility(
                spec_backend=spec.backend_config.backend.value,
                device=spec.backend_config.device,
                precision=spec.backend_config.precision.requested,
                allow_tf32=spec.backend_config.precision.allow_tf32,
                normalize_input=spec.normalize_input,
                spec_input_mean=spec.input_mean,
                spec_input_std=spec.input_std,
                spec_output_classes=out_cls,
                native_exec=eff_native,
                execution_mode=eff_mode_req,
            )
            if eff_native is not None and eff_native.is_accelerated:
                validate_input_payload(spec, request.tensor, native_exec=eff_native)
        except EngineError:
            self._telemetry.inc_rejected()
            raise

        # Resolve latest validation snapshot before admission so stale approvals cannot queue.
        live_snap = (
            self._snapshot_provider(spec.identity.key)
            if self._snapshot_provider is not None
            else spec.validation_snapshot
        )
        effective_spec = (
            replace(spec, validation_snapshot=live_snap)
            if live_snap is not spec.validation_snapshot
            else spec
        )

        # Validate that this individual request fits batch/frame/precision limits on its own.
        self._check_prefix_eligibility(
            compat_key=compat_key,
            spec=effective_spec,
            snapshots=(live_snap,),
            total_samples=int(request.tensor.shape[0]),
            total_input_bytes=req_bytes,
        )

        # Enforce global and per-key bounded queue limits before accepting.
        if self._queued_requests >= self._config.max_queue_requests:
            self._telemetry.inc_rejected()
            raise EngineError(
                EngineErrorCode.QUEUE_FULL,
                f"Batch scheduler queue full (limit={self._config.max_queue_requests}).",
                retryable=True,
            )
        per_key_cap = self._config.max_queue_requests_per_key
        if per_key_cap is not None and len(self._queues.get(compat_key, ())) >= per_key_cap:
            self._telemetry.inc_rejected()
            raise EngineError(
                EngineErrorCode.QUEUE_FULL,
                f"Compatible batch queue full (per-key limit={per_key_cap}).",
                retryable=True,
            )
        if self._queued_bytes + req_bytes > self._config.max_queue_tensor_bytes:
            self._telemetry.inc_rejected()
            raise EngineError(
                EngineErrorCode.QUEUE_MEMORY_EXCEEDED,
                "Batch scheduler tensor byte budget exceeded "
                f"({self._queued_bytes + req_bytes} > {self._config.max_queue_tensor_bytes}).",
                retryable=True,
            )

        effective_timeout_s = (
            timeout_s
            if timeout_s is not None
            else (request.deadline_ms / 1000.0 if request.deadline_ms is not None else None)
        )
        req_deadline_ns = (
            now + int(effective_timeout_s * 1_000_000_000)
            if effective_timeout_s is not None
            else None
        )
        batch_deadline_ns = now + int(self._config.max_queue_delay_ms * 1_000_000)

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[InferenceResponse] = loop.create_future()
        item = QueuedInferenceRequest(
            request=request,
            spec=effective_spec,
            compat_key=compat_key,
            admission_ns=eff_admission_ns,
            enqueued_ns=now,
            batch_deadline_ns=batch_deadline_ns,
            request_deadline_ns=req_deadline_ns,
            future=fut,
            on_execution_complete=on_execution_complete,
            validation_snapshot=live_snap,
        )

        q = self._queues.get(compat_key)
        if q is None:
            q = deque()
            self._queues[compat_key] = q
            self._queue_order.append(compat_key)
            self._skip_counts[compat_key] = 0
        q.append(item)

        self._active_request_ids.add(req_id)
        self._queued_requests += 1
        self._queued_bytes += req_bytes
        self._outstanding_requests += 1
        rkey = compat_key.runtime_key
        self._queued_by_runtime_key[rkey] = self._queued_by_runtime_key.get(rkey, 0) + 1
        self._telemetry.inc_submitted()

        self._wakeup.set()

        try:
            if effective_timeout_s is not None:
                return await asyncio.wait_for(asyncio.shield(fut), timeout=effective_timeout_s)
            return await asyncio.shield(fut)
        except TimeoutError as exc:
            self._handle_caller_abort(item, is_timeout=True)
            raise EngineError(
                EngineErrorCode.REQUEST_TIMEOUT,
                f"Request '{req_id}' timed out after {effective_timeout_s:.3f}s.",
                retryable=True,
            ) from exc
        except asyncio.CancelledError:
            self._handle_caller_abort(item, is_timeout=False)
            raise

    def _handle_caller_abort(self, item: QueuedInferenceRequest, *, is_timeout: bool) -> None:
        """Cancel caller wait immediately; only release exec lease if still queued."""
        # If the item is still waiting in its queue, remove it and release immediately.
        q = self._queues.get(item.compat_key)
        removed_from_queue = False
        if q is not None and not item.cancelled_before_dispatch:
            try:
                q.remove(item)
                removed_from_queue = True
            except ValueError:
                removed_from_queue = False

        if removed_from_queue:
            item.cancelled_before_dispatch = True
            self._decrement_queued(item)
            self._active_request_ids.discard(item.request.request_id)
            self._outstanding_requests = max(0, self._outstanding_requests - 1)
            if is_timeout:
                self._telemetry.inc_timed_out()
            else:
                self._telemetry.inc_cancelled()
            if not item.future.done():
                item.future.cancel()
            item.fire_exec_complete_once()
            if q is not None and not q:
                self._prune_empty_queue(item.compat_key)
            self._wakeup.set()
            return

        # Already dispatched in a batch: do NOT cancel siblings or release exec lease yet!
        if not item.future.done():
            item.future.cancel()
        if is_timeout:
            self._telemetry.inc_timed_out()
        else:
            self._telemetry.inc_cancelled()

    def _decrement_queued(self, item: QueuedInferenceRequest) -> None:
        self._queued_requests = max(0, self._queued_requests - 1)
        self._queued_bytes = max(0, self._queued_bytes - item.bytes_size)
        rkey = item.compat_key.runtime_key
        rem = self._queued_by_runtime_key.get(rkey, 0) - 1
        if rem <= 0:
            self._queued_by_runtime_key.pop(rkey, None)
        else:
            self._queued_by_runtime_key[rkey] = rem

    def _increment_in_flight(self, runtime_key: str, count: int) -> None:
        self._in_flight_by_runtime_key[runtime_key] = (
            self._in_flight_by_runtime_key.get(runtime_key, 0) + count
        )

    def _decrement_in_flight(self, runtime_key: str, count: int) -> None:
        rem = self._in_flight_by_runtime_key.get(runtime_key, 0) - count
        if rem <= 0:
            self._in_flight_by_runtime_key.pop(runtime_key, None)
        else:
            self._in_flight_by_runtime_key[runtime_key] = rem

    def _prune_empty_queue(self, key: BatchCompatibilityKey) -> None:
        q = self._queues.get(key)
        if q is not None and len(q) == 0:
            self._queues.pop(key, None)
            self._skip_counts.pop(key, None)
            with contextlib.suppress(ValueError):
                idx = self._queue_order.index(key)
                self._queue_order.pop(idx)
                if idx <= self._last_dispatched_idx:
                    self._last_dispatched_idx -= 1

    def _output_frame_bytes(self, compat_key: BatchCompatibilityKey, batch_size: int) -> int:
        if compat_key.output_mode == "topk_probs_indices" and compat_key.top_k is not None:
            return batch_size * int(compat_key.top_k) * 12
        elems_per_sample = (
            math.prod(compat_key.output_non_batch_shape) if compat_key.output_non_batch_shape else 1
        )
        return batch_size * elems_per_sample * compat_key.output_dtype.itemsize

    def _check_prefix_eligibility(
        self,
        *,
        compat_key: BatchCompatibilityKey,
        spec: ModelSpec,
        snapshots: tuple[ArtifactBatchValidationSnapshot | None, ...],
        total_samples: int,
        total_input_bytes: int,
    ) -> None:
        effective_max = min(self._config.max_batch_size, spec.max_batch_size)
        if total_samples > effective_max:
            raise EngineError(
                EngineErrorCode.INVALID_SHAPE,
                f"Batch size {total_samples} exceeds max_batch_size {effective_max}.",
            )
        if total_input_bytes > spec.max_input_bytes:
            raise EngineError(
                EngineErrorCode.INVALID_INPUT,
                f"Aggregate input size ({total_input_bytes} bytes) exceeds "
                f"max_input_bytes ({spec.max_input_bytes} bytes).",
            )
        frame_budget = max(1, self._max_frame_bytes - _IPC_HEADER_MARGIN_BYTES)
        if total_input_bytes > frame_budget:
            raise EngineError(
                EngineErrorCode.INVALID_INPUT,
                f"Aggregate input frame ({total_input_bytes} bytes) exceeds IPC limit.",
            )
        out_bytes = self._output_frame_bytes(compat_key, total_samples)
        if out_bytes > frame_budget:
            raise EngineError(
                EngineErrorCode.INVALID_INPUT,
                f"Estimated aggregate output frame ({out_bytes} bytes) exceeds IPC limit.",
            )

        cfg = spec.backend_config
        eff_mode = ExecutionMode(compat_key.execution_mode)
        base_sig = (
            f"({','.join(str(d) for d in spec.input_spec.shape)}):{spec.input_spec.dtype.value}"
        )
        expected_sig = format_execution_config_signature(
            input_signature=base_sig,
            backend=cfg.backend.value,
            device_type=cfg.device.value,
            allow_tf32=cfg.precision.allow_tf32,
            onnx_graph_opt_level=cfg.onnx_graph_opt_level,
            onnx_enable_io_binding=cfg.onnx_enable_io_binding,
            onnx_cudnn_conv_algo_search=cfg.onnx_cudnn_conv_algo_search,
            trt_engine_sha256=cfg.artifact_sha256,
            trt_profile_id=cfg.trt_profile_id,
            trt_builder_opt_level=cfg.trt_builder_opt_level,
            trt_fp16_io=cfg.trt_fp16_io,
            normalize_input=spec.normalize_input,
            input_mean=spec.input_mean,
            input_std=spec.input_std,
        )
        seen_snaps: set[int] = set()
        for snap in snapshots:
            sid = id(snap)
            if sid in seen_snaps:
                continue
            seen_snaps.add(sid)
            enforce_artifact_batch_eligibility(
                snapshot=snap,
                architecture=spec.architecture,
                model_id=spec.identity.model_id,
                model_version=spec.identity.version,
                artifact_sha256=cfg.artifact_sha256,
                device=cfg.device,
                precision=cfg.precision.requested,
                batch_size=total_samples,
                execution_mode=eff_mode,
                expected_input_signature=expected_sig,
                expected_backend=cfg.backend.value,
            )

    def _purge_expired_items(self, now_ns: int) -> None:
        """Fail and remove any queued request whose individual deadline already expired."""
        for key in list(self._queue_order):
            q = self._queues.get(key)
            if not q:
                self._prune_empty_queue(key)
                continue
            kept: deque[QueuedInferenceRequest] = deque()
            for item in q:
                if item.request_deadline_ns is not None and item.request_deadline_ns <= now_ns:
                    self._decrement_queued(item)
                    self._active_request_ids.discard(item.request.request_id)
                    self._outstanding_requests = max(0, self._outstanding_requests - 1)
                    self._telemetry.inc_timed_out()
                    if not item.future.done():
                        item.future.set_exception(
                            EngineError(
                                EngineErrorCode.REQUEST_TIMEOUT,
                                f"Request '{item.request.request_id}' expired in batch queue.",
                                retryable=True,
                            )
                        )
                    item.fire_exec_complete_once()
                else:
                    kept.append(item)
            self._queues[key] = kept
            if not kept:
                self._prune_empty_queue(key)

    def _plan_queue_batch(
        self,
        key: BatchCompatibilityKey,
        now_ns: int,
    ) -> tuple[bool, int, str, EngineError | None]:
        """Evaluate whether a compatible queue is ready to dispatch a FIFO prefix.

        Returns ``(ready, prefix_len, trigger_reason, head_error)``.
        If ``head_error`` is set, the head item itself is ineligible and must be
        rejected immediately without blocking subsequent compatible requests.
        """
        q = self._queues.get(key)
        if not q:
            return False, 0, "", None

        head = q[0]
        live_head_snap = (
            self._snapshot_provider(key.runtime_key)
            if self._snapshot_provider is not None
            else head.validation_snapshot
        )
        head_spec = (
            replace(head.spec, validation_snapshot=live_head_snap)
            if live_head_snap is not head.validation_snapshot
            else head.spec
        )
        effective_max = min(self._config.max_batch_size, head_spec.max_batch_size)
        pref_set = {p for p in self._config.preferred_batch_sizes if p <= effective_max}

        items_list = list(q)
        total_samples = 0
        total_bytes = 0
        snaps: list[ArtifactBatchValidationSnapshot | None] = []
        eligible_prefixes: list[tuple[int, int]] = []  # (prefix_len, total_samples)
        stopped_by_cap = False
        stopped_by_ineligibility = False
        stopped_by_memory = False

        for idx, item in enumerate(items_list):
            next_samples = total_samples + item.sample_count
            next_bytes = total_bytes + item.bytes_size
            cur_snap = (
                self._snapshot_provider(key.runtime_key)
                if self._snapshot_provider is not None
                else item.validation_snapshot
            )
            if next_samples > effective_max or next_bytes > head_spec.max_input_bytes:
                stopped_by_cap = True
                break
            frame_budget = max(1, self._max_frame_bytes - _IPC_HEADER_MARGIN_BYTES)
            out_bytes = self._output_frame_bytes(key, next_samples)
            if next_bytes > frame_budget or out_bytes > frame_budget:
                stopped_by_cap = True
                break

            candidate_snaps = (*snaps, cur_snap)
            try:
                self._check_prefix_eligibility(
                    compat_key=key,
                    spec=head_spec,
                    snapshots=candidate_snaps,
                    total_samples=next_samples,
                    total_input_bytes=next_bytes,
                )
            except EngineError as exc:
                if idx == 0:
                    return False, 0, "head_ineligible", exc
                # Stop aggregating before ineligible size (e.g. two R50 FP16 BS=16 -> BS=32).
                stopped_by_ineligibility = True
                break

            if self._memory_budget_check is not None:
                mem_ok, mem_reason = self._memory_budget_check(
                    key, head_spec, next_samples, next_bytes
                )
                if not mem_ok:
                    if idx == 0:
                        if self._in_flight_batches > 0:
                            # Wait boundedly for in-flight batch work to release headroom.
                            return False, 0, "memory_wait", None
                        self._telemetry.inc_memory_batch_rejection()
                        return (
                            False,
                            0,
                            "memory_exhausted",
                            EngineError(
                                EngineErrorCode.OUT_OF_MEMORY,
                                mem_reason or "Insufficient GPU memory budget for request.",
                                retryable=True,
                            ),
                        )
                    stopped_by_memory = True
                    self._telemetry.inc_memory_batch_reduction()
                    break

            total_samples = next_samples
            total_bytes = next_bytes
            snaps.append(cur_snap)
            eligible_prefixes.append((idx + 1, total_samples))
            if total_samples == effective_max:
                break

        if not eligible_prefixes:
            return False, 0, "", None

        best_len, best_samples = eligible_prefixes[-1]
        if best_samples == effective_max:
            return True, best_len, "max_batch_size", None

        # Largest eligible preferred batch size triggers immediate dispatch.
        pref_matches = [(ln, bs) for ln, bs in eligible_prefixes if bs in pref_set]
        if pref_matches:
            ln, _bs = pref_matches[-1]
            return True, ln, "preferred_batch_size", None

        # If next queued item cannot fit due to cap, precision, or memory budget, dispatch now.
        if stopped_by_cap or stopped_by_ineligibility or stopped_by_memory:
            if stopped_by_memory:
                reason = "memory_budget_reduction"
            elif stopped_by_ineligibility:
                reason = "precision_split"
            else:
                reason = "size_cap"
            return True, best_len, reason, None

        # Low-latency / deadline expiry check on oldest queued request.
        if self._config.max_queue_delay_ms == 0.0:
            return True, best_len, "zero_delay", None
        if head.effective_deadline_ns <= now_ns:
            reason = (
                "request_deadline"
                if head.request_deadline_ns is not None
                and head.request_deadline_ns <= head.batch_deadline_ns
                else "queue_delay_deadline"
            )
            return True, best_len, reason, None

        return False, 0, "", None

    def _select_next_batch(self, now_ns: int) -> ScheduledBatch | None:
        """Select the next ready batch using starvation-resistant fair scheduling."""
        self._purge_expired_items(now_ns)
        if not self._queue_order:
            return None
        if self._in_flight_batches >= self._config.max_in_flight_batches:
            return None
        if self._worker_slot_available is not None and not self._worker_slot_available():
            return None

        ready_candidates: list[tuple[int, BatchCompatibilityKey, int, str]] = []
        n = len(self._queue_order)
        idx = 0
        while idx < n:
            key = self._queue_order[idx]
            is_ready, prefix_len, reason, head_err = self._plan_queue_batch(key, now_ns)
            if head_err is not None:
                q = self._queues.get(key)
                if q:
                    bad = q.popleft()
                    self._decrement_queued(bad)
                    self._active_request_ids.discard(bad.request.request_id)
                    self._outstanding_requests = max(0, self._outstanding_requests - 1)
                    self._telemetry.inc_rejected()
                    if not bad.future.done():
                        bad.future.set_exception(head_err)
                    bad.fire_exec_complete_once()
                    if not q:
                        self._prune_empty_queue(key)
                        n = len(self._queue_order)
                        continue
                idx += 1
                continue
            if is_ready and prefix_len > 0:
                ready_candidates.append((idx, key, prefix_len, reason))
            idx += 1

        if not ready_candidates:
            return None

        # Choose candidate: starved queues first, then earliest urgent deadline, then round-robin.
        starved = [
            c for c in ready_candidates if self._skip_counts.get(c[1], 0) >= _STARVATION_SKIP_LIMIT
        ]
        pool = starved if starved else ready_candidates
        urgent = [c for c in pool if c[3] in {"request_deadline", "queue_delay_deadline"}]
        if urgent:
            chosen = min(urgent, key=lambda c: self._queues[c[1]][0].effective_deadline_ns)
        else:
            after_last = [c for c in pool if c[0] > self._last_dispatched_idx]
            chosen = after_last[0] if after_last else pool[0]

        chosen_idx, chosen_key, prefix_len, reason = chosen
        q = self._queues[chosen_key]
        head_spec = q[0].spec
        total_samples = sum(q[i].sample_count for i in range(prefix_len))
        total_bytes = sum(q[i].bytes_size for i in range(prefix_len))
        batch_id = uuid.uuid4().hex

        # Atomically check & reserve batch workspace BEFORE dequeuing or creating task.
        if self._memory_reserve_fn is not None:
            ok_res, _res_reason = self._memory_reserve_fn(
                chosen_key, head_spec, total_samples, total_bytes, batch_id
            )
            if not ok_res:
                self._telemetry.inc_memory_batch_rejection()
                return None

        for _ci, ck, _pl, _rs in ready_candidates:
            if ck == chosen_key:
                self._skip_counts[ck] = 0
            else:
                self._skip_counts[ck] = self._skip_counts.get(ck, 0) + 1
        self._last_dispatched_idx = chosen_idx

        picked: list[QueuedInferenceRequest] = []
        offsets: list[tuple[int, int]] = []
        cursor = 0
        total_bytes = 0
        for _ in range(prefix_len):
            item = q.popleft()
            self._decrement_queued(item)
            picked.append(item)
            end = cursor + item.sample_count
            offsets.append((cursor, end))
            cursor = end
            total_bytes += item.bytes_size
        if not q:
            self._prune_empty_queue(chosen_key)

        formed_ns = self._clock_ns()
        oldest_enqueued = picked[0].enqueued_ns
        formation_ms = max(0.0, (formed_ns - oldest_enqueued) / 1_000_000.0)
        head_spec = picked[0].spec
        latest_snap = (
            self._snapshot_provider(chosen_key.runtime_key)
            if self._snapshot_provider is not None
            else picked[0].validation_snapshot
        )
        if latest_snap is not head_spec.validation_snapshot:
            head_spec = replace(head_spec, validation_snapshot=latest_snap)

        head_native = (
            picked[0].request.native_exec
            if picked[0].request.native_exec is not None
            else head_spec.native_exec
        )
        batch = ScheduledBatch(
            batch_id=batch_id,
            compat_key=chosen_key,
            items=tuple(picked),
            offsets=tuple(offsets),
            total_samples=cursor,
            total_input_bytes=total_bytes,
            formed_ns=formed_ns,
            formation_time_ms=round(formation_ms, 4),
            trigger_reason=reason,
            precision=PrecisionKind(chosen_key.precision),
            execution_mode=ExecutionMode(chosen_key.execution_mode),
            spec=head_spec,
            native_exec=head_native,
        )
        self._in_flight_batches += 1
        self._increment_in_flight(chosen_key.runtime_key, len(picked))
        return batch

    def _next_wakeup_timeout_s(self, now_ns: int) -> float | None:
        if not self._queue_order:
            return None
        if self._in_flight_batches >= self._config.max_in_flight_batches:
            return None
        if self._worker_slot_available is not None and not self._worker_slot_available():
            return None
        earliest_ns: int | None = None
        for key in self._queue_order:
            q = self._queues.get(key)
            if not q:
                continue
            dl = q[0].effective_deadline_ns
            if earliest_ns is None or dl < earliest_ns:
                earliest_ns = dl
        if earliest_ns is None:
            return None
        delta_ns = earliest_ns - now_ns
        return max(0.0, delta_ns / 1_000_000_000.0)

    def step_once(self) -> ScheduledBatch | None:
        """Attempt to form and launch at most one ready batch (useful for deterministic tests)."""
        batch = self._select_next_batch(self._clock_ns())
        if batch is None:
            return None
        batch_exec_done = self._make_batch_exec_done_hook(batch)
        exec_state = {"entered": False}
        if self._loop is None:
            self._resolve_batch_callers_failure(
                batch,
                EngineError(
                    EngineErrorCode.SCHEDULER_UNAVAILABLE,
                    "Dynamic batch scheduler loop is not initialized.",
                    retryable=True,
                ),
            )
            batch_exec_done()
            raise EngineError(
                EngineErrorCode.SCHEDULER_UNAVAILABLE,
                "Dynamic batch scheduler loop is not initialized.",
                retryable=True,
            )
        try:
            task = self._loop.create_task(
                self._execute_batch(
                    batch,
                    batch_exec_done=batch_exec_done,
                    exec_state=exec_state,
                ),
                name=f"infergrid-batch-{batch.batch_id[:8]}",
            )
        except BaseException as exc:
            self._resolve_batch_callers_failure(
                batch,
                EngineError(
                    EngineErrorCode.SCHEDULER_UNAVAILABLE,
                    f"Failed to schedule batch execution task: {exc}",
                    retryable=True,
                ),
            )
            batch_exec_done()
            raise
        self._batch_tasks.add(task)

        def _on_task_done(done_task: asyncio.Task[None]) -> None:
            self._batch_tasks.discard(done_task)
            if not exec_state["entered"]:
                # Task was cancelled or failed before entering _execute_batch().
                self._resolve_batch_callers_failure(
                    batch,
                    EngineError(
                        EngineErrorCode.SCHEDULER_UNAVAILABLE,
                        "Batch execution cancelled before coroutine startup.",
                        retryable=True,
                    ),
                )
                batch_exec_done()

        task.add_done_callback(_on_task_done)
        return batch

    async def _dispatch_loop(self) -> None:
        while not self._closing:
            # Drain all immediately ready batches up to in-flight limit.
            dispatched_any = False
            while not self._closing:
                batch = self.step_once()
                if batch is None:
                    break
                dispatched_any = True

            if self._closing:
                break

            now_ns = self._clock_ns()
            timeout_s = self._next_wakeup_timeout_s(now_ns)
            if dispatched_any and timeout_s == 0.0:
                await asyncio.sleep(0)
                continue

            self._wakeup.clear()
            # Re-check immediately after clearing wakeup to avoid missed-signal races,
            # unless reservation blocked dispatch (wait for wakeup/deadline instead of spinning).
            if dispatched_any and self._select_peek_ready():
                continue
            wait_timeout = timeout_s
            if wait_timeout is None and self._queue_order and self._in_flight_batches == 0:
                wait_timeout = 0.05
            try:
                if wait_timeout is None:
                    await self._wakeup.wait()
                else:
                    await asyncio.wait_for(self._wakeup.wait(), timeout=wait_timeout)
            except TimeoutError:
                continue

    def _select_peek_ready(self) -> bool:
        if not self._queue_order or self._closing:
            return False
        if self._in_flight_batches >= self._config.max_in_flight_batches:
            return False
        if self._worker_slot_available is not None and not self._worker_slot_available():
            return False
        now_ns = self._clock_ns()
        for key in self._queue_order:
            q = self._queues.get(key)
            if not q:
                continue
            ready, _plen, _rsn, head_err = self._plan_queue_batch(key, now_ns)
            if ready or head_err is not None:
                return True
        return False

    def _make_batch_exec_done_hook(self, batch: ScheduledBatch) -> Callable[[], None]:
        """Create an exactly-once thread-safe physical execution completion hook."""
        fired = False
        guard = threading.Lock()
        loop = self._loop
        rkey = batch.compat_key.runtime_key
        item_count = len(batch.items)

        def _release_counters() -> None:
            with self._state_lock:
                self._in_flight_batches = max(0, self._in_flight_batches - 1)
                self._decrement_in_flight(rkey, item_count)
            self._wakeup.set()

        def _done() -> None:
            nonlocal fired
            with guard:
                if fired:
                    return
                fired = True
            if self._memory_release_fn is not None:
                self._memory_release_fn(f"batch-{batch.batch_id}")
            for item in batch.items:
                item.fire_exec_complete_once()
            if loop is not None and not loop.is_closed():
                try:
                    cur_loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
                except RuntimeError:
                    cur_loop = None
                if cur_loop is loop:
                    _release_counters()
                else:
                    with contextlib.suppress(RuntimeError):
                        loop.call_soon_threadsafe(_release_counters)
            else:
                with self._state_lock:
                    self._in_flight_batches = max(0, self._in_flight_batches - 1)
                    self._decrement_in_flight(rkey, item_count)

        return _done

    async def _execute_batch(
        self,
        batch: ScheduledBatch,
        *,
        batch_exec_done: Callable[[], None] | None = None,
        exec_state: dict[str, bool] | None = None,
    ) -> None:
        """Execute one merged batch outside any queue lock and split outputs by offset."""
        if batch_exec_done is None:
            batch_exec_done = self._make_batch_exec_done_hook(batch)
        compat = batch.compat_key
        dispatched_to_executor = False
        release_now = True
        try:
            if exec_state is not None:
                exec_state["entered"] = True
            if all(it.future.done() for it in batch.items):
                # Every caller cancelled/timed out before worker dispatch; avoid wasted GPU work.
                self._resolve_batch_callers_failure(
                    batch,
                    EngineError(
                        EngineErrorCode.REQUEST_CANCELLED,
                        "All callers cancelled before batch dispatch.",
                    ),
                )
                return

            merged_shape = (batch.total_samples, *compat.input_non_batch_shape)
            merged_bytes = b"".join(item.request.tensor.data for item in batch.items)
            merged_tensor = TensorPayload(
                name=compat.input_name,
                shape=merged_shape,
                dtype=compat.input_dtype,
                data=merged_bytes,
            )
            batch_req = InferenceRequest(
                request_id=f"batch-{batch.batch_id}",
                model=batch.spec.identity,
                tensor=merged_tensor,
                precision=batch.precision,
                execution_mode=batch.execution_mode,
                native_exec=batch.native_exec,
            )

            # Compute widest remaining caller timeout (if every caller specified one)
            # so an early caller timeout does not prematurely kill the shared batch.
            batch_timeout_s: float | None = None
            now_ns = self._clock_ns()
            deadlines = [it.request_deadline_ns for it in batch.items if not it.future.done()]
            if deadlines and all(d is not None for d in deadlines):
                max_dl = max(int(d) for d in deadlines if d is not None)
                batch_timeout_s = max(0.05, (max_dl - now_ns) / 1_000_000_000.0)

            exec_kwargs: dict[str, Any] = {}
            if self._has_execution_hook:
                exec_kwargs["on_execution_complete"] = batch_exec_done
            dispatched_to_executor = True
            response = await self._executor(batch_req, batch.spec, batch_timeout_s, **exec_kwargs)
            self._validate_batch_response(batch, response)
            self._resolve_batch_callers_success(batch, response)
        except asyncio.CancelledError:
            # Forced shutdown cancellation: fail every unresolved caller future cleanly.
            # When executor was invoked and owns the physical execution hook, retain leases
            # & in-flight counters until the worker actually replies or terminates!
            self._resolve_batch_callers_failure(
                batch,
                EngineError(
                    EngineErrorCode.SCHEDULER_UNAVAILABLE,
                    "Batch execution cancelled during scheduler shutdown.",
                    retryable=True,
                ),
            )
            release_now = not (dispatched_to_executor and self._has_execution_hook)
            raise
        except EngineError as exc:
            self._resolve_batch_callers_failure(batch, exc)
            if (
                dispatched_to_executor
                and exc.code is EngineErrorCode.REQUEST_TIMEOUT
                and self._has_execution_hook
            ):
                # Worker may still be executing: keep leases & in_flight_batches owned
                # by WorkerClient until late reply or confirmed worker termination.
                release_now = False
        except Exception as exc:
            self._resolve_batch_callers_failure(
                batch,
                EngineError(
                    EngineErrorCode.BACKEND_ERROR,
                    f"Batch execution failed: {exc}",
                ),
            )
        finally:
            if release_now:
                batch_exec_done()

    def _validate_batch_response(self, batch: ScheduledBatch, response: InferenceResponse) -> None:
        out = response.output
        compat = batch.compat_key
        if compat.output_mode == "topk_probs_indices":
            cls_out = response.classification_output
            exp_k = int(compat.top_k or 0)
            if cls_out is None:
                raise EngineError(
                    EngineErrorCode.BACKEND_ERROR,
                    "Missing compact Top-K classification_output in batch response.",
                )
            if cls_out.batch_size != batch.total_samples or cls_out.k != exp_k:
                raise EngineError(
                    EngineErrorCode.BACKEND_ERROR,
                    f"Compact Top-K batch mismatch: expected ({batch.total_samples}, {exp_k}), "
                    f"got ({cls_out.batch_size}, {cls_out.k}).",
                )
            return
        if out.dtype is not compat.output_dtype:
            raise EngineError(
                EngineErrorCode.BACKEND_ERROR,
                f"Batch output dtype mismatch: expected {compat.output_dtype.value}, "
                f"got {out.dtype.value}.",
            )
        expected_shape = (batch.total_samples, *compat.output_non_batch_shape)
        if out.shape != expected_shape:
            raise EngineError(
                EngineErrorCode.BACKEND_ERROR,
                f"Batch output shape mismatch: expected {expected_shape}, got {out.shape}.",
            )

    def _resolve_batch_callers_success(
        self, batch: ScheduledBatch, response: InferenceResponse
    ) -> None:
        done_ns = self._clock_ns()
        out = response.output
        compat = batch.compat_key
        is_topk = (
            compat.output_mode == "topk_probs_indices"
            and response.classification_output is not None
        )
        cls_out = response.classification_output
        topk_k = int(compat.top_k or 0)
        elems_per_sample = (
            math.prod(compat.output_non_batch_shape) if compat.output_non_batch_shape else 1
        )
        bytes_per_sample = elems_per_sample * out.dtype.itemsize
        eff_max = min(self._config.max_batch_size, batch.spec.max_batch_size)

        self._telemetry.record_batch_executed(
            batch_size=batch.total_samples,
            effective_max_batch_size=eff_max,
            formation_ms=batch.formation_time_ms,
            batch_exec_ms=response.timing.model_exec_ms,
        )

        raw = out.data
        for item, (start, end) in zip(batch.items, batch.offsets, strict=True):
            item_cls_out: CompactTopKOutput | None = None
            if is_topk and cls_out is not None:
                p_start, p_end = start * topk_k * 4, end * topk_k * 4
                i_start, i_end = start * topk_k * 8, end * topk_k * 8
                p_slice = cls_out.probabilities_data[p_start:p_end]
                i_slice = cls_out.indices_data[i_start:i_end]
                item_cls_out = CompactTopKOutput(
                    batch_size=end - start,
                    k=topk_k,
                    full_classes=cls_out.full_classes,
                    probabilities_data=p_slice,
                    indices_data=i_slice,
                    normalization_mode=cls_out.normalization_mode,
                    tie_breaking=cls_out.tie_breaking,
                )
                item_out = TensorPayload(
                    name=out.name,
                    shape=(end - start, topk_k),
                    dtype=out.dtype,
                    data=p_slice,
                )
                item_out_bytes = item_cls_out.total_bytes
            else:
                byte_start = start * bytes_per_sample
                byte_end = end * bytes_per_sample
                item_out = TensorPayload(
                    name=compat.output_name,
                    shape=(end - start, *compat.output_non_batch_shape),
                    dtype=out.dtype,
                    data=raw[byte_start:byte_end],
                )
                item_out_bytes = item_out.byte_size
            queue_wait_ms = max(0.0, (batch.formed_ns - item.enqueued_ns) / 1_000_000.0)
            total_ms = max(0.0, (done_ns - item.admission_ns) / 1_000_000.0)
            item_timing = InferenceTiming(
                admission_timestamp_ns=item.admission_ns,
                queue_wait_ms=round(queue_wait_ms, 4),
                input_prep_ms=response.timing.input_prep_ms,
                h2d_transfer_ms=response.timing.h2d_transfer_ms,
                model_exec_ms=response.timing.model_exec_ms,
                d2h_transfer_ms=response.timing.d2h_transfer_ms,
                output_prep_ms=response.timing.output_prep_ms,
                worker_total_ms=response.timing.worker_total_ms,
                ipc_overhead_ms=response.timing.ipc_overhead_ms,
                total_ms=round(total_ms, 4),
                preprocess_ms=response.timing.preprocess_ms,
                postprocess_ms=response.timing.postprocess_ms,
                input_bytes=item.request.tensor.byte_size,
                output_bytes=item_out_bytes,
                native_mode=response.timing.native_mode,
                workspace_reused=response.timing.workspace_reused,
            )
            item_resp = InferenceResponse(
                request_id=item.request.request_id,
                model=item.request.model,
                backend=response.backend,
                device=response.device,
                precision=response.precision,
                output=item_out,
                timing=item_timing,
                worker_pid=response.worker_pid,
                batch_id=batch.batch_id,
                batch_size=batch.total_samples,
                batch_queue_wait_ms=round(queue_wait_ms, 4),
                batch_exec_ms=round(response.timing.model_exec_ms, 4),
                is_batched=len(batch.items) > 1 or batch.total_samples > item.sample_count,
                classification_output=item_cls_out,
            )
            self._active_request_ids.discard(item.request.request_id)
            self._outstanding_requests = max(0, self._outstanding_requests - 1)
            if not item.future.done():
                item.future.set_result(item_resp)
                self._telemetry.record_completed_request(
                    sample_count=item.sample_count,
                    queue_wait_ms=queue_wait_ms,
                    latency_ms=total_ms,
                )

    def _resolve_batch_callers_failure(self, batch: ScheduledBatch, error: EngineError) -> None:
        for item in batch.items:
            self._active_request_ids.discard(item.request.request_id)
            self._outstanding_requests = max(0, self._outstanding_requests - 1)
            if not item.future.done():
                item.future.set_exception(error)
                if error.code is EngineErrorCode.REQUEST_TIMEOUT:
                    self._telemetry.inc_timed_out()
                else:
                    self._telemetry.inc_failed()

    def fail_all_queued(self, error: EngineError) -> int:
        """Fail all currently queued (not yet dispatched) requests and release their leases."""
        count = 0
        for key in list(self._queue_order):
            q = self._queues.pop(key, None)
            self._skip_counts.pop(key, None)
            if not q:
                continue
            for item in q:
                self._decrement_queued(item)
                self._active_request_ids.discard(item.request.request_id)
                self._outstanding_requests = max(0, self._outstanding_requests - 1)
                self._telemetry.inc_failed()
                if not item.future.done():
                    item.future.set_exception(error)
                item.fire_exec_complete_once()
                count += 1
        self._queue_order.clear()
        self._last_dispatched_idx = -1
        return count

    async def shutdown(self, timeout_s: float = 5.0) -> None:
        """Stop accepting requests, fail queued waiters, and await in-flight batches."""
        self._closing = True
        self._wakeup.set()
        if self._dispatcher_task is not None:
            self._dispatcher_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._dispatcher_task
            self._dispatcher_task = None

        self.fail_all_queued(
            EngineError(
                EngineErrorCode.SCHEDULER_UNAVAILABLE,
                "Dynamic batch scheduler shut down with request pending.",
                retryable=True,
            )
        )

        if self._batch_tasks:
            done, pending = await asyncio.wait(self._batch_tasks, timeout=timeout_s)
            _ = done
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
        self._batch_tasks.clear()
        self._started = False
