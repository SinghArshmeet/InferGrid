"""Public isolated-worker inference runtime manager (sync and async APIs)."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable

from engine.batching.contracts import BatchingConfig, BatchSchedulerMetrics
from engine.batching.scheduler import DynamicBatchScheduler
from engine.contracts.configuration import ModelIdentity, ModelSpec
from engine.contracts.metadata import HardwareCapabilities, ModelStatus, RuntimeHealth
from engine.contracts.requests import InferenceRequest
from engine.contracts.responses import InferenceResponse, InferenceTiming
from engine.runtime.exceptions import EngineError, EngineErrorCode
from engine.runtime.precision import (
    ArtifactBatchValidationSnapshot,
    enforce_artifact_batch_eligibility,
)
from engine.runtime.validation import validate_input_payload
from engine.telemetry.statistics import RuntimeCounters
from engine.telemetry.timing import elapsed_ms, now_ns
from engine.workers.client import WorkerClient
from engine.workers.protocol import (
    IPCCommand,
    IPCMessage,
    hardware_capabilities_from_dict,
    memory_usage_from_dict,
    model_identity_to_dict,
    model_spec_to_dict,
    model_status_from_dict,
    tensor_header_from_payload,
    tensor_payload_from_parts,
    timing_from_dict,
)
from engine.workers.supervisor import WorkerSupervisor


def _unwrap_response(msg: IPCMessage) -> IPCMessage:
    if not msg.header.get("ok", False):
        err = msg.header.get("error") or {}
        code_raw = str(err.get("code", EngineErrorCode.BACKEND_ERROR.value))
        try:
            code = EngineErrorCode(code_raw)
        except ValueError:
            code = EngineErrorCode.BACKEND_ERROR
        raise EngineError(
            code,
            str(err.get("message", "Worker request failed.")),
            retryable=bool(err.get("retryable", False)),
        )
    return msg


class RuntimeManager:
    """High-level coordinator owning one isolated worker process.

    Provides both synchronous methods and non-blocking ``async_*`` methods
    suitable for FastAPI integration without blocking the event loop.
    """

    def __init__(
        self,
        *,
        max_queue_size: int = 32,
        default_timeout_s: float = 30.0,
        startup_timeout_s: float = 15.0,
        batching_config: BatchingConfig | None = None,
    ) -> None:
        self._supervisor = WorkerSupervisor(
            max_queue_size=max_queue_size,
            startup_timeout_s=startup_timeout_s,
        )
        self._default_timeout_s = default_timeout_s
        self._counters = RuntimeCounters()
        self._lock = threading.Lock()
        self._active_request_ids: set[str] = set()
        self._in_flight_by_key: dict[str, int] = {}
        self._loaded_specs: dict[str, ModelSpec] = {}
        self._started = False
        self._batching_config = batching_config if batching_config is not None else BatchingConfig()
        self._batch_scheduler: DynamicBatchScheduler | None = (
            DynamicBatchScheduler(
                self._batching_config,
                self._execute_scheduled_batch,
                snapshot_provider=self._get_live_validation_snapshot,
                worker_slot_available=self._has_worker_queue_slot,
                has_execution_hook=True,
            )
            if self._batching_config.enabled
            else None
        )

    @property
    def batch_scheduler(self) -> DynamicBatchScheduler | None:
        """Return the active ``DynamicBatchScheduler`` when enabled, else ``None``."""
        return self._batch_scheduler

    def get_batch_scheduler_metrics(self) -> BatchSchedulerMetrics | None:
        """Return a bounded snapshot of batch scheduler metrics when enabled."""
        if self._batch_scheduler is None:
            return None
        return self._batch_scheduler.metrics()

    def _get_live_validation_snapshot(
        self, runtime_key: str
    ) -> ArtifactBatchValidationSnapshot | None:
        with self._lock:
            spec = self._loaded_specs.get(runtime_key)
            return spec.validation_snapshot if spec is not None else None

    def _has_worker_queue_slot(self) -> bool:
        client = self._supervisor.client
        if not self._supervisor.is_alive() or client is None:
            return False
        outstanding = max(client.pending_count, client.active_execution_count)
        return outstanding < client.max_outstanding

    async def _execute_scheduled_batch(
        self,
        batch_request: InferenceRequest,
        _spec: ModelSpec,
        timeout_s: float | None,
        *,
        on_execution_complete: Callable[[], None] | None = None,
    ) -> InferenceResponse:
        return await self._async_infer_direct(
            batch_request,
            timeout_s=timeout_s,
            on_execution_complete=on_execution_complete,
        )

    def update_validation_snapshot(
        self,
        identity: ModelIdentity,
        snapshot: ArtifactBatchValidationSnapshot,
    ) -> None:
        """Update the live validation snapshot for a loaded model instance."""
        from dataclasses import replace

        with self._lock:
            spec = self._loaded_specs.get(identity.key)
            if spec is not None:
                self._loaded_specs[identity.key] = replace(spec, validation_snapshot=snapshot)

    def _require_client(self) -> WorkerClient:
        client = self._supervisor.client
        if not self._supervisor.is_alive() or client is None:
            with self._lock:
                self._loaded_specs.clear()
            raise EngineError(
                EngineErrorCode.WORKER_UNAVAILABLE,
                "Inference worker is not running.",
                retryable=True,
            )
        return client

    def start(self) -> None:
        """Start the isolated inference worker process."""
        with self._lock:
            self._supervisor.start()
            self._started = True

    def restart_worker(self) -> None:
        """Explicitly restart the worker process and clear cached loaded specs."""
        if self._batch_scheduler is not None:
            self._batch_scheduler.fail_all_queued(
                EngineError(
                    EngineErrorCode.WORKER_UNAVAILABLE,
                    "Inference worker restarted while request was queued.",
                    retryable=True,
                )
            )
        with self._lock:
            self._loaded_specs.clear()
            self._active_request_ids.clear()
            self._in_flight_by_key.clear()
            self._supervisor.restart()
            self._started = True

    def shutdown(self, graceful_timeout_s: float = 5.0) -> None:
        """Gracefully shut down the worker and ensure clean process exit."""
        if self._batch_scheduler is not None:
            self._batch_scheduler.fail_all_queued(
                EngineError(
                    EngineErrorCode.SCHEDULER_UNAVAILABLE,
                    "Inference runtime shut down while request was queued.",
                    retryable=True,
                )
            )
        with self._lock:
            self._started = False
            self._loaded_specs.clear()
            self._active_request_ids.clear()
            self._in_flight_by_key.clear()
            self._supervisor.stop(graceful_timeout_s=graceful_timeout_s)

    def load_model(self, spec: ModelSpec, timeout_s: float | None = None) -> ModelStatus:
        """Load and warm up a model inside the isolated worker."""
        client = self._require_client()
        msg = client.call_sync(
            IPCCommand.LOAD_MODEL,
            {"spec": model_spec_to_dict(spec)},
            timeout_s=timeout_s if timeout_s is not None else max(self._default_timeout_s, 120.0),
        )
        status = model_status_from_dict(msg.header["payload"]["status"])
        with self._lock:
            self._loaded_specs[spec.identity.key] = spec
        return status

    def unload_model(self, identity: ModelIdentity, timeout_s: float | None = None) -> bool:
        """Safely unload a model from the isolated worker (idempotent)."""
        if self._batch_scheduler is not None:
            active_batched = self._batch_scheduler.active_requests_for_key(identity.key)
            if active_batched > 0:
                raise EngineError(
                    EngineErrorCode.INVALID_STATE_TRANSITION,
                    f"Cannot unload model '{identity.key}': {active_batched} "
                    "queued/in-flight batched request(s) still own it.",
                    retryable=True,
                )
        client = self._require_client()
        msg = client.call_sync(
            IPCCommand.UNLOAD_MODEL,
            {"identity": model_identity_to_dict(identity)},
            timeout_s=timeout_s if timeout_s is not None else self._default_timeout_s,
        )
        with self._lock:
            self._loaded_specs.pop(identity.key, None)
        return bool(msg.header["payload"].get("unloaded", False))

    def list_models(self, timeout_s: float | None = None) -> list[ModelStatus]:
        """List all model instances currently tracked by the worker."""
        client = self._require_client()
        msg = client.call_sync(
            IPCCommand.LIST_MODELS,
            {},
            timeout_s=timeout_s if timeout_s is not None else self._default_timeout_s,
        )
        return [model_status_from_dict(item) for item in msg.header["payload"]["models"]]

    def get_model_status(
        self,
        identity: ModelIdentity,
        timeout_s: float | None = None,
    ) -> ModelStatus:
        """Return lifecycle status and diagnostics for one model."""
        client = self._require_client()
        msg = client.call_sync(
            IPCCommand.GET_MODEL_STATUS,
            {"identity": model_identity_to_dict(identity)},
            timeout_s=timeout_s if timeout_s is not None else self._default_timeout_s,
        )
        return model_status_from_dict(msg.header["payload"]["status"])

    def is_loaded(self, identity: ModelIdentity) -> bool:
        """Return True if ``identity`` is currently tracked as loaded."""
        with self._lock:
            return identity.key in self._loaded_specs

    def loaded_keys(self) -> list[str]:
        """Return a snapshot list of loaded runtime instance keys."""
        with self._lock:
            return list(self._loaded_specs.keys())

    def get_in_flight_count(self, identity: ModelIdentity) -> int:
        """Return active parent-side queued + in-flight request count for ``identity``."""
        with self._lock:
            direct = self._in_flight_by_key.get(identity.key, 0)
        queued = (
            self._batch_scheduler.queued_requests_for_key(identity.key)
            if self._batch_scheduler is not None
            else 0
        )
        return direct + queued

    def get_queued_count(self, identity: ModelIdentity) -> int:
        """Return queued batch-scheduler request count for ``identity``."""
        if self._batch_scheduler is None:
            return 0
        return self._batch_scheduler.queued_requests_for_key(identity.key)

    def get_hardware_capabilities(
        self,
        *,
        device_index: int = 0,
        probe_cuda: bool = False,
        timeout_s: float = 10.0,
    ) -> HardwareCapabilities:
        """Query verified hardware and memory capabilities inside the worker process."""
        client = self._require_client()
        msg = client.call_sync(
            IPCCommand.GET_HARDWARE_CAPABILITIES,
            {"device_index": device_index, "probe_cuda": probe_cuda},
            timeout_s=timeout_s,
        )
        return hardware_capabilities_from_dict(msg.header["payload"]["capabilities"])

    def _prepare_infer(
        self,
        request: InferenceRequest,
    ) -> tuple[int, dict[str, object]]:
        admission_ns = now_ns()
        key = request.model.key

        with self._lock:
            if request.request_id in self._active_request_ids:
                self._counters.inc_rejected()
                raise EngineError(
                    EngineErrorCode.DUPLICATE_REQUEST_ID,
                    f"Duplicate active request_id '{request.request_id}'.",
                )
            spec = self._loaded_specs.get(key)
            if spec is None:
                self._counters.inc_rejected()
                raise EngineError(
                    EngineErrorCode.MODEL_NOT_FOUND,
                    f"Model '{key}' is not loaded.",
                )

            try:
                cfg = spec.backend_config
                if (
                    request.precision is not None
                    and request.precision is not cfg.precision.requested
                ):
                    raise EngineError(
                        EngineErrorCode.UNSUPPORTED_PRECISION,
                        f"Requested precision '{request.precision.value}' does not match loaded "
                        f"model precision '{cfg.precision.requested.value}'.",
                    )
                mode = (
                    request.execution_mode
                    if request.execution_mode is not None
                    else cfg.precision.execution_mode
                )
                enforce_artifact_batch_eligibility(
                    snapshot=spec.validation_snapshot,
                    architecture=spec.architecture,
                    model_id=spec.identity.model_id,
                    model_version=spec.identity.version,
                    artifact_sha256=cfg.artifact_sha256,
                    device=cfg.device,
                    precision=cfg.precision.requested,
                    batch_size=request.tensor.shape[0],
                    execution_mode=mode,
                )
                validate_input_payload(spec, request.tensor)
            except EngineError:
                self._counters.inc_rejected()
                raise

            self._active_request_ids.add(request.request_id)
            self._in_flight_by_key[key] = self._in_flight_by_key.get(key, 0) + 1
            self._counters.inc_accepted()

        payload: dict[str, object] = {
            "request_id": request.request_id,
            "identity": model_identity_to_dict(request.model),
            "admission_timestamp_ns": admission_ns,
            "deadline_ms": request.deadline_ms,
            "precision": request.precision.value if request.precision is not None else None,
            "execution_mode": (
                request.execution_mode.value if request.execution_mode is not None else None
            ),
            "tensor": tensor_header_from_payload(request.tensor),
        }
        return admission_ns, payload

    def _finalize_request_id(self, request_id: str, model_key: str | None = None) -> None:
        with self._lock:
            self._active_request_ids.discard(request_id)
            if model_key is not None:
                rem = self._in_flight_by_key.get(model_key, 0) - 1
                if rem <= 0:
                    self._in_flight_by_key.pop(model_key, None)
                else:
                    self._in_flight_by_key[model_key] = rem

    def _build_inference_response(
        self,
        request: InferenceRequest,
        admission_ns: int,
        msg: IPCMessage,
    ) -> InferenceResponse:
        body = msg.header["payload"]
        raw_timing = timing_from_dict(body["timing"])
        total_ms = elapsed_ms(admission_ns)
        ipc_overhead_ms = max(0.0, total_ms - raw_timing.worker_total_ms - raw_timing.queue_wait_ms)
        timing = InferenceTiming(
            admission_timestamp_ns=admission_ns,
            queue_wait_ms=raw_timing.queue_wait_ms,
            input_prep_ms=raw_timing.input_prep_ms,
            h2d_transfer_ms=raw_timing.h2d_transfer_ms,
            model_exec_ms=raw_timing.model_exec_ms,
            d2h_transfer_ms=raw_timing.d2h_transfer_ms,
            output_prep_ms=raw_timing.output_prep_ms,
            worker_total_ms=raw_timing.worker_total_ms,
            ipc_overhead_ms=round(ipc_overhead_ms, 4),
            total_ms=round(total_ms, 4),
        )
        out_payload = tensor_payload_from_parts(body["tensor"], msg.binary)
        return InferenceResponse(
            request_id=request.request_id,
            model=request.model,
            backend=str(body["backend"]),
            device=str(body["device"]),
            precision=request.precision
            if request.precision is not None
            else self._loaded_specs[request.model.key].backend_config.precision.requested,
            output=out_payload,
            timing=timing,
            worker_pid=int(body["worker_pid"]) if body.get("worker_pid") is not None else None,
        )

    def _make_completion_hook(
        self,
        request_id: str,
        model_key: str,
        external_cb: Callable[[], None] | None,
    ) -> Callable[[], None]:
        """Create an exactly-once thread-safe execution completion callback."""
        fired = False
        guard = threading.Lock()

        def _done() -> None:
            nonlocal fired
            with guard:
                if fired:
                    return
                fired = True
            self._finalize_request_id(request_id, model_key)
            if self._batch_scheduler is not None:
                self._batch_scheduler.notify()
            if external_cb is not None:
                external_cb()

        return _done

    def infer(
        self,
        request: InferenceRequest,
        timeout_s: float | None = None,
        *,
        on_execution_complete: Callable[[], None] | None = None,
    ) -> InferenceResponse:
        """Submit an inference request synchronously with bounded backpressure."""
        client = self._require_client()
        admission_ns, payload = self._prepare_infer(request)
        effective_timeout = (
            timeout_s
            if timeout_s is not None
            else (
                request.deadline_ms / 1000.0
                if request.deadline_ms is not None
                else self._default_timeout_s
            )
        )
        done_hook = self._make_completion_hook(
            request.request_id, request.model.key, on_execution_complete
        )
        try:
            msg_id, fut = client.submit(
                IPCCommand.INFER,
                payload,
                request.tensor.data,
                on_complete=done_hook,
            )
        except EngineError as exc:
            done_hook()
            if exc.code in {EngineErrorCode.QUEUE_FULL, EngineErrorCode.WORKER_UNAVAILABLE}:
                self._counters.rollback_accepted_to_rejected()
            else:
                self._counters.mark_failed()
            raise

        try:
            msg = _unwrap_response(fut.result(timeout=effective_timeout))
            response = self._build_inference_response(request, admission_ns, msg)
            self._counters.mark_succeeded()
            return response
        except TimeoutError as exc:
            # If already dispatched, done_hook stays owned by WorkerClient until
            # late worker completion or worker termination.
            client.cancel_pending(msg_id)
            self._counters.mark_timed_out()
            raise EngineError(
                EngineErrorCode.REQUEST_TIMEOUT,
                f"Request '{request.request_id}' timed out after {effective_timeout:.2f}s.",
                retryable=True,
            ) from exc
        except EngineError as exc:
            if exc.code is EngineErrorCode.REQUEST_TIMEOUT:
                self._counters.mark_timed_out()
            else:
                self._counters.mark_failed()
            raise

    async def async_infer(
        self,
        request: InferenceRequest,
        timeout_s: float | None = None,
        *,
        on_execution_complete: Callable[[], None] | None = None,
    ) -> InferenceResponse:
        """Non-blocking inference API suitable for FastAPI async routes.

        Routes through ``DynamicBatchScheduler`` when enabled, otherwise
        dispatches directly to the isolated worker preserving Phase 1-6 behavior.
        """
        if self._batch_scheduler is not None:
            self._require_client()
            with self._lock:
                spec = self._loaded_specs.get(request.model.key)
            if spec is None:
                self._counters.inc_rejected()
                raise EngineError(
                    EngineErrorCode.MODEL_NOT_FOUND,
                    f"Model '{request.model.key}' is not loaded.",
                )
            cfg = spec.backend_config
            if request.precision is not None and request.precision is not cfg.precision.requested:
                self._counters.inc_rejected()
                raise EngineError(
                    EngineErrorCode.UNSUPPORTED_PRECISION,
                    f"Requested precision '{request.precision.value}' does not match loaded "
                    f"model precision '{cfg.precision.requested.value}'.",
                )
            return await self._batch_scheduler.submit(
                request,
                spec,
                admission_ns=now_ns(),
                timeout_s=timeout_s if timeout_s is not None else self._default_timeout_s,
                on_execution_complete=on_execution_complete,
            )
        return await self._async_infer_direct(
            request,
            timeout_s=timeout_s,
            on_execution_complete=on_execution_complete,
        )

    async def _async_infer_direct(
        self,
        request: InferenceRequest,
        timeout_s: float | None = None,
        *,
        on_execution_complete: Callable[[], None] | None = None,
    ) -> InferenceResponse:
        """Direct non-blocking single-request/pre-assembled-batch IPC dispatch."""
        client = self._require_client()
        admission_ns, payload = self._prepare_infer(request)
        effective_timeout = (
            timeout_s
            if timeout_s is not None
            else (
                request.deadline_ms / 1000.0
                if request.deadline_ms is not None
                else self._default_timeout_s
            )
        )
        done_hook = self._make_completion_hook(
            request.request_id, request.model.key, on_execution_complete
        )
        try:
            msg_id, cf_fut = client.submit(
                IPCCommand.INFER,
                payload,
                request.tensor.data,
                on_complete=done_hook,
            )
        except EngineError as exc:
            done_hook()
            if exc.code in {EngineErrorCode.QUEUE_FULL, EngineErrorCode.WORKER_UNAVAILABLE}:
                self._counters.rollback_accepted_to_rejected()
            else:
                self._counters.mark_failed()
            raise

        aio_fut = asyncio.wrap_future(cf_fut)
        try:
            msg = _unwrap_response(await asyncio.wait_for(aio_fut, timeout=effective_timeout))
            response = self._build_inference_response(request, admission_ns, msg)
            self._counters.mark_succeeded()
            return response
        except TimeoutError as exc:
            client.cancel_pending(msg_id)
            self._counters.mark_timed_out()
            raise EngineError(
                EngineErrorCode.REQUEST_TIMEOUT,
                f"Request '{request.request_id}' timed out after {effective_timeout:.2f}s.",
                retryable=True,
            ) from exc
        except asyncio.CancelledError:
            client.cancel_pending(msg_id)
            self._counters.mark_cancelled()
            raise
        except EngineError as exc:
            if exc.code is EngineErrorCode.REQUEST_TIMEOUT:
                self._counters.mark_timed_out()
            else:
                self._counters.mark_failed()
            raise

    def health_check(self, timeout_s: float = 5.0) -> RuntimeHealth:
        """Inspect runtime, worker liveness, queue state, memory, and counters."""
        client = self._supervisor.client
        worker_alive = self._supervisor.is_alive()
        loaded_count = len(self._loaded_specs)

        if not self._started:
            return RuntimeHealth(
                status="stopped",
                worker_alive=False,
                worker_pid=None,
                worker_restarts=self._supervisor.restart_count,
                queue_depth=0,
                queue_capacity=client.queue_capacity if client is not None else 0,
                loaded_models=0,
                ready_models=0,
                counters=self._counters.snapshot(loaded_models=0),
                detail="Runtime has not been started.",
            )

        if not worker_alive or client is None:
            return RuntimeHealth(
                status="degraded",
                worker_alive=False,
                worker_pid=self._supervisor.pid,
                worker_restarts=self._supervisor.restart_count,
                queue_depth=client.queue_depth if client is not None else 0,
                queue_capacity=client.queue_capacity if client is not None else 0,
                loaded_models=loaded_count,
                ready_models=0,
                counters=self._counters.snapshot(loaded_models=loaded_count),
                detail="Isolated worker process is unavailable.",
            )

        try:
            msg = client.call_sync(IPCCommand.HEALTH_CHECK, {}, timeout_s=timeout_s)
            body = msg.header["payload"]
            loaded = int(body["loaded_models"])
            ready = int(body["ready_models"])
            mem = memory_usage_from_dict(body.get("memory"))
            return RuntimeHealth(
                status="healthy",
                worker_alive=True,
                worker_pid=int(body["pid"]),
                worker_restarts=self._supervisor.restart_count,
                queue_depth=client.queue_depth,
                queue_capacity=client.queue_capacity,
                loaded_models=loaded,
                ready_models=ready,
                counters=self._counters.snapshot(loaded_models=loaded),
                memory=mem,
                device_hardware_identity=(
                    str(body["device_hardware_identity"])
                    if body.get("device_hardware_identity") is not None
                    else None
                ),
            )
        except EngineError as exc:
            return RuntimeHealth(
                status="degraded",
                worker_alive=self._supervisor.is_alive(),
                worker_pid=self._supervisor.pid,
                worker_restarts=self._supervisor.restart_count,
                queue_depth=client.queue_depth,
                queue_capacity=client.queue_capacity,
                loaded_models=loaded_count,
                ready_models=0,
                counters=self._counters.snapshot(loaded_models=loaded_count),
                detail=str(exc),
            )
