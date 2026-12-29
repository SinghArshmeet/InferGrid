"""Typed, immutable contracts for Phase 7 dynamic batching and workload scheduling."""

from __future__ import annotations

import asyncio
import math
import threading
from collections.abc import Callable
from dataclasses import dataclass, field

from engine.contracts.configuration import (
    ExecutionMode,
    ModelSpec,
    PrecisionKind,
    TensorDType,
)
from engine.contracts.native_exec import NativeExecutionConfig
from engine.contracts.requests import InferenceRequest
from engine.contracts.responses import InferenceResponse
from engine.runtime.exceptions import EngineError, EngineErrorCode
from engine.runtime.precision import ArtifactBatchValidationSnapshot

DEFAULT_MAX_BATCH_SIZE = 32
DEFAULT_PREFERRED_BATCH_SIZES: tuple[int, ...] = (4, 8, 16, 32)
DEFAULT_MAX_QUEUE_DELAY_MS = 2.0
DEFAULT_MAX_QUEUE_REQUESTS = 256
DEFAULT_MAX_QUEUE_TENSOR_BYTES = 268_435_456  # 256 MiB
DEFAULT_MAX_IN_FLIGHT_BATCHES = 4
DEFAULT_MAX_SINGLE_QUEUE_REQUESTS = 128


@dataclass(frozen=True)
class BatchingConfig:
    """Validated configuration controlling dynamic request aggregation.

    Defaults match Phase 7 requirements with batching explicitly disabled so
    existing deployments preserve exact sequential behavior unless opted in.
    """

    enabled: bool = False
    max_batch_size: int = DEFAULT_MAX_BATCH_SIZE
    preferred_batch_sizes: tuple[int, ...] = DEFAULT_PREFERRED_BATCH_SIZES
    max_queue_delay_ms: float = DEFAULT_MAX_QUEUE_DELAY_MS
    max_queue_requests: int = DEFAULT_MAX_QUEUE_REQUESTS
    max_queue_tensor_bytes: int = DEFAULT_MAX_QUEUE_TENSOR_BYTES
    max_in_flight_batches: int = DEFAULT_MAX_IN_FLIGHT_BATCHES
    max_queue_requests_per_key: int | None = None

    def __post_init__(self) -> None:
        if self.max_batch_size <= 0 or self.max_batch_size > 256:
            raise EngineError(
                EngineErrorCode.INVALID_BATCHING_CONFIG,
                f"max_batch_size must be in [1, 256], got {self.max_batch_size}.",
            )
        if not math.isfinite(self.max_queue_delay_ms) or self.max_queue_delay_ms < 0.0:
            raise EngineError(
                EngineErrorCode.INVALID_BATCHING_CONFIG,
                f"max_queue_delay_ms must be finite and >= 0, got {self.max_queue_delay_ms}.",
            )
        if self.max_queue_delay_ms > 5_000.0:
            raise EngineError(
                EngineErrorCode.INVALID_BATCHING_CONFIG,
                f"max_queue_delay_ms must be <= 5000.0, got {self.max_queue_delay_ms}.",
            )
        if self.max_queue_requests <= 0:
            raise EngineError(
                EngineErrorCode.INVALID_BATCHING_CONFIG,
                f"max_queue_requests must be positive, got {self.max_queue_requests}.",
            )
        if self.max_queue_tensor_bytes <= 0:
            raise EngineError(
                EngineErrorCode.INVALID_BATCHING_CONFIG,
                f"max_queue_tensor_bytes must be positive, got {self.max_queue_tensor_bytes}.",
            )
        if self.max_in_flight_batches <= 0:
            raise EngineError(
                EngineErrorCode.INVALID_BATCHING_CONFIG,
                f"max_in_flight_batches must be positive, got {self.max_in_flight_batches}.",
            )
        if self.max_queue_requests_per_key is not None and (
            self.max_queue_requests_per_key <= 0
            or self.max_queue_requests_per_key > self.max_queue_requests
        ):
            raise EngineError(
                EngineErrorCode.INVALID_BATCHING_CONFIG,
                "max_queue_requests_per_key must be in [1, max_queue_requests].",
            )

        # Normalize and validate preferred_batch_sizes.
        cleaned_pref: list[int] = []
        for size in self.preferred_batch_sizes:
            if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
                raise EngineError(
                    EngineErrorCode.INVALID_BATCHING_CONFIG,
                    f"preferred_batch_sizes entries must be positive ints, got {size!r}.",
                )
            if size > self.max_batch_size:
                raise EngineError(
                    EngineErrorCode.INVALID_BATCHING_CONFIG,
                    f"preferred_batch_size {size} exceeds max_batch_size {self.max_batch_size}.",
                )
            cleaned_pref.append(size)
        object.__setattr__(self, "preferred_batch_sizes", tuple(sorted(set(cleaned_pref))))


@dataclass(frozen=True)
class BatchCompatibilityKey:
    """Stable immutable key governing which requests may be safely batched together.

    Requests may ONLY share a batch if every field matches identically: runtime
    instance (including deployment slot), model version, artifact SHA-256,
    backend, device, precision, validation policy, input/output tensor contracts,
    and preprocessing/normalization semantics.
    """

    runtime_key: str
    model_id: str
    model_version: str
    instance_id: str | None
    artifact_sha256: str | None
    backend: str
    device: str
    device_index: int
    precision: str
    execution_mode: str
    allow_tf32: bool
    policy_version: str
    input_name: str
    input_dtype: TensorDType
    input_non_batch_shape: tuple[int, ...]
    normalize_input: bool
    input_mean: tuple[float, ...]
    input_std: tuple[float, ...]
    output_name: str
    output_dtype: TensorDType
    output_non_batch_shape: tuple[int, ...]
    trt_profile_id: str | None = None
    trt_builder_opt_level: int = 3
    trt_fp16_io: bool = False
    native_exec_version: str | None = None
    native_mode: str = "standard"
    input_layout: str = "nchw_float"
    preprocessing_id: str | None = None
    native_input_mean: tuple[float, ...] = ()
    native_input_std: tuple[float, ...] = ()
    output_mode: str = "full_logits"
    top_k: int | None = None
    validation_profile_id: str | None = None

    @classmethod
    def from_spec_and_request(
        cls,
        spec: ModelSpec,
        request: InferenceRequest,
    ) -> BatchCompatibilityKey:
        """Build an immutable compatibility key from loaded ``ModelSpec`` and request."""
        cfg = spec.backend_config
        eff_prec = request.precision if request.precision is not None else cfg.precision.requested
        eff_mode = (
            request.execution_mode
            if request.execution_mode is not None
            else cfg.precision.execution_mode
        )
        eff_native = request.native_exec if request.native_exec is not None else spec.native_exec
        return cls(
            runtime_key=spec.identity.key,
            model_id=spec.identity.model_id,
            model_version=spec.identity.version,
            instance_id=spec.identity.instance_id,
            artifact_sha256=cfg.artifact_sha256,
            backend=cfg.backend.value,
            device=cfg.device.value,
            device_index=cfg.device_index,
            precision=eff_prec.value,
            execution_mode=eff_mode.value,
            allow_tf32=cfg.precision.allow_tf32,
            policy_version=cfg.precision.policy_version,
            input_name=request.tensor.name,
            input_dtype=request.tensor.dtype,
            input_non_batch_shape=request.tensor.shape[1:],
            normalize_input=spec.normalize_input,
            input_mean=spec.input_mean,
            input_std=spec.input_std,
            output_name=spec.output_spec.name,
            output_dtype=spec.output_spec.dtype,
            output_non_batch_shape=spec.output_spec.shape[1:],
            trt_profile_id=cfg.trt_profile_id,
            trt_builder_opt_level=cfg.trt_builder_opt_level,
            trt_fp16_io=cfg.trt_fp16_io,
            native_exec_version=eff_native.contract_version if eff_native is not None else None,
            native_mode=eff_native.mode.value if eff_native is not None else "standard",
            input_layout=eff_native.input_layout.value if eff_native is not None else "nchw_float",
            preprocessing_id=eff_native.preprocessing_id if eff_native is not None else None,
            native_input_mean=eff_native.input_mean if eff_native is not None else (),
            native_input_std=eff_native.input_std if eff_native is not None else (),
            output_mode=eff_native.output_mode.value if eff_native is not None else "full_logits",
            top_k=eff_native.top_k if eff_native is not None else None,
            validation_profile_id=(
                eff_native.validation_profile_id if eff_native is not None else None
            ),
        )


class QueuedInferenceRequest:
    """Mutable lifecycle container for a single request owned by the scheduler queue.

    Tracks separate caller completion (``future``) and worker execution ownership
    (``on_execution_complete``) so caller cancellation after dispatch never leaks
    an execution lease or cancels sibling requests in the same batch.
    """

    __slots__ = (
        "_exec_lock",
        "admission_ns",
        "batch_deadline_ns",
        "bytes_size",
        "cancelled_before_dispatch",
        "compat_key",
        "enqueued_ns",
        "exec_hook_fired",
        "future",
        "on_execution_complete",
        "request",
        "request_deadline_ns",
        "sample_count",
        "spec",
        "validation_snapshot",
    )

    def __init__(
        self,
        *,
        request: InferenceRequest,
        spec: ModelSpec,
        compat_key: BatchCompatibilityKey,
        admission_ns: int,
        enqueued_ns: int,
        batch_deadline_ns: int,
        request_deadline_ns: int | None,
        future: asyncio.Future[InferenceResponse],
        on_execution_complete: Callable[[], None] | None,
        validation_snapshot: ArtifactBatchValidationSnapshot | None,
    ) -> None:
        self.request = request
        self.spec = spec
        self.compat_key = compat_key
        self.admission_ns = admission_ns
        self.enqueued_ns = enqueued_ns
        self.batch_deadline_ns = batch_deadline_ns
        self.request_deadline_ns = request_deadline_ns
        self.future = future
        self.on_execution_complete = on_execution_complete
        self.validation_snapshot = validation_snapshot
        self.sample_count = int(request.tensor.shape[0])
        self.bytes_size = request.tensor.byte_size
        self.cancelled_before_dispatch = False
        self.exec_hook_fired = False
        self._exec_lock = threading.Lock()

    def fire_exec_complete_once(self) -> None:
        """Invoke ``on_execution_complete`` strictly once across all threads."""
        with self._exec_lock:
            if self.exec_hook_fired:
                return
            self.exec_hook_fired = True
            hook = self.on_execution_complete
        if hook is not None:
            hook()

    @property
    def effective_deadline_ns(self) -> int:
        if self.request_deadline_ns is None:
            return self.batch_deadline_ns
        return min(self.batch_deadline_ns, self.request_deadline_ns)


@dataclass(frozen=True)
class ScheduledBatch:
    """Formed aggregate batch of compatible requests ready for one worker dispatch."""

    batch_id: str
    compat_key: BatchCompatibilityKey
    items: tuple[QueuedInferenceRequest, ...]
    offsets: tuple[tuple[int, int], ...]
    total_samples: int
    total_input_bytes: int
    formed_ns: int
    formation_time_ms: float
    trigger_reason: str
    precision: PrecisionKind
    execution_mode: ExecutionMode
    spec: ModelSpec = field(repr=False)
    native_exec: NativeExecutionConfig | None = None


@dataclass(frozen=True)
class BatchSchedulerMetrics:
    """Bounded, immutable observability snapshot for dynamic batching."""

    enabled: bool
    submitted_requests: int
    completed_requests: int
    rejected_requests: int
    failed_requests: int
    cancelled_requests: int
    timed_out_requests: int
    outstanding_requests: int
    queued_requests: int
    queued_tensor_bytes: int
    in_flight_batches: int
    total_batches_executed: int
    total_samples_completed: int
    mean_effective_batch_size: float
    batch_fill_ratio: float
    batch_size_distribution: dict[int, int]
    queue_wait_ms_p50: float
    queue_wait_ms_p95: float
    queue_wait_ms_p99: float
    batch_formation_ms_p50: float
    batch_formation_ms_p95: float
    batch_exec_ms_p50: float
    batch_exec_ms_p95: float
    request_latency_ms_p50: float
    request_latency_ms_p95: float
    request_latency_ms_p99: float
    requests_per_sec: float
    samples_per_sec: float
    max_batch_size: int
    max_queue_delay_ms: float
    max_queue_requests: int
    max_queue_tensor_bytes: int
    uptime_s: float
    memory_batch_reductions: int = 0
    memory_batch_rejections: int = 0
