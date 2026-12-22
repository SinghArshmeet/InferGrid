"""Lifecycle state, metadata, health, and telemetry counter contracts."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from engine.contracts.configuration import (
    BackendType,
    DeviceKind,
    ModelIdentity,
    PrecisionKind,
    TensorSpec,
)
from engine.contracts.responses import MemoryUsage


class ModelLifecycleState(StrEnum):
    """Authoritative states for an in-memory model instance inside a worker."""

    UNLOADED = "unloaded"
    LOADING = "loading"
    WARMING = "warming"
    READY = "ready"
    DRAINING = "draining"
    FAILED = "failed"


@dataclass(frozen=True)
class ModelMetadata:
    """Immutable runtime metadata describing a loaded model instance."""

    identity: ModelIdentity
    architecture: str
    backend: BackendType
    device: DeviceKind
    device_index: int
    precision: PrecisionKind
    weights_id: str
    pretrained_loaded: bool
    parameter_count: int
    weight_size_mib: float
    input_spec: TensorSpec
    output_spec: TensorSpec
    min_batch_size: int
    max_batch_size: int
    allow_tf32: bool


@dataclass(frozen=True)
class ModelStatus:
    """Current lifecycle state and diagnostics for one model instance."""

    identity: ModelIdentity
    state: ModelLifecycleState
    backend: str
    device: str
    precision: str
    metadata: ModelMetadata | None = None
    memory: MemoryUsage | None = None
    last_error: str | None = None
    in_flight_requests: int = 0
    load_duration_ms: float | None = None
    warmup_duration_ms: float | None = None


@dataclass(frozen=True)
class RuntimeCountersSnapshot:
    """Lightweight atomic-snapshot counters for runtime observability."""

    accepted: int
    succeeded: int
    failed: int
    rejected: int
    timed_out: int
    cancelled: int
    pending: int
    loaded_models: int


@dataclass(frozen=True)
class HardwareCapabilities:
    """Verified hardware and memory capability report sampled inside the worker."""

    backend_version: str
    cuda_available: bool
    device_index: int = 0
    device_hardware_identity: str | None = None
    gpu_total_mib: float | None = None
    gpu_free_mib: float | None = None
    gpu_allocated_mib: float | None = None
    gpu_reserved_mib: float | None = None
    cpu_total_mib: float | None = None
    cpu_available_mib: float | None = None


@dataclass(frozen=True)
class RuntimeHealth:
    """Health snapshot describing runtime, worker, and loaded models."""

    status: str  # "healthy", "degraded", or "stopped"
    worker_alive: bool
    worker_pid: int | None
    worker_restarts: int
    queue_depth: int
    queue_capacity: int
    loaded_models: int
    ready_models: int
    counters: RuntimeCountersSnapshot
    memory: MemoryUsage | None = None
    device_hardware_identity: str | None = None
    detail: str | None = None
