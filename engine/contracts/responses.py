"""Backend-neutral inference response, timing, and memory usage contracts."""

from __future__ import annotations

from dataclasses import dataclass

from engine.contracts.configuration import ModelIdentity, PrecisionKind
from engine.contracts.native_exec import CompactTopKOutput
from engine.contracts.requests import TensorPayload


@dataclass(frozen=True)
class MemoryUsage:
    """Process-local and optional device-wide memory snapshot reported by a worker."""

    cpu_rss_mib: float | None = None
    gpu_allocated_mib: float | None = None
    gpu_reserved_mib: float | None = None
    gpu_peak_allocated_mib: float | None = None
    gpu_peak_reserved_mib: float | None = None
    gpu_total_mib: float | None = None
    gpu_free_mib: float | None = None
    cpu_available_mib: float | None = None


@dataclass(frozen=True)
class InferenceTiming:
    """Per-request latency breakdown in milliseconds.

    Timing intervals are recorded with monotonic clocks (and CUDA events for
    device-side kernel execution when enabled). Note that ``total_ms`` wraps
    end-to-end client-side latency including queue wait and IPC overhead;
    individual stage timings are sub-intervals of ``total_ms`` and must not
    be summed blindly with overlapping host/device spans.
    """

    admission_timestamp_ns: int
    queue_wait_ms: float = 0.0
    input_prep_ms: float = 0.0
    h2d_transfer_ms: float = 0.0
    model_exec_ms: float = 0.0
    d2h_transfer_ms: float = 0.0
    output_prep_ms: float = 0.0
    worker_total_ms: float = 0.0
    ipc_overhead_ms: float = 0.0
    total_ms: float = 0.0
    preprocess_ms: float = 0.0
    postprocess_ms: float = 0.0
    input_bytes: int = 0
    output_bytes: int = 0
    native_mode: str = "standard"
    workspace_reused: bool = False


@dataclass(frozen=True)
class InferenceResponse:
    """Completed inference output returned to callers."""

    request_id: str
    model: ModelIdentity
    backend: str
    device: str
    precision: PrecisionKind
    output: TensorPayload
    timing: InferenceTiming
    worker_pid: int | None = None
    batch_id: str | None = None
    batch_size: int = 1
    batch_queue_wait_ms: float | None = None
    batch_exec_ms: float | None = None
    is_batched: bool = False
    classification_output: CompactTopKOutput | None = None
