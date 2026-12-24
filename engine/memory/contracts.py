"""Immutable typed contracts for Phase 8 single-GPU memory management.

All internal accounting uses integer **bytes**. Display helpers convert to
MiB (1,048,576 bytes). Overlapping memory categories (for example, PyTorch
allocated vs reserved bytes, or device used vs allocator reserved) are kept
strictly distinct and never summed together.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

BYTES_PER_MIB = 1024 * 1024


def bytes_to_mib(num_bytes: int | None) -> float | None:
    """Convert integer bytes to MiB rounded to 2 decimals, preserving ``None``."""
    if num_bytes is None:
        return None
    return round(num_bytes / BYTES_PER_MIB, 2)


def mib_to_bytes(mib: float) -> int:
    """Convert a non-negative finite MiB figure into integer bytes (ceil)."""
    if not math.isfinite(mib) or mib < 0.0:
        raise ValueError(f"MiB value must be finite and >= 0, got {mib!r}.")
    return math.ceil(mib * BYTES_PER_MIB)


class MemoryPressureLevel(StrEnum):
    """Derived memory pressure classification based on non-overlapping capacity."""

    NORMAL = "normal"
    ELEVATED = "elevated"
    HIGH = "high"
    CRITICAL = "critical"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class MemoryManagementConfig:
    """Validated memory-management defaults tuned conservatively for an 8 GB GPU."""

    enabled: bool = False
    gpu_headroom_bytes: int = 512 * BYTES_PER_MIB  # 512 MiB safety reserve
    cpu_headroom_bytes: int = 512 * BYTES_PER_MIB  # 512 MiB host RAM reserve
    elevated_threshold: float = 0.70
    high_threshold: float = 0.85
    critical_threshold: float = 0.93
    snapshot_max_age_ms: float = 5000.0
    max_pending_reservations: int = 16
    eviction_enabled: bool = False  # explicitly disabled by default
    max_eviction_attempts: int = 2
    profile_store_max_entries: int = 256
    max_oom_retries: int = 1
    workspace_safety_multiplier: float = 1.25
    synthetic_budget_bytes: int | None = None  # optional test/benchmark cap

    def __post_init__(self) -> None:
        if self.gpu_headroom_bytes < 0 or self.cpu_headroom_bytes < 0:
            raise ValueError("Headroom bytes must be non-negative.")
        if not (
            0.0 < self.elevated_threshold < self.high_threshold < self.critical_threshold <= 1.0
        ):
            raise ValueError("Thresholds must satisfy 0 < elevated < high < critical <= 1.0.")
        if not math.isfinite(self.snapshot_max_age_ms) or self.snapshot_max_age_ms <= 0.0:
            raise ValueError("snapshot_max_age_ms must be finite and > 0.")
        if self.max_pending_reservations <= 0:
            raise ValueError("max_pending_reservations must be positive.")
        if self.max_eviction_attempts < 0:
            raise ValueError("max_eviction_attempts must be >= 0.")
        if self.profile_store_max_entries <= 0:
            raise ValueError("profile_store_max_entries must be positive.")
        if self.max_oom_retries < 0 or self.max_oom_retries > 1:
            raise ValueError("max_oom_retries must be 0 or 1 (at most one controlled retry).")
        if (
            not math.isfinite(self.workspace_safety_multiplier)
            or self.workspace_safety_multiplier < 1.0
        ):
            raise ValueError("workspace_safety_multiplier must be finite and >= 1.0.")
        if self.synthetic_budget_bytes is not None and self.synthetic_budget_bytes <= 0:
            raise ValueError("synthetic_budget_bytes must be positive when set.")


@dataclass(frozen=True)
class GpuMemorySnapshot:
    """Point-in-time GPU memory telemetry keeping overlapping categories distinct.

    Relationships (NOT additive!):
    - ``allocator_allocated_bytes <= allocator_reserved_bytes``
    - ``device_used_bytes = device_total_bytes - device_free_bytes`` (when known)
    - ``external_used_bytes ~= max(0, device_used_bytes - allocator_reserved_bytes)``
      (captures CUDA context overhead + external GPU processes; approximate)
    - ``effective_free_bytes = max(0, device_free_bytes - pending_load - pending_workspace)``
      (logical reservations are cleared once reflected in ``device_free_bytes``)
    """

    device_index: int = 0
    device_name: str | None = None
    device_total_bytes: int | None = None
    device_free_bytes: int | None = None
    device_used_bytes: int | None = None
    allocator_allocated_bytes: int | None = None
    allocator_reserved_bytes: int | None = None
    allocator_peak_allocated_bytes: int | None = None
    allocator_peak_reserved_bytes: int | None = None
    inactive_split_bytes: int | None = None
    allocation_retries: int | None = None
    allocator_oom_count: int | None = None
    external_used_bytes: int | None = None
    pending_load_reserved_bytes: int = 0
    pending_workspace_reserved_bytes: int = 0
    nvml_available: bool = False
    cuda_initialized: bool = False
    worker_generation: int = 0
    monotonic_ns: int = 0
    pressure_level: MemoryPressureLevel = MemoryPressureLevel.UNKNOWN
    source: str = "unavailable"
    notes: str | None = None

    @property
    def total_pending_reserved_bytes(self) -> int:
        return self.pending_load_reserved_bytes + self.pending_workspace_reserved_bytes

    @property
    def effective_free_bytes(self) -> int | None:
        if self.device_free_bytes is None:
            return None
        return max(0, self.device_free_bytes - self.total_pending_reserved_bytes)

    def age_ms(self, now_ns: int | None = None) -> float:
        if self.monotonic_ns <= 0:
            return math.inf
        ref = now_ns if now_ns is not None else time.monotonic_ns()
        return max(0.0, (ref - self.monotonic_ns) / 1_000_000.0)

    def is_fresh(self, max_age_ms: float, now_ns: int | None = None) -> bool:
        return self.age_ms(now_ns) <= max_age_ms

    def to_display_dict(self, now_ns: int | None = None) -> dict[str, Any]:
        """Return a JSON-safe telemetry dictionary with both bytes and MiB views."""
        age = self.age_ms(now_ns)
        return {
            "device_index": self.device_index,
            "device_name": self.device_name,
            "device_total_bytes": self.device_total_bytes,
            "device_total_mib": bytes_to_mib(self.device_total_bytes),
            "device_free_bytes": self.device_free_bytes,
            "device_free_mib": bytes_to_mib(self.device_free_bytes),
            "device_used_bytes": self.device_used_bytes,
            "device_used_mib": bytes_to_mib(self.device_used_bytes),
            "allocator_allocated_bytes": self.allocator_allocated_bytes,
            "allocator_allocated_mib": bytes_to_mib(self.allocator_allocated_bytes),
            "allocator_reserved_bytes": self.allocator_reserved_bytes,
            "allocator_reserved_mib": bytes_to_mib(self.allocator_reserved_bytes),
            "allocator_peak_allocated_bytes": self.allocator_peak_allocated_bytes,
            "allocator_peak_allocated_mib": bytes_to_mib(self.allocator_peak_allocated_bytes),
            "allocator_peak_reserved_bytes": self.allocator_peak_reserved_bytes,
            "allocator_peak_reserved_mib": bytes_to_mib(self.allocator_peak_reserved_bytes),
            "inactive_split_bytes": self.inactive_split_bytes,
            "inactive_split_mib": bytes_to_mib(self.inactive_split_bytes),
            "allocation_retries": self.allocation_retries,
            "allocator_oom_count": self.allocator_oom_count,
            "external_used_bytes": self.external_used_bytes,
            "external_used_mib": bytes_to_mib(self.external_used_bytes),
            "pending_load_reserved_bytes": self.pending_load_reserved_bytes,
            "pending_load_reserved_mib": bytes_to_mib(self.pending_load_reserved_bytes),
            "pending_workspace_reserved_bytes": self.pending_workspace_reserved_bytes,
            "pending_workspace_reserved_mib": bytes_to_mib(self.pending_workspace_reserved_bytes),
            "effective_free_bytes": self.effective_free_bytes,
            "effective_free_mib": bytes_to_mib(self.effective_free_bytes),
            "nvml_available": self.nvml_available,
            "cuda_initialized": self.cuda_initialized,
            "worker_generation": self.worker_generation,
            "pressure_level": self.pressure_level.value,
            "snapshot_age_ms": round(age, 3) if math.isfinite(age) else None,
            "source": self.source,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class ModelMemoryProfileKey:
    """Strict provenance key preventing silent reuse of incompatible memory profiles."""

    architecture: str
    artifact_sha256: str | None
    backend: str
    backend_version: str
    device_type: str
    device_hardware_identity: str
    gpu_architecture: str
    precision: str
    input_shape: tuple[int, ...]
    input_dtype: str
    batch_size: int
    allow_tf32: bool = False


@dataclass(frozen=True)
class ModelMemoryProfile:
    """Measured isolated memory profile for a single provenance-keyed configuration."""

    key: ModelMemoryProfileKey
    baseline_allocated_bytes: int
    model_load_allocated_bytes: int
    model_load_reserved_bytes: int
    warmup_peak_allocated_bytes: int
    peak_inference_allocated_bytes: int
    peak_inference_reserved_bytes: int
    incremental_batch_workspace_bytes: int
    post_inference_allocated_bytes: int
    post_unload_allocated_bytes: int | None
    post_unload_reserved_bytes: int | None
    measured_at_ns: int
    source: str = "measured_isolated"
    isolated_window: bool = True

    @property
    def persistent_bytes(self) -> int:
        return max(self.model_load_allocated_bytes, self.post_inference_allocated_bytes)

    def recommended_load_bytes(self, safety_multiplier: float = 1.25) -> int:
        """Conservative load + workspace byte estimate derived from isolated measurement."""
        peak = max(
            self.model_load_reserved_bytes,
            self.peak_inference_allocated_bytes,
            self.model_load_allocated_bytes + self.incremental_batch_workspace_bytes,
        )
        return math.ceil(max(0, peak) * safety_multiplier)

    def to_public_dict(self) -> dict[str, Any]:
        """Return safe summary omitting local filesystem paths or secret identifiers."""
        k = self.key
        return {
            "architecture": k.architecture,
            "artifact_sha256_prefix": k.artifact_sha256[:12] if k.artifact_sha256 else None,
            "backend": k.backend,
            "backend_version": k.backend_version,
            "device_type": k.device_type,
            "device_hardware_identity": k.device_hardware_identity,
            "gpu_architecture": k.gpu_architecture,
            "precision": k.precision,
            "input_shape": list(k.input_shape),
            "input_dtype": k.input_dtype,
            "batch_size": k.batch_size,
            "allow_tf32": k.allow_tf32,
            "model_load_allocated_mib": bytes_to_mib(self.model_load_allocated_bytes),
            "model_load_reserved_mib": bytes_to_mib(self.model_load_reserved_bytes),
            "peak_inference_allocated_mib": bytes_to_mib(self.peak_inference_allocated_bytes),
            "peak_inference_reserved_mib": bytes_to_mib(self.peak_inference_reserved_bytes),
            "incremental_batch_workspace_mib": bytes_to_mib(self.incremental_batch_workspace_bytes),
            "post_unload_allocated_mib": bytes_to_mib(self.post_unload_allocated_bytes),
            "post_unload_reserved_mib": bytes_to_mib(self.post_unload_reserved_bytes),
            "source": self.source,
            "isolated_window": self.isolated_window,
        }


@dataclass(frozen=True)
class MemoryReservation:
    """Logical reservation held while a model loads or an aggregate batch executes."""

    reservation_id: str
    owner_id: str
    kind: str  # "load" | "workspace"
    device_type: str  # "cuda" | "cpu"
    reserved_bytes: int
    worker_generation: int
    created_ns: int
    reflected_in_device_free: bool = False


@dataclass(frozen=True)
class MemoryAdmissionDecision:
    """Structured decision emitted by ``ResourceAdmissionController``."""

    admitted: bool
    pressure_level: MemoryPressureLevel
    reason: str
    required_bytes: int
    headroom_bytes: int
    device_free_bytes: int | None
    pending_reserved_bytes: int
    effective_free_bytes: int | None
    used_profile: bool = False
    eviction_attempted: bool = False
    evicted_keys: tuple[str, ...] = ()


@dataclass(frozen=True)
class EvictionCandidate:
    """Complete live ownership state evaluated before considering a model for eviction."""

    runtime_key: str
    deployment_id: str | None
    model_id: str
    version: str
    estimated_reclaim_bytes: int
    last_used_ns: int
    is_active: bool = False
    is_required_ready: bool = False
    is_pinned: bool = False
    is_reserved_for_transition: bool = False
    queued_requests: int = 0
    active_leases: int = 0
    physical_in_flight: int = 0
    lifecycle_state: str = "ready"
    ownership_certain: bool = True
    explicitly_evictable: bool = False

    @property
    def is_eligible(self) -> bool:
        """Strictly return True ONLY if every single safety precondition passes."""
        return (
            self.explicitly_evictable
            and self.ownership_certain
            and not self.is_active
            and not self.is_required_ready
            and not self.is_pinned
            and not self.is_reserved_for_transition
            and self.queued_requests == 0
            and self.active_leases == 0
            and self.physical_in_flight == 0
            and self.lifecycle_state == "ready"
        )


@dataclass(frozen=True)
class MemoryManagementMetrics:
    """Bounded, immutable observability summary for memory management."""

    enabled: bool
    eviction_enabled: bool
    pressure_level: MemoryPressureLevel
    worker_generation: int
    admissions_accepted: int
    admissions_rejected: int
    telemetry_unavailable_rejections: int
    stale_snapshot_rejections: int
    active_reservations: int
    total_reserved_load_bytes: int
    total_reserved_workspace_bytes: int
    batch_reductions: int
    batch_memory_rejections: int
    oom_events: int
    oom_recovered: int
    oom_unrecovered: int
    oom_retries_attempted: int
    evictions_attempted: int
    evictions_succeeded: int
    evictions_skipped_ineligible: int
    profile_hits: int
    profile_misses: int
    profile_count: int
    snapshot_refresh_count: int = 0
