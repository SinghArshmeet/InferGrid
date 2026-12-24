"""Backend-independent GPU memory contracts, profiling, telemetry, and eviction policy."""

from engine.memory.contracts import (
    BYTES_PER_MIB,
    EvictionCandidate,
    GpuMemorySnapshot,
    MemoryAdmissionDecision,
    MemoryManagementConfig,
    MemoryManagementMetrics,
    MemoryPressureLevel,
    MemoryReservation,
    ModelMemoryProfile,
    ModelMemoryProfileKey,
    bytes_to_mib,
    mib_to_bytes,
)
from engine.memory.eviction import select_eviction_candidates
from engine.memory.profiles import ModelMemoryProfileStore
from engine.memory.telemetry import (
    classify_memory_pressure,
    collect_cuda_memory_snapshot,
    compute_conservative_fallback_bytes,
    estimate_incremental_workspace_bytes,
)

__all__ = [
    "BYTES_PER_MIB",
    "EvictionCandidate",
    "GpuMemorySnapshot",
    "MemoryAdmissionDecision",
    "MemoryManagementConfig",
    "MemoryManagementMetrics",
    "MemoryPressureLevel",
    "MemoryReservation",
    "ModelMemoryProfile",
    "ModelMemoryProfileKey",
    "ModelMemoryProfileStore",
    "bytes_to_mib",
    "classify_memory_pressure",
    "collect_cuda_memory_snapshot",
    "compute_conservative_fallback_bytes",
    "estimate_incremental_workspace_bytes",
    "mib_to_bytes",
    "select_eviction_candidates",
]
