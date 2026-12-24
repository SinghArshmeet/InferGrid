"""Worker-side CUDA/NVML telemetry, pressure classification, and fallback estimators.

Strict isolation rules:
- ``collect_cuda_memory_snapshot()`` only queries ``torch.cuda`` when CUDA is
  already initialized (or ``probe_cuda=True`` inside the worker process).
- Never initializes a CUDA context inside the FastAPI parent process.
- Unsupported metrics return ``None`` rather than fabricated zeroes.
"""

from __future__ import annotations

import math
import sys
import time
from typing import Any

from engine.memory.contracts import (
    BYTES_PER_MIB,
    GpuMemorySnapshot,
    MemoryManagementConfig,
    MemoryPressureLevel,
    ModelMemoryProfile,
)

# Conservative static VRAM baselines (bytes) used ONLY when no matching measured
# profile exists. Mirrors Phase 6 baselines in byte units.
CONSERVATIVE_FALLBACK_VRAM_BYTES: dict[tuple[str, str], int] = {
    ("tiny_conv", "fp32"): 64 * BYTES_PER_MIB,
    ("tiny_conv", "fp16"): 48 * BYTES_PER_MIB,
    ("resnet18", "fp32"): 512 * BYTES_PER_MIB,
    ("resnet18", "fp16"): 384 * BYTES_PER_MIB,
    ("resnet50", "fp32"): 1024 * BYTES_PER_MIB,
    ("resnet50", "fp16"): 768 * BYTES_PER_MIB,
}

# Conservative incremental activation workspace per extra sample (bytes) when no
# measured profile exists.
CONSERVATIVE_SAMPLE_WORKSPACE_BYTES: dict[tuple[str, str], int] = {
    ("tiny_conv", "fp32"): 2 * BYTES_PER_MIB,
    ("tiny_conv", "fp16"): 1 * BYTES_PER_MIB,
    ("resnet18", "fp32"): 24 * BYTES_PER_MIB,
    ("resnet18", "fp16"): 12 * BYTES_PER_MIB,
    ("resnet50", "fp32"): 48 * BYTES_PER_MIB,
    ("resnet50", "fp16"): 24 * BYTES_PER_MIB,
}


def classify_memory_pressure(
    *,
    device_total_bytes: int | None,
    device_free_bytes: int | None,
    pending_reserved_bytes: int = 0,
    config: MemoryManagementConfig | None = None,
) -> MemoryPressureLevel:
    """Classify memory pressure from effective utilization ratio."""
    if device_total_bytes is None or device_total_bytes <= 0 or device_free_bytes is None:
        return MemoryPressureLevel.UNKNOWN
    cfg = config if config is not None else MemoryManagementConfig()
    effective_free = max(0, device_free_bytes - max(0, pending_reserved_bytes))
    effective_used = max(0, device_total_bytes - effective_free)
    ratio = effective_used / device_total_bytes
    if ratio >= cfg.critical_threshold:
        return MemoryPressureLevel.CRITICAL
    if ratio >= cfg.high_threshold:
        return MemoryPressureLevel.HIGH
    if ratio >= cfg.elevated_threshold:
        return MemoryPressureLevel.ELEVATED
    return MemoryPressureLevel.NORMAL


def compute_conservative_fallback_bytes(
    *,
    architecture: str,
    device_type: str,
    precision: str,
    artifact_size_bytes: int,
    max_batch_size: int = 1,
) -> int:
    """Compute conservative loading+workspace fallback memory in bytes."""
    arch = architecture.strip().lower()
    prec = precision.strip().lower()
    batch_factor = 1.0 + max(0, max_batch_size - 1) * 0.08
    if device_type == "cuda":
        base = CONSERVATIVE_FALLBACK_VRAM_BYTES.get((arch, prec))
        if base is None:
            base = max(256 * BYTES_PER_MIB, artifact_size_bytes * 4 + 256 * BYTES_PER_MIB)
        floor = max(base, artifact_size_bytes * 3)
        return math.ceil(floor * batch_factor)

    cpu_base_map = {
        "tiny_conv": 64 * BYTES_PER_MIB,
        "resnet18": 256 * BYTES_PER_MIB,
        "resnet50": 512 * BYTES_PER_MIB,
    }
    base_cpu = cpu_base_map.get(arch)
    if base_cpu is None:
        base_cpu = max(
            128 * BYTES_PER_MIB, math.ceil(artifact_size_bytes * 2.5) + 128 * BYTES_PER_MIB
        )
    floor_cpu = max(base_cpu, artifact_size_bytes * 2)
    return math.ceil(floor_cpu * batch_factor)


def estimate_incremental_workspace_bytes(
    *,
    architecture: str,
    precision: str,
    batch_size: int,
    input_tensor_bytes: int,
    profile: ModelMemoryProfile | None = None,
    safety_multiplier: float = 1.25,
) -> int:
    """Estimate temporary activation/workspace bytes for an inference batch."""
    if profile is not None:
        base_ws = max(profile.incremental_batch_workspace_bytes, input_tensor_bytes * 2)
        return math.ceil(base_ws * safety_multiplier)
    per_sample = CONSERVATIVE_SAMPLE_WORKSPACE_BYTES.get(
        (architecture.strip().lower(), precision.strip().lower()),
        32 * BYTES_PER_MIB,
    )
    est = max(per_sample * max(1, batch_size), input_tensor_bytes * 4)
    return math.ceil(est * safety_multiplier)


def _query_nvml_memory(device_index: int) -> tuple[bool, int | None, int | None, str | None]:
    """Query NVML device-wide total/free bytes without raising if unavailable."""
    try:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        raw_name = pynvml.nvmlDeviceGetName(handle)
        name = (
            raw_name.decode("utf-8", errors="replace")
            if isinstance(raw_name, bytes)
            else str(raw_name)
        )
        return True, int(info.total), int(info.free), name
    except Exception:
        return False, None, None, None


def collect_cuda_memory_snapshot(
    *,
    device_index: int = 0,
    probe_cuda: bool = False,
    worker_generation: int = 0,
    pending_load_reserved_bytes: int = 0,
    pending_workspace_reserved_bytes: int = 0,
    extra_oom_count: int = 0,
    config: MemoryManagementConfig | None = None,
) -> GpuMemorySnapshot:
    """Collect a non-overlapping GPU memory snapshot inside the worker process.

    Never initializes CUDA unless ``probe_cuda=True``. Returns ``None`` for any
    unsupported or unavailable measurement rather than fabricated zeroes.
    """
    now = time.monotonic_ns()
    torch: Any = sys.modules.get("torch")
    if torch is None and probe_cuda:
        try:
            import torch as _torch

            torch = _torch
        except ImportError:
            torch = None

    nvml_ok, nvml_total, nvml_free, nvml_name = _query_nvml_memory(device_index)
    cuda_init = bool(torch is not None and torch.cuda.is_initialized())
    cuda_avail = bool(torch is not None and (cuda_init or probe_cuda) and torch.cuda.is_available())

    dev_name: str | None = nvml_name
    dev_total: int | None = nvml_total
    dev_free: int | None = nvml_free
    alloc_bytes: int | None = None
    res_bytes: int | None = None
    peak_alloc: int | None = None
    peak_res: int | None = None
    inactive_split: int | None = None
    alloc_retries: int | None = None
    alloc_ooms: int | None = None
    notes: str | None = None

    if cuda_avail and torch is not None:
        try:
            if dev_name is None:
                dev_name = str(torch.cuda.get_device_name(device_index))
            free_b, total_b = torch.cuda.mem_get_info(device_index)
            dev_free = int(free_b)
            dev_total = int(total_b)
            cuda_init = True
        except Exception as exc:
            notes = f"cuda_mem_get_info_unavailable:{type(exc).__name__}"

        if cuda_init:
            try:
                alloc_bytes = int(torch.cuda.memory_allocated(device_index))
                res_bytes = int(torch.cuda.memory_reserved(device_index))
                peak_alloc = int(torch.cuda.max_memory_allocated(device_index))
                peak_res = int(torch.cuda.max_memory_reserved(device_index))
            except Exception:  # noqa: S110
                pass
            try:
                stats = torch.cuda.memory_stats(device_index)
                if "inactive_split_bytes.all.current" in stats:
                    inactive_split = int(stats["inactive_split_bytes.all.current"])
                if "num_alloc_retries" in stats:
                    alloc_retries = int(stats["num_alloc_retries"])
                if "num_ooms" in stats:
                    alloc_ooms = int(stats["num_ooms"]) + max(0, extra_oom_count)
            except Exception:
                if extra_oom_count > 0:
                    alloc_ooms = extra_oom_count

    dev_used: int | None = (
        max(0, dev_total - dev_free) if dev_total is not None and dev_free is not None else None
    )
    ext_used: int | None = (
        max(0, dev_used - res_bytes) if dev_used is not None and res_bytes is not None else None
    )

    if cuda_init and nvml_ok:
        source = "torch_cuda+nvml"
    elif cuda_init:
        source = "torch_cuda"
    elif nvml_ok:
        source = "nvml"
    else:
        source = "unavailable"
        if notes is None:
            notes = "No CUDA context or NVML telemetry available."

    pressure = classify_memory_pressure(
        device_total_bytes=dev_total,
        device_free_bytes=dev_free,
        pending_reserved_bytes=pending_load_reserved_bytes + pending_workspace_reserved_bytes,
        config=config,
    )
    return GpuMemorySnapshot(
        device_index=device_index,
        device_name=dev_name,
        device_total_bytes=dev_total,
        device_free_bytes=dev_free,
        device_used_bytes=dev_used,
        allocator_allocated_bytes=alloc_bytes,
        allocator_reserved_bytes=res_bytes,
        allocator_peak_allocated_bytes=peak_alloc,
        allocator_peak_reserved_bytes=peak_res,
        inactive_split_bytes=inactive_split,
        allocation_retries=alloc_retries,
        allocator_oom_count=alloc_ooms,
        external_used_bytes=ext_used,
        pending_load_reserved_bytes=pending_load_reserved_bytes,
        pending_workspace_reserved_bytes=pending_workspace_reserved_bytes,
        nvml_available=nvml_ok,
        cuda_initialized=cuda_init,
        worker_generation=worker_generation,
        monotonic_ns=now,
        pressure_level=pressure,
        source=source,
        notes=notes,
    )
