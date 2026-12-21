"""Hardware, environment, and NVML/CUDA telemetry collection."""

from __future__ import annotations

import contextlib
import os
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ProcessGpuMemory:
    """PyTorch CUDA allocator metrics scoped strictly to this Python process."""

    allocated_mib: float
    peak_allocated_mib: float
    peak_reserved_mib: float


@dataclass(frozen=True)
class DeviceNvmlSnapshot:
    """Device-wide telemetry from NVML (distinct from process allocator stats)."""

    available: bool
    reason: str | None
    driver_version: str | None = None
    total_mib: float | None = None
    used_mib: float | None = None
    free_mib: float | None = None
    gpu_util_pct: int | None = None
    mem_util_pct: int | None = None
    temperature_c: int | None = None
    power_w: float | None = None


@dataclass(frozen=True)
class SystemMemorySnapshot:
    """Host/WSL memory snapshot read from /proc/meminfo."""

    total_mib: float | None
    available_mib: float | None
    used_mib: float | None


@dataclass(frozen=True)
class HardwareEnvironment:
    """Complete hardware and software provenance recorded with each benchmark run."""

    os_release: str
    kernel: str
    architecture: str
    cpu_model: str
    logical_cpus: int
    physical_cores: int | None
    python_version: str
    git_revision: str | None
    torch_version: str | None
    torchvision_version: str | None
    numpy_version: str | None
    cuda_version: str | None
    cudnn_version: str | None
    gpu_name: str | None
    gpu_compute_capability: str | None
    driver_version: str | None
    nvml_snapshot: dict[str, Any]
    system_memory: dict[str, Any]
    is_wsl: bool
    env_flags: dict[str, str | None]


def get_git_revision() -> str | None:
    """Return short HEAD revision if the repo has commits, else ``None``."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],  # noqa: S607
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    rev = completed.stdout.strip()
    return rev or None


def read_system_memory() -> SystemMemorySnapshot:
    """Read Linux memory totals and availability from ``/proc/meminfo``."""
    info: dict[str, int] = {}
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2 and parts[0].endswith(":"):
                    info[parts[0][:-1]] = int(parts[1])
    except OSError:
        return SystemMemorySnapshot(total_mib=None, available_mib=None, used_mib=None)

    total_kb = info.get("MemTotal")
    avail_kb = info.get("MemAvailable")
    if total_kb is None or avail_kb is None:
        return SystemMemorySnapshot(total_mib=None, available_mib=None, used_mib=None)
    total_mib = round(total_kb / 1024.0, 2)
    avail_mib = round(avail_kb / 1024.0, 2)
    return SystemMemorySnapshot(
        total_mib=total_mib,
        available_mib=avail_mib,
        used_mib=round(total_mib - avail_mib, 2),
    )


def _read_cpu_info() -> tuple[str, int | None]:
    model = platform.processor() or "unknown"
    cores: set[tuple[str, str]] = set()
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            phys_id = "0"
            core_id: str | None = None
            for line in f:
                if line.startswith("model name") and ":" in line:
                    model = line.split(":", 1)[1].strip()
                elif line.startswith("physical id") and ":" in line:
                    phys_id = line.split(":", 1)[1].strip()
                elif line.startswith("core id") and ":" in line:
                    core_id = line.split(":", 1)[1].strip()
                    cores.add((phys_id, core_id))
    except OSError:
        return model, None
    return model, len(cores) if cores else None


def _read_os_release() -> str:
    try:
        with open("/etc/os-release", encoding="utf-8") as f:
            for line in f:
                if line.startswith("PRETTY_NAME="):
                    return line.split("=", 1)[1].strip().strip('"')
    except OSError:
        pass
    return platform.platform()


def capture_nvml_snapshot(device_index: int = 0) -> DeviceNvmlSnapshot:
    """Query device-wide GPU metrics through NVML (graceful on WSL limits)."""
    try:
        import pynvml
    except ImportError:
        return DeviceNvmlSnapshot(available=False, reason="nvidia-ml-py not installed")

    try:
        pynvml.nvmlInit()
    except Exception as exc:
        return DeviceNvmlSnapshot(available=False, reason=f"nvmlInit failed: {exc}")

    try:
        driver_raw = pynvml.nvmlSystemGetDriverVersion()
        driver_ver = driver_raw.decode() if isinstance(driver_raw, bytes) else str(driver_raw)
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)

        gpu_util: int | None = None
        mem_util: int | None = None
        temp_c: int | None = None
        power_w: float | None = None

        try:
            rates = pynvml.nvmlDeviceGetUtilizationRates(handle)
            gpu_util = int(rates.gpu)
            mem_util = int(rates.memory)
        except Exception:
            gpu_util = None
            mem_util = None

        try:
            temp_c = int(pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU))
        except Exception:
            temp_c = None

        try:
            power_mw = int(pynvml.nvmlDeviceGetPowerUsage(handle))
            power_w = round(power_mw / 1000.0, 2)
        except Exception:
            power_w = None

        return DeviceNvmlSnapshot(
            available=True,
            reason=None,
            driver_version=driver_ver,
            total_mib=round(mem.total / (1024.0 * 1024.0), 2),
            used_mib=round(mem.used / (1024.0 * 1024.0), 2),
            free_mib=round(mem.free / (1024.0 * 1024.0), 2),
            gpu_util_pct=gpu_util,
            mem_util_pct=mem_util,
            temperature_c=temp_c,
            power_w=power_w,
        )
    except Exception as exc:
        return DeviceNvmlSnapshot(available=False, reason=f"NVML query failed: {exc}")
    finally:
        with contextlib.suppress(Exception):
            pynvml.nvmlShutdown()


def capture_process_gpu_memory(device_index: int = 0) -> ProcessGpuMemory | None:
    """Return PyTorch CUDA allocator stats for the current process."""
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    mib = 1024.0 * 1024.0
    return ProcessGpuMemory(
        allocated_mib=round(torch.cuda.memory_allocated(device_index) / mib, 2),
        peak_allocated_mib=round(torch.cuda.max_memory_allocated(device_index) / mib, 2),
        peak_reserved_mib=round(torch.cuda.max_memory_reserved(device_index) / mib, 2),
    )


def check_vram_available(
    estimated_required_mib: float,
    headroom_mib: int,
    device_index: int = 0,
) -> tuple[bool, float | None, str]:
    """Check whether free VRAM accommodates ``estimated_required_mib + headroom_mib``."""
    nvml = capture_nvml_snapshot(device_index)
    free_mib = nvml.free_mib
    if free_mib is None:
        try:
            import torch

            if torch.cuda.is_available():
                free_bytes, _total_bytes = torch.cuda.mem_get_info(device_index)
                free_mib = round(free_bytes / (1024.0 * 1024.0), 2)
        except Exception:
            free_mib = None

    if free_mib is None:
        return False, None, "Unable to query free GPU memory."

    needed = estimated_required_mib + headroom_mib
    if free_mib < needed:
        return (
            False,
            free_mib,
            (
                f"Insufficient free VRAM: {free_mib:.1f} MiB free < "
                f"{needed:.1f} MiB required ({estimated_required_mib:.1f} est + "
                f"{headroom_mib} headroom)."
            ),
        )
    return True, free_mib, f"{free_mib:.1f} MiB free (>= {needed:.1f} MiB required)."


def collect_hardware_environment() -> HardwareEnvironment:
    """Collect full hardware, OS, driver, and ML library provenance."""
    cpu_model, physical_cores = _read_cpu_info()
    nvml = capture_nvml_snapshot()
    sys_mem = read_system_memory()
    is_wsl = "microsoft" in platform.release().lower() or os.path.exists("/dev/dxg")

    torch_ver: str | None = None
    tv_ver: str | None = None
    np_ver: str | None = None
    cuda_ver: str | None = None
    cudnn_ver: str | None = None
    gpu_name: str | None = None
    gpu_cc: str | None = None

    try:
        import numpy

        np_ver = numpy.__version__
    except ImportError:
        pass

    try:
        import torchvision

        tv_ver = torchvision.__version__
    except ImportError:
        pass

    try:
        import torch

        torch_ver = torch.__version__
        cuda_ver = torch.version.cuda
        cudnn_raw = torch.backends.cudnn.version()  # type: ignore[no-untyped-call]
        cudnn_ver = str(cudnn_raw) if cudnn_raw is not None else None
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            major, minor = torch.cuda.get_device_capability(0)
            gpu_cc = f"{major}.{minor}"
    except ImportError:
        pass

    env_keys = (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "CUDA_VISIBLE_DEVICES",
        "CUBLAS_WORKSPACE_CONFIG",
    )
    env_flags = {key: os.environ.get(key) for key in env_keys}

    return HardwareEnvironment(
        os_release=_read_os_release(),
        kernel=platform.release(),
        architecture=platform.machine(),
        cpu_model=cpu_model,
        logical_cpus=os.cpu_count() or 0,
        physical_cores=physical_cores,
        python_version=sys.version.split()[0],
        git_revision=get_git_revision(),
        torch_version=torch_ver,
        torchvision_version=tv_ver,
        numpy_version=np_ver,
        cuda_version=cuda_ver,
        cudnn_version=cudnn_ver,
        gpu_name=gpu_name,
        gpu_compute_capability=gpu_cc,
        driver_version=nvml.driver_version,
        nvml_snapshot=asdict(nvml),
        system_memory=asdict(sys_mem),
        is_wsl=is_wsl,
        env_flags=env_flags,
    )
