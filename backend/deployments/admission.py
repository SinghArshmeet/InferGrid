"""Minimal serialized resource admission controller for single-GPU Phase 6."""

from __future__ import annotations

import asyncio
from uuid import uuid4

from engine.contracts.metadata import HardwareCapabilities

from backend.deployments.contracts import ResourceAdmissionResult
from backend.deployments.exceptions import DeploymentError, DeploymentErrorCode

# Conservative model-specific VRAM estimates (MiB) including weights, activations,
# cuDNN workspaces, and allocator fragmentation overhead (NOT file size alone).
CONSERVATIVE_VRAM_ESTIMATES_MIB: dict[tuple[str, str], float] = {
    ("tiny_conv", "fp32"): 64.0,
    ("tiny_conv", "fp16"): 48.0,
    ("resnet18", "fp32"): 512.0,
    ("resnet18", "fp16"): 384.0,
    ("resnet50", "fp32"): 1024.0,
    ("resnet50", "fp16"): 768.0,
}

# Conservative CPU RAM estimates (MiB).
CONSERVATIVE_CPU_ESTIMATES_MIB: dict[str, float] = {
    "tiny_conv": 64.0,
    "resnet18": 256.0,
    "resnet50": 512.0,
}

DEFAULT_GPU_HEADROOM_MIB = 512.0
DEFAULT_CPU_HEADROOM_MIB = 512.0


def estimate_required_memory_mib(
    *,
    architecture: str,
    device_type: str,
    precision: str,
    artifact_size_bytes: int,
    max_batch_size: int = 1,
    override_mib: float | None = None,
) -> float:
    """Return a conservative loading memory estimate in MiB.

    Never relies solely on raw artifact file size: applies architecture baselines
    plus a conservative activation/allocator multiplier scaled gently by batch size.
    """
    if override_mib is not None:
        if override_mib <= 0:
            raise DeploymentError(
                DeploymentErrorCode.INVALID_CONFIGURATION,
                "estimated_vram_mib override must be strictly positive.",
            )
        return float(override_mib)

    file_mib = artifact_size_bytes / (1024.0 * 1024.0)
    arch = architecture.strip().lower()
    batch_factor = 1.0 + max(0, max_batch_size - 1) * 0.08

    if device_type == "cuda":
        base = CONSERVATIVE_VRAM_ESTIMATES_MIB.get((arch, precision))
        if base is None:
            # Conservative fallback: 4x file size + 256 MiB workspace/allocator margin.
            base = max(256.0, file_mib * 4.0 + 256.0)
        return round(max(base, file_mib * 3.0) * batch_factor, 2)

    base = CONSERVATIVE_CPU_ESTIMATES_MIB.get(arch)
    if base is None:
        base = max(128.0, file_mib * 2.5 + 128.0)
    return round(max(base, file_mib * 2.0) * batch_factor, 2)


class ResourceAdmissionController:
    """Coordinates serialized load-time resource reservations for a single runtime.

    Prevents two concurrent deployments from both observing the same free VRAM
    and simultaneously overcommitting the GPU.
    """

    def __init__(
        self,
        *,
        gpu_headroom_mib: float = DEFAULT_GPU_HEADROOM_MIB,
        cpu_headroom_mib: float = DEFAULT_CPU_HEADROOM_MIB,
    ) -> None:
        self._gpu_headroom_mib = gpu_headroom_mib
        self._cpu_headroom_mib = cpu_headroom_mib
        self._lock = asyncio.Lock()
        self._gpu_reservations: dict[str, float] = {}
        self._cpu_reservations: dict[str, float] = {}

    @property
    def reserved_gpu_mib(self) -> float:
        return round(sum(self._gpu_reservations.values()), 2)

    @property
    def reserved_cpu_mib(self) -> float:
        return round(sum(self._cpu_reservations.values()), 2)

    async def admit_and_reserve(
        self,
        *,
        device_type: str,
        capabilities: HardwareCapabilities,
        estimated_required_mib: float,
        require_telemetry: bool = True,
    ) -> ResourceAdmissionResult:
        """Atomically evaluate resource headroom and reserve estimated capacity."""
        async with self._lock:
            if device_type == "cuda":
                if not capabilities.cuda_available:
                    raise DeploymentError(
                        DeploymentErrorCode.DEVICE_UNAVAILABLE,
                        "CUDA is unavailable in the inference worker; cannot deploy to cuda.",
                    )
                free_mib = capabilities.gpu_free_mib
                in_flight = self.reserved_gpu_mib
                if free_mib is None:
                    if require_telemetry:
                        raise DeploymentError(
                            DeploymentErrorCode.TELEMETRY_UNAVAILABLE,
                            "GPU memory telemetry is unavailable; admission denied by policy.",
                        )
                    eff_free: float | None = None
                else:
                    eff_free = round(free_mib - in_flight, 2)
                    needed = estimated_required_mib + self._gpu_headroom_mib
                    if eff_free < needed:
                        raise DeploymentError(
                            DeploymentErrorCode.INSUFFICIENT_RESOURCES,
                            f"Insufficient GPU memory: effective free {eff_free:.1f} MiB < "
                            f"required {estimated_required_mib:.1f} MiB + "
                            f"{self._gpu_headroom_mib:.1f} MiB headroom "
                            f"(raw free={free_mib:.1f} MiB, reserved={in_flight:.1f} MiB).",
                        )

                res_id = str(uuid4())
                self._gpu_reservations[res_id] = estimated_required_mib
                return ResourceAdmissionResult(
                    admitted=True,
                    device_type="cuda",
                    device_identity=capabilities.device_hardware_identity,
                    estimated_required_mib=estimated_required_mib,
                    safety_headroom_mib=self._gpu_headroom_mib,
                    available_before_mib=free_mib,
                    in_flight_reserved_mib=in_flight,
                    effective_available_mib=eff_free,
                    reservation_id=res_id,
                )

            if device_type == "cpu":
                avail_mib = capabilities.cpu_available_mib
                in_flight = self.reserved_cpu_mib
                if avail_mib is None:
                    if require_telemetry:
                        raise DeploymentError(
                            DeploymentErrorCode.TELEMETRY_UNAVAILABLE,
                            "CPU memory telemetry is unavailable; admission denied by policy.",
                        )
                    eff_avail: float | None = None
                else:
                    eff_avail = round(avail_mib - in_flight, 2)
                    needed = estimated_required_mib + self._cpu_headroom_mib
                    if eff_avail < needed:
                        raise DeploymentError(
                            DeploymentErrorCode.INSUFFICIENT_RESOURCES,
                            f"Insufficient CPU RAM: effective available {eff_avail:.1f} MiB < "
                            f"required {estimated_required_mib:.1f} MiB + "
                            f"{self._cpu_headroom_mib:.1f} MiB headroom.",
                        )

                res_id = str(uuid4())
                self._cpu_reservations[res_id] = estimated_required_mib
                return ResourceAdmissionResult(
                    admitted=True,
                    device_type="cpu",
                    device_identity="cpu",
                    estimated_required_mib=estimated_required_mib,
                    safety_headroom_mib=self._cpu_headroom_mib,
                    available_before_mib=avail_mib,
                    in_flight_reserved_mib=in_flight,
                    effective_available_mib=eff_avail,
                    reservation_id=res_id,
                )

            raise DeploymentError(
                DeploymentErrorCode.DEVICE_UNAVAILABLE,
                f"Unsupported deployment device '{device_type}'.",
            )

    async def release(self, reservation_id: str | None) -> None:
        """Release a previously acquired load-time reservation (idempotent)."""
        if reservation_id is None:
            return
        async with self._lock:
            self._gpu_reservations.pop(reservation_id, None)
            self._cpu_reservations.pop(reservation_id, None)
