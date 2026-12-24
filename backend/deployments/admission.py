"""Resource admission controller for single-GPU deployment and memory safety."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import replace
from uuid import uuid4

from engine.contracts.metadata import HardwareCapabilities
from engine.memory.contracts import (
    BYTES_PER_MIB,
    EvictionCandidate,
    GpuMemorySnapshot,
    MemoryAdmissionDecision,
    MemoryManagementConfig,
    MemoryManagementMetrics,
    MemoryPressureLevel,
    MemoryReservation,
    ModelMemoryProfileKey,
    bytes_to_mib,
    mib_to_bytes,
)
from engine.memory.eviction import select_eviction_candidates
from engine.memory.profiles import ModelMemoryProfileStore
from engine.memory.telemetry import (
    classify_memory_pressure,
    compute_conservative_fallback_bytes,
)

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
    profile_store: ModelMemoryProfileStore | None = None,
    profile_key: ModelMemoryProfileKey | None = None,
    safety_multiplier: float = 1.25,
    enforce_floor: bool = True,
) -> float:
    """Return a conservative loading memory estimate in MiB.

    Prefers an exact provenance-matched measured profile when available.
    Caller-supplied ``override_mib`` may raise the estimate, but when
    ``enforce_floor=True`` it can never drop below the conservative floor
    (raw artifact weight size and 50% of conservative baseline) so callers
    cannot bypass safe admission.
    """
    fallback_bytes = compute_conservative_fallback_bytes(
        architecture=architecture,
        device_type=device_type,
        precision=precision,
        artifact_size_bytes=artifact_size_bytes,
        max_batch_size=max_batch_size,
    )
    if profile_store is not None and profile_key is not None:
        profile = profile_store.get(profile_key)
        if profile is not None:
            measured_bytes = profile.recommended_load_bytes(safety_multiplier=safety_multiplier)
            base_bytes = max(measured_bytes, artifact_size_bytes)
        else:
            base_bytes = fallback_bytes
    else:
        base_bytes = fallback_bytes

    if override_mib is not None:
        if override_mib <= 0:
            raise DeploymentError(
                DeploymentErrorCode.INVALID_CONFIGURATION,
                "estimated_vram_mib override must be strictly positive.",
            )
        override_bytes = mib_to_bytes(override_mib)
        if enforce_floor:
            # Never permit caller-supplied overrides to undercut the conservative
            # baseline (or the safety-adjusted measured profile when available).
            min_floor = max(artifact_size_bytes, base_bytes)
            return round(max(override_bytes, min_floor) / BYTES_PER_MIB, 2)
        return float(override_mib)

    return round(base_bytes / BYTES_PER_MIB, 2)


class ResourceAdmissionController:
    """Single authoritative coordinator for GPU/CPU load reservations and optional eviction.

    Guarantees:
    - Serializes concurrent admissions so two loads cannot claim the same free VRAM.
    - Tracks reservations in integer bytes tagged with ``worker_generation``.
    - Releases reservations strictly once (idempotent); reconciles cleanly on restart.
    - Avoids double-counting memory already reflected in physical ``device_free_bytes``.
    - Keeps optional LRU eviction disabled by default; under current Phase 6 deployment
      persistence (desired_state in {ACTIVE, READY}), persisted deployments are NOT
      evictable unless explicitly flagged as idle & evictable.
    """

    def __init__(
        self,
        *,
        gpu_headroom_mib: float = DEFAULT_GPU_HEADROOM_MIB,
        cpu_headroom_mib: float = DEFAULT_CPU_HEADROOM_MIB,
        memory_config: MemoryManagementConfig | None = None,
        profile_store: ModelMemoryProfileStore | None = None,
        workspace_bytes_provider: Callable[[], int] | None = None,
    ) -> None:
        self._gpu_headroom_mib = gpu_headroom_mib
        self._cpu_headroom_mib = cpu_headroom_mib
        self._workspace_bytes_provider = workspace_bytes_provider
        self._config = (
            memory_config
            if memory_config is not None
            else MemoryManagementConfig(
                gpu_headroom_bytes=mib_to_bytes(gpu_headroom_mib),
                cpu_headroom_bytes=mib_to_bytes(cpu_headroom_mib),
            )
        )
        self._profile_store = (
            profile_store
            if profile_store is not None
            else ModelMemoryProfileStore(max_entries=self._config.profile_store_max_entries)
        )
        self._lock = asyncio.Lock()
        self._reservations: dict[str, MemoryReservation] = {}
        self._worker_generation = 0
        self._admissions_accepted = 0
        self._admissions_rejected = 0
        self._telemetry_unavailable_rejections = 0
        self._stale_snapshot_rejections = 0
        self._evictions_attempted = 0
        self._evictions_succeeded = 0
        self._evictions_skipped_ineligible = 0
        self._last_pressure = MemoryPressureLevel.UNKNOWN

    @property
    def config(self) -> MemoryManagementConfig:
        return self._config

    @property
    def profile_store(self) -> ModelMemoryProfileStore:
        return self._profile_store

    def set_workspace_bytes_provider(self, provider: Callable[[], int] | None) -> None:
        """Bind a live reader for runtime aggregate workspace reservations."""
        self._workspace_bytes_provider = provider

    @property
    def active_workspace_bytes(self) -> int:
        """Live un-reflected workspace bytes from runtime (if wired)."""
        if self._workspace_bytes_provider is None:
            return 0
        return max(0, int(self._workspace_bytes_provider()))

    @property
    def reserved_gpu_bytes(self) -> int:
        return sum(
            r.reserved_bytes
            for r in self._reservations.values()
            if r.device_type == "cuda" and not r.reflected_in_device_free
        )

    @property
    def reserved_cpu_bytes(self) -> int:
        return sum(
            r.reserved_bytes
            for r in self._reservations.values()
            if r.device_type == "cpu" and not r.reflected_in_device_free
        )

    @property
    def reserved_gpu_mib(self) -> float:
        return round(self.reserved_gpu_bytes / BYTES_PER_MIB, 2)

    @property
    def reserved_cpu_mib(self) -> float:
        return round(self.reserved_cpu_bytes / BYTES_PER_MIB, 2)

    @property
    def active_reservation_count(self) -> int:
        return len(self._reservations)

    async def reconcile_worker_generation(self, new_generation: int) -> int:
        """Drop stale reservations owned by an exited/restarted worker generation."""
        async with self._lock:
            self._worker_generation = max(self._worker_generation, new_generation)
            stale = [
                rid
                for rid, res in self._reservations.items()
                if res.worker_generation < new_generation
            ]
            for rid in stale:
                del self._reservations[rid]
            return len(stale)

    async def mark_reflected_in_device_free(self, reservation_id: str | None) -> None:
        """Mark a reservation as reflected in physical telemetry to prevent double-counting."""
        if reservation_id is None:
            return
        async with self._lock:
            existing = self._reservations.get(reservation_id)
            if existing is not None and not existing.reflected_in_device_free:
                self._reservations[reservation_id] = replace(
                    existing, reflected_in_device_free=True
                )

    def metrics(self) -> MemoryManagementMetrics:
        p_count, p_hits, p_misses = self._profile_store.stats()
        load_b = sum(
            r.reserved_bytes
            for r in self._reservations.values()
            if r.kind == "load" and not r.reflected_in_device_free
        )
        ws_b = sum(
            r.reserved_bytes
            for r in self._reservations.values()
            if r.kind == "workspace" and not r.reflected_in_device_free
        )
        return MemoryManagementMetrics(
            enabled=self._config.enabled,
            eviction_enabled=self._config.eviction_enabled,
            pressure_level=self._last_pressure,
            worker_generation=self._worker_generation,
            admissions_accepted=self._admissions_accepted,
            admissions_rejected=self._admissions_rejected,
            telemetry_unavailable_rejections=self._telemetry_unavailable_rejections,
            stale_snapshot_rejections=self._stale_snapshot_rejections,
            active_reservations=len(self._reservations),
            total_reserved_load_bytes=load_b,
            total_reserved_workspace_bytes=ws_b,
            batch_reductions=0,
            batch_memory_rejections=0,
            oom_events=0,
            oom_recovered=0,
            oom_unrecovered=0,
            oom_retries_attempted=0,
            evictions_attempted=self._evictions_attempted,
            evictions_succeeded=self._evictions_succeeded,
            evictions_skipped_ineligible=self._evictions_skipped_ineligible,
            profile_hits=p_hits,
            profile_misses=p_misses,
            profile_count=p_count,
        )

    async def admit_with_snapshot(
        self,
        *,
        owner_id: str,
        snapshot: GpuMemorySnapshot,
        required_bytes: int,
        worker_generation: int,
        used_profile: bool = False,
        require_telemetry: bool = True,
        eviction_candidates: list[EvictionCandidate] | None = None,
        evict_fn: object | None = None,
    ) -> tuple[MemoryAdmissionDecision, MemoryReservation | None]:
        """Byte-accurate admission with freshness gate, reservation limit, and optional LRU."""
        if required_bytes <= 0:
            raise DeploymentError(
                DeploymentErrorCode.INVALID_CONFIGURATION,
                "required_bytes must be strictly positive.",
            )
        async with self._lock:
            headroom = self._config.gpu_headroom_bytes
            if len(self._reservations) >= self._config.max_pending_reservations:
                self._admissions_rejected += 1
                return (
                    MemoryAdmissionDecision(
                        admitted=False,
                        pressure_level=snapshot.pressure_level,
                        reason="Pending reservation limit reached.",
                        required_bytes=required_bytes,
                        headroom_bytes=headroom,
                        device_free_bytes=snapshot.device_free_bytes,
                        pending_reserved_bytes=self.reserved_gpu_bytes,
                        effective_free_bytes=snapshot.device_free_bytes,
                        used_profile=used_profile,
                    ),
                    None,
                )

            if not snapshot.is_fresh(self._config.snapshot_max_age_ms):
                self._stale_snapshot_rejections += 1
                if require_telemetry:
                    self._admissions_rejected += 1
                    return (
                        MemoryAdmissionDecision(
                            admitted=False,
                            pressure_level=MemoryPressureLevel.UNKNOWN,
                            reason="GPU memory snapshot is stale; refusing unsafe admission.",
                            required_bytes=required_bytes,
                            headroom_bytes=headroom,
                            device_free_bytes=snapshot.device_free_bytes,
                            pending_reserved_bytes=self.reserved_gpu_bytes,
                            effective_free_bytes=None,
                            used_profile=used_profile,
                        ),
                        None,
                    )

            free_b = snapshot.device_free_bytes
            ws_b = max(snapshot.pending_workspace_reserved_bytes, self.active_workspace_bytes)
            pending_b = self.reserved_gpu_bytes + ws_b
            evicted_keys: list[str] = []
            eviction_attempted = False
            if free_b is None:
                self._telemetry_unavailable_rejections += 1
                if require_telemetry:
                    self._admissions_rejected += 1
                    return (
                        MemoryAdmissionDecision(
                            admitted=False,
                            pressure_level=MemoryPressureLevel.UNKNOWN,
                            reason="GPU memory telemetry unavailable; admission denied by policy.",
                            required_bytes=required_bytes,
                            headroom_bytes=headroom,
                            device_free_bytes=None,
                            pending_reserved_bytes=pending_b,
                            effective_free_bytes=None,
                            used_profile=used_profile,
                        ),
                        None,
                    )
                eff_free: int | None = None
                pressure = MemoryPressureLevel.UNKNOWN
            else:
                eff_free = max(0, free_b - pending_b)
                pressure = classify_memory_pressure(
                    device_total_bytes=snapshot.device_total_bytes,
                    device_free_bytes=free_b,
                    pending_reserved_bytes=pending_b + required_bytes,
                    config=self._config,
                )
                needed = required_bytes + headroom
                if eff_free < needed and self._config.eviction_enabled and eviction_candidates:
                    eviction_attempted = True
                    deficit = needed - eff_free
                    chosen, skipped = select_eviction_candidates(
                        eviction_candidates,
                        required_bytes=deficit,
                        max_attempts=self._config.max_eviction_attempts,
                    )
                    self._evictions_skipped_ineligible += skipped
                    if callable(evict_fn):
                        for cand in chosen:
                            self._evictions_attempted += 1
                            ok = await evict_fn(cand)
                            if ok:
                                self._evictions_succeeded += 1
                                evicted_keys.append(cand.runtime_key)
                                free_b += max(0, cand.estimated_reclaim_bytes)
                        eff_free = max(0, free_b - pending_b)
                        pressure = classify_memory_pressure(
                            device_total_bytes=snapshot.device_total_bytes,
                            device_free_bytes=free_b,
                            pending_reserved_bytes=pending_b + required_bytes,
                            config=self._config,
                        )

                if eff_free < needed:
                    self._admissions_rejected += 1
                    self._last_pressure = pressure
                    return (
                        MemoryAdmissionDecision(
                            admitted=False,
                            pressure_level=pressure,
                            reason=(
                                f"Insufficient GPU memory: effective free "
                                f"{bytes_to_mib(eff_free)} MiB < required "
                                f"{bytes_to_mib(required_bytes)} MiB + "
                                f"{bytes_to_mib(headroom)} MiB headroom."
                            ),
                            required_bytes=required_bytes,
                            headroom_bytes=headroom,
                            device_free_bytes=free_b,
                            pending_reserved_bytes=pending_b,
                            effective_free_bytes=eff_free,
                            used_profile=used_profile,
                            eviction_attempted=eviction_attempted,
                            evicted_keys=tuple(evicted_keys),
                        ),
                        None,
                    )

            res = MemoryReservation(
                reservation_id=str(uuid4()),
                owner_id=owner_id,
                kind="load",
                device_type="cuda",
                reserved_bytes=required_bytes,
                worker_generation=worker_generation,
                created_ns=time.monotonic_ns(),
            )
            self._reservations[res.reservation_id] = res
            self._worker_generation = max(self._worker_generation, worker_generation)
            self._admissions_accepted += 1
            self._last_pressure = pressure
            return (
                MemoryAdmissionDecision(
                    admitted=True,
                    pressure_level=pressure,
                    reason="admitted",
                    required_bytes=required_bytes,
                    headroom_bytes=headroom,
                    device_free_bytes=free_b,
                    pending_reserved_bytes=pending_b,
                    effective_free_bytes=eff_free,
                    used_profile=used_profile,
                    eviction_attempted=eviction_attempted,
                    evicted_keys=tuple(evicted_keys),
                ),
                res,
            )

    async def admit_and_reserve(
        self,
        *,
        device_type: str,
        capabilities: HardwareCapabilities,
        estimated_required_mib: float,
        require_telemetry: bool = True,
        worker_generation: int = 0,
        owner_id: str = "deployment",
    ) -> ResourceAdmissionResult:
        """Atomically evaluate resource headroom and reserve estimated capacity."""
        req_bytes = mib_to_bytes(estimated_required_mib)
        async with self._lock:
            if device_type == "cuda":
                if not capabilities.cuda_available:
                    self._admissions_rejected += 1
                    raise DeploymentError(
                        DeploymentErrorCode.DEVICE_UNAVAILABLE,
                        "CUDA is unavailable in the inference worker; cannot deploy to cuda.",
                    )
                free_mib = capabilities.gpu_free_mib
                in_flight_b = self.reserved_gpu_bytes + self.active_workspace_bytes
                in_flight = round(in_flight_b / BYTES_PER_MIB, 2)
                if free_mib is None:
                    self._telemetry_unavailable_rejections += 1
                    if require_telemetry:
                        self._admissions_rejected += 1
                        raise DeploymentError(
                            DeploymentErrorCode.TELEMETRY_UNAVAILABLE,
                            "GPU memory telemetry is unavailable; admission denied by policy.",
                        )
                    eff_free: float | None = None
                    self._last_pressure = MemoryPressureLevel.UNKNOWN
                else:
                    eff_free = round(free_mib - in_flight, 2)
                    needed = estimated_required_mib + self._gpu_headroom_mib
                    if eff_free < needed:
                        self._admissions_rejected += 1
                        raise DeploymentError(
                            DeploymentErrorCode.INSUFFICIENT_RESOURCES,
                            f"Insufficient GPU memory: effective free {eff_free:.1f} MiB < "
                            f"required {estimated_required_mib:.1f} MiB + "
                            f"{self._gpu_headroom_mib:.1f} MiB headroom "
                            f"(raw free={free_mib:.1f} MiB, reserved={in_flight:.1f} MiB).",
                        )
                    total_b = (
                        mib_to_bytes(capabilities.gpu_total_mib)
                        if capabilities.gpu_total_mib is not None
                        else None
                    )
                    self._last_pressure = classify_memory_pressure(
                        device_total_bytes=total_b,
                        device_free_bytes=mib_to_bytes(free_mib),
                        pending_reserved_bytes=in_flight_b + req_bytes,
                        config=self._config,
                    )

                res = MemoryReservation(
                    reservation_id=str(uuid4()),
                    owner_id=owner_id,
                    kind="load",
                    device_type="cuda",
                    reserved_bytes=req_bytes,
                    worker_generation=worker_generation,
                    created_ns=time.monotonic_ns(),
                )
                self._reservations[res.reservation_id] = res
                self._worker_generation = max(self._worker_generation, worker_generation)
                self._admissions_accepted += 1
                return ResourceAdmissionResult(
                    admitted=True,
                    device_type="cuda",
                    device_identity=capabilities.device_hardware_identity,
                    estimated_required_mib=estimated_required_mib,
                    safety_headroom_mib=self._gpu_headroom_mib,
                    available_before_mib=free_mib,
                    in_flight_reserved_mib=in_flight,
                    effective_available_mib=eff_free,
                    reservation_id=res.reservation_id,
                )

            if device_type == "cpu":
                avail_mib = capabilities.cpu_available_mib
                in_flight_b = self.reserved_cpu_bytes
                in_flight = round(in_flight_b / BYTES_PER_MIB, 2)
                if avail_mib is None:
                    self._telemetry_unavailable_rejections += 1
                    if require_telemetry:
                        self._admissions_rejected += 1
                        raise DeploymentError(
                            DeploymentErrorCode.TELEMETRY_UNAVAILABLE,
                            "CPU memory telemetry is unavailable; admission denied by policy.",
                        )
                    eff_avail: float | None = None
                else:
                    eff_avail = round(avail_mib - in_flight, 2)
                    needed = estimated_required_mib + self._cpu_headroom_mib
                    if eff_avail < needed:
                        self._admissions_rejected += 1
                        raise DeploymentError(
                            DeploymentErrorCode.INSUFFICIENT_RESOURCES,
                            f"Insufficient CPU RAM: effective available {eff_avail:.1f} MiB < "
                            f"required {estimated_required_mib:.1f} MiB + "
                            f"{self._cpu_headroom_mib:.1f} MiB headroom.",
                        )

                res = MemoryReservation(
                    reservation_id=str(uuid4()),
                    owner_id=owner_id,
                    kind="load",
                    device_type="cpu",
                    reserved_bytes=req_bytes,
                    worker_generation=worker_generation,
                    created_ns=time.monotonic_ns(),
                )
                self._reservations[res.reservation_id] = res
                self._admissions_accepted += 1
                return ResourceAdmissionResult(
                    admitted=True,
                    device_type="cpu",
                    device_identity="cpu",
                    estimated_required_mib=estimated_required_mib,
                    safety_headroom_mib=self._cpu_headroom_mib,
                    available_before_mib=avail_mib,
                    in_flight_reserved_mib=in_flight,
                    effective_available_mib=eff_avail,
                    reservation_id=res.reservation_id,
                )

            raise DeploymentError(
                DeploymentErrorCode.DEVICE_UNAVAILABLE,
                f"Unsupported deployment device '{device_type}'.",
            )

    async def release(self, reservation_id: str | None) -> bool:
        """Release a previously acquired load-time reservation (idempotent, exact-once)."""
        if reservation_id is None:
            return False
        async with self._lock:
            return self._reservations.pop(reservation_id, None) is not None
