"""Public isolated-worker inference runtime manager (sync and async APIs)."""

from __future__ import annotations

import asyncio
import contextlib
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace

from engine.batching.contracts import BatchCompatibilityKey, BatchingConfig, BatchSchedulerMetrics
from engine.batching.scheduler import DynamicBatchScheduler
from engine.contracts.configuration import DeviceKind, ModelIdentity, ModelSpec
from engine.contracts.metadata import HardwareCapabilities, ModelStatus, RuntimeHealth
from engine.contracts.native_exec import (
    CompactTopKOutput,
    InputLayout,
    NativeAccelerationMode,
    NativeExecutionConfig,
    OutputMode,
    estimate_native_workspace_components,
)
from engine.contracts.requests import InferenceRequest
from engine.contracts.responses import InferenceResponse, InferenceTiming
from engine.memory.contracts import (
    GpuMemorySnapshot,
    MemoryManagementConfig,
    MemoryManagementMetrics,
    MemoryPressureLevel,
    ModelMemoryProfile,
    ModelMemoryProfileKey,
)
from engine.memory.profiles import ModelMemoryProfileStore
from engine.memory.telemetry import estimate_incremental_workspace_bytes
from engine.runtime.exceptions import EngineError, EngineErrorCode
from engine.runtime.precision import (
    ArtifactBatchValidationSnapshot,
    enforce_artifact_batch_eligibility,
    enforce_native_exec_eligibility,
    format_execution_config_signature,
)
from engine.runtime.validation import validate_input_payload
from engine.telemetry.statistics import RuntimeCounters
from engine.telemetry.timing import elapsed_ms, now_ns
from engine.workers.client import WorkerClient
from engine.workers.protocol import (
    IPCCommand,
    IPCMessage,
    gpu_memory_snapshot_from_dict,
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


@dataclass
class _NativeWorkspaceReservation:
    """Component-wise model-owned persistent CUDA workspace accounting.

    Separates ``pre`` / ``out_buf`` / ``post`` so sequential ``PREPROCESS_ONLY``
    and ``POSTPROCESS_ONLY`` retain both allocations, and separates ``committed``
    (worker completed allocation) from ``reflected`` (observed inside a later
    ``cudaMemGetInfo()`` snapshot) to eliminate double subtraction.
    """

    committed_pre: int = 0
    committed_out: int = 0
    committed_post: int = 0
    reserved_pre: int = 0
    reserved_out: int = 0
    reserved_post: int = 0
    reflected_pre: int = 0
    reflected_out: int = 0
    reflected_post: int = 0

    @property
    def total_reserved(self) -> int:
        return self.reserved_pre + self.reserved_out + self.reserved_post

    @property
    def total_unreflected(self) -> int:
        return (
            max(0, self.reserved_pre - self.reflected_pre)
            + max(0, self.reserved_out - self.reflected_out)
            + max(0, self.reserved_post - self.reflected_post)
        )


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
        memory_config: MemoryManagementConfig | None = None,
        memory_profile_store: ModelMemoryProfileStore | None = None,
        load_reserved_bytes_provider: Callable[[], int] | None = None,
        clock_ns: Callable[[], int] | None = None,
        refresh_min_interval_ms: float = 250.0,
        trt_manifest_signing_key: str | None = None,
    ) -> None:
        self._supervisor = WorkerSupervisor(
            max_queue_size=max_queue_size,
            startup_timeout_s=startup_timeout_s,
            trt_manifest_signing_key=trt_manifest_signing_key,
        )
        self._default_timeout_s = default_timeout_s
        self._counters = RuntimeCounters()
        self._lock = threading.Lock()
        self._load_reserved_bytes_provider = load_reserved_bytes_provider
        self._clock_ns: Callable[[], int] = clock_ns if clock_ns is not None else now_ns
        self._refresh_min_interval_ms = max(0.0, refresh_min_interval_ms)
        self._active_request_ids: set[str] = set()
        self._in_flight_by_key: dict[str, int] = {}
        self._loaded_specs: dict[str, ModelSpec] = {}
        self._last_used_ns: dict[str, int] = {}
        self._started = False
        self._memory_config = (
            memory_config if memory_config is not None else MemoryManagementConfig()
        )
        self._memory_profile_store = (
            memory_profile_store
            if memory_profile_store is not None
            else ModelMemoryProfileStore(max_entries=self._memory_config.profile_store_max_entries)
        )
        self._cached_gpu_snapshot: GpuMemorySnapshot | None = None
        self._backend_version: str = "unknown"
        self._backend_versions: dict[str, str] = {}
        self._refresh_in_flight = False
        self._last_refresh_attempt_ns = 0
        self._snapshot_refresh_count = 0
        self._oom_events = 0
        self._oom_recovered = 0
        self._oom_unrecovered = 0
        self._oom_retries_attempted = 0
        self._workspace_reservations: dict[str, int] = {}
        self._active_workspace_bytes = 0
        self._persistent_native_ws: dict[str, _NativeWorkspaceReservation] = {}
        self._pending_native_reqs: dict[str, tuple[str, int, int, int]] = {}
        self._batching_config = batching_config if batching_config is not None else BatchingConfig()
        self._batch_scheduler: DynamicBatchScheduler | None = (
            DynamicBatchScheduler(
                self._batching_config,
                self._execute_scheduled_batch,
                snapshot_provider=self._get_live_validation_snapshot,
                worker_slot_available=self._has_worker_queue_slot,
                memory_budget_check=(
                    self._check_batch_memory_budget if self._memory_config.enabled else None
                ),
                memory_reserve_fn=(
                    self._reserve_batch_memory if self._memory_config.enabled else None
                ),
                memory_release_fn=(
                    self._release_workspace if self._memory_config.enabled else None
                ),
                has_execution_hook=True,
            )
            if self._batching_config.enabled
            else None
        )

    @property
    def worker_generation(self) -> int:
        return self._supervisor.generation

    @property
    def memory_config(self) -> MemoryManagementConfig:
        return self._memory_config

    @property
    def memory_profile_store(self) -> ModelMemoryProfileStore:
        return self._memory_profile_store

    def get_last_used_ns(self, runtime_key: str) -> int:
        with self._lock:
            return self._last_used_ns.get(runtime_key, 0)

    def _reserve_workspace(self, request_id: str, amount_bytes: int) -> None:
        if amount_bytes <= 0:
            return
        with self._lock:
            if request_id in self._workspace_reservations:
                return
            self._workspace_reservations[request_id] = amount_bytes
            self._active_workspace_bytes += amount_bytes

    def _recompute_native_reserved_locked(self, model_key: str) -> None:
        entry = self._persistent_native_ws.get(model_key)
        if entry is None:
            return
        max_pre = entry.committed_pre
        max_out = entry.committed_out
        max_post = entry.committed_post
        for mk, p_pre, p_out, p_post in self._pending_native_reqs.values():
            if mk == model_key:
                if p_pre > max_pre:
                    max_pre = p_pre
                if p_out > max_out:
                    max_out = p_out
                if p_post > max_post:
                    max_post = p_post
        entry.reserved_pre = max_pre
        entry.reserved_out = max_out
        entry.reserved_post = max_post
        if (
            entry.committed_pre == 0
            and entry.committed_out == 0
            and entry.committed_post == 0
            and entry.total_reserved == 0
        ):
            self._persistent_native_ws.pop(model_key, None)

    def _rollback_native_reservation(self, request_id: str) -> None:
        with self._lock:
            rec = self._pending_native_reqs.pop(request_id, None)
            if rec is not None:
                self._recompute_native_reserved_locked(rec[0])

    def _commit_native_reservation(self, request_id: str) -> None:
        with self._lock:
            rec = self._pending_native_reqs.pop(request_id, None)
            if rec is None:
                return
            mk, p_pre, p_out, p_post = rec
            entry = self._persistent_native_ws.get(mk)
            if entry is None:
                entry = _NativeWorkspaceReservation()
                self._persistent_native_ws[mk] = entry
            if p_pre > entry.committed_pre:
                entry.committed_pre = p_pre
            if p_out > entry.committed_out:
                entry.committed_out = p_out
            if p_post > entry.committed_post:
                entry.committed_post = p_post
            self._recompute_native_reserved_locked(mk)

    def _release_workspace(self, request_id: str) -> None:
        with self._lock:
            removed = self._workspace_reservations.pop(request_id, None)
            if removed is not None:
                self._active_workspace_bytes = max(0, self._active_workspace_bytes - removed)
            rec = self._pending_native_reqs.pop(request_id, None)
            if rec is not None:
                self._recompute_native_reserved_locked(rec[0])

    def _total_native_reserved_locked(self) -> int:
        return sum(e.total_reserved for e in self._persistent_native_ws.values())

    def _total_native_unreflected_locked(self) -> int:
        return sum(e.total_unreflected for e in self._persistent_native_ws.values())

    def set_load_reserved_bytes_provider(self, provider: Callable[[], int] | None) -> None:
        """Bind a live reader for un-reflected deployment load reservations."""
        with self._lock:
            self._load_reserved_bytes_provider = provider

    @property
    def active_workspace_bytes(self) -> int:
        with self._lock:
            return self._active_workspace_bytes + self._total_native_reserved_locked()

    @property
    def persistent_native_workspace_bytes(self) -> int:
        """Total GPU bytes reserved for model-owned persistent native CUDA workspaces."""
        with self._lock:
            return self._total_native_reserved_locked()

    @property
    def unreflected_native_workspace_bytes(self) -> int:
        """Persistent native CUDA bytes not yet observed in ``cached.device_free_bytes``."""
        with self._lock:
            return self._total_native_unreflected_locked()

    def schedule_async_snapshot_refresh(self, *, device_index: int = 0) -> bool:
        """Coalesced, rate-limited background refresh (never blocks caller or loop)."""
        now = self._clock_ns()
        with self._lock:
            if self._refresh_in_flight:
                return False
            if (
                self._last_refresh_attempt_ns > 0
                and (now - self._last_refresh_attempt_ns) / 1_000_000.0
                < self._refresh_min_interval_ms
            ):
                return False
            if not self._supervisor.is_alive():
                return False
            self._refresh_in_flight = True
            self._last_refresh_attempt_ns = now
            target_gen = self._supervisor.generation

        def _bg_refresh() -> None:
            try:
                snap = self.get_gpu_memory_snapshot(
                    device_index=device_index,
                    refresh=True,
                    expected_generation=target_gen,
                    timeout_s=3.0,
                )
                _ = snap
                if self._batch_scheduler is not None:
                    self._batch_scheduler.notify()
            except EngineError:
                pass
            finally:
                with self._lock:
                    self._refresh_in_flight = False

        threading.Thread(
            target=_bg_refresh,
            name="infergrid-mem-refresh",
            daemon=True,
        ).start()
        return True

    def get_gpu_memory_snapshot(
        self,
        *,
        device_index: int = 0,
        refresh: bool = False,
        probe_cuda: bool = False,
        expected_generation: int | None = None,
        timeout_s: float = 5.0,
    ) -> GpuMemorySnapshot:
        """Return a bounded cached GPU snapshot or refresh strictly inside the worker."""
        now = self._clock_ns()
        with self._lock:
            cached = self._cached_gpu_snapshot
            gen = self._supervisor.generation
        if (
            not refresh
            and cached is not None
            and cached.worker_generation == gen
            and cached.is_fresh(self._memory_config.snapshot_max_age_ms, now_ns=now)
        ):
            with self._lock:
                unref = self._active_workspace_bytes + self._total_native_unreflected_locked()
            return replace(cached, pending_workspace_reserved_bytes=unref)
        # Capture already-completed native allocations BEFORE issuing the worker
        # snapshot RPC so in-flight reservations cannot be marked reflected early.
        with self._lock:
            completed_before_rpc = {
                mk: (e.committed_pre, e.committed_out, e.committed_post)
                for mk, e in self._persistent_native_ws.items()
            }
        client = self._require_client()
        captured_gen = expected_generation if expected_generation is not None else gen
        msg = client.call_sync(
            IPCCommand.GET_GPU_MEMORY_SNAPSHOT,
            {"device_index": device_index, "probe_cuda": probe_cuda},
            timeout_s=timeout_s,
        )
        raw = gpu_memory_snapshot_from_dict(msg.header["payload"]["snapshot"])
        with self._lock:
            cur_gen = self._supervisor.generation
            if captured_gen == cur_gen:
                for mk, (c_pre, c_out, c_post) in completed_before_rpc.items():
                    entry = self._persistent_native_ws.get(mk)
                    if entry is not None:
                        if c_pre > entry.reflected_pre:
                            entry.reflected_pre = c_pre
                        if c_out > entry.reflected_out:
                            entry.reflected_out = c_out
                        if c_post > entry.reflected_post:
                            entry.reflected_post = c_post
            ws = self._active_workspace_bytes + self._total_native_unreflected_locked()
            snap = replace(
                raw,
                worker_generation=captured_gen,
                pending_workspace_reserved_bytes=ws,
            )
            # Never let a snapshot from an older worker generation overwrite current state.
            if captured_gen == cur_gen:
                self._cached_gpu_snapshot = snap
                self._snapshot_refresh_count += 1
                return snap
            if self._cached_gpu_snapshot is not None:
                return replace(
                    self._cached_gpu_snapshot,
                    pending_workspace_reserved_bytes=ws,
                )
            return snap

    def reset_peak_memory(self, *, device_index: int = 0, timeout_s: float = 5.0) -> bool:
        """Reset worker CUDA peak stats only when no inference is executing."""
        client = self._require_client()
        msg = client.call_sync(
            IPCCommand.RESET_PEAK_MEMORY,
            {"device_index": device_index},
            timeout_s=timeout_s,
        )
        return bool(msg.header["payload"].get("reset", False))

    def get_memory_management_metrics(self) -> MemoryManagementMetrics:
        """Return bounded memory-management metrics snapshot."""
        bs_metrics = self.get_batch_scheduler_metrics()
        p_count, p_hits, p_misses = self._memory_profile_store.stats()
        with self._lock:
            cached = self._cached_gpu_snapshot
            pressure = cached.pressure_level if cached is not None else MemoryPressureLevel.UNKNOWN
            return MemoryManagementMetrics(
                enabled=self._memory_config.enabled,
                eviction_enabled=self._memory_config.eviction_enabled,
                pressure_level=pressure,
                worker_generation=self._supervisor.generation,
                admissions_accepted=0,
                admissions_rejected=0,
                telemetry_unavailable_rejections=0,
                stale_snapshot_rejections=0,
                active_reservations=0,
                total_reserved_load_bytes=0,
                total_reserved_workspace_bytes=self._active_workspace_bytes,
                batch_reductions=bs_metrics.memory_batch_reductions if bs_metrics else 0,
                batch_memory_rejections=bs_metrics.memory_batch_rejections if bs_metrics else 0,
                oom_events=self._oom_events,
                oom_recovered=self._oom_recovered,
                oom_unrecovered=self._oom_unrecovered,
                oom_retries_attempted=self._oom_retries_attempted,
                evictions_attempted=0,
                evictions_succeeded=0,
                evictions_skipped_ineligible=0,
                profile_hits=p_hits,
                profile_misses=p_misses,
                profile_count=p_count,
                snapshot_refresh_count=self._snapshot_refresh_count,
            )

    def _lookup_profile_for_batch(
        self,
        compat_key: BatchCompatibilityKey,
        spec: ModelSpec,
        batch_size: int,
    ) -> ModelMemoryProfileKey:
        with self._lock:
            cached = self._cached_gpu_snapshot
            b_ver = self._backend_versions.get(compat_key.backend, self._backend_version)
        dev_hw = (
            cached.device_name or compat_key.device
            if cached is not None and compat_key.device == DeviceKind.CUDA.value
            else compat_key.device
        )
        return ModelMemoryProfileKey(
            architecture=spec.architecture,
            artifact_sha256=compat_key.artifact_sha256,
            backend=compat_key.backend,
            backend_version=b_ver,
            device_type=compat_key.device,
            device_hardware_identity=dev_hw,
            gpu_architecture=dev_hw,
            precision=compat_key.precision,
            input_shape=(batch_size, *compat_key.input_non_batch_shape),
            input_dtype=compat_key.input_dtype.value,
            batch_size=batch_size,
            allow_tf32=compat_key.allow_tf32,
        )

    def _evaluate_and_maybe_reserve_batch_memory(
        self,
        compat_key: BatchCompatibilityKey,
        spec: ModelSpec,
        batch_size: int,
        input_bytes: int,
        reserve_id: str | None = None,
    ) -> tuple[bool, str]:
        """Fast non-IPC memory check and optional atomic workspace reservation."""
        if not self._memory_config.enabled:
            return True, ""
        if (
            compat_key.device != DeviceKind.CUDA.value
            and self._memory_config.synthetic_budget_bytes is None
        ):
            return True, ""
        profile_key = self._lookup_profile_for_batch(compat_key, spec, batch_size)
        profile = self._memory_profile_store.get(profile_key)
        est_ws = estimate_incremental_workspace_bytes(
            architecture=spec.architecture,
            precision=compat_key.precision,
            batch_size=batch_size,
            input_tensor_bytes=input_bytes,
            profile=profile,
            safety_multiplier=self._memory_config.workspace_safety_multiplier,
        )
        need_pre = need_out = need_post = 0
        if compat_key.native_mode != "standard":
            eff_nat = NativeExecutionConfig(
                mode=NativeAccelerationMode(compat_key.native_mode),
                input_layout=InputLayout(compat_key.input_layout),
                preprocessing_id=compat_key.preprocessing_id,
                input_mean=compat_key.native_input_mean,
                input_std=compat_key.native_input_std,
                output_mode=OutputMode(compat_key.output_mode),
                top_k=compat_key.top_k,
                validation_profile_id=compat_key.validation_profile_id,
            )
            in_chw = (
                (
                    int(spec.input_spec.shape[1]),
                    int(spec.input_spec.shape[2]),
                    int(spec.input_spec.shape[3]),
                )
                if len(spec.input_spec.shape) == 4
                else (3, 1, 1)
            )
            out_cls = int(spec.output_spec.shape[-1]) if spec.output_spec.shape[-1] > 0 else 0
            b_val = spec.backend_config.backend.value
            need_pre, need_out, need_post = estimate_native_workspace_components(
                native_exec=eff_nat,
                batch_size=batch_size,
                alloc_batch_size=max(batch_size, spec.max_batch_size),
                input_chw=in_chw,
                num_classes=out_cls,
                include_in_buf=(b_val != "tensorrt"),
                include_output_buf=(b_val == "onnxruntime"),
            )
        trigger_refresh = False
        result: tuple[bool, str] | None = None
        now = self._clock_ns()
        with self._lock:
            if reserve_id is not None and reserve_id in self._workspace_reservations:
                return True, ""
            cached = self._cached_gpu_snapshot
            prev_entry = self._persistent_native_ws.get(spec.identity.key)
            prev_pre = prev_entry.reserved_pre if prev_entry is not None else 0
            prev_out = prev_entry.reserved_out if prev_entry is not None else 0
            prev_post = prev_entry.reserved_post if prev_entry is not None else 0
            native_delta = (
                max(0, need_pre - prev_pre)
                + max(0, need_out - prev_out)
                + max(0, need_post - prev_post)
            )
            total_need = est_ws + native_delta
            live_load_b = (
                max(0, int(self._load_reserved_bytes_provider()))
                if self._load_reserved_bytes_provider is not None
                else 0
            )
            if self._memory_config.synthetic_budget_bytes is not None:
                in_flight_ws = self._active_workspace_bytes + self._total_native_reserved_locked()
                avail = max(0, self._memory_config.synthetic_budget_bytes - in_flight_ws)
                if total_need > avail:
                    return (
                        False,
                        f"Batch workspace {total_need} B exceeds synthetic memory budget "
                        f"{avail} B.",
                    )
            elif (
                cached is None
                or cached.worker_generation != self._supervisor.generation
                or not cached.is_fresh(self._memory_config.snapshot_max_age_ms, now_ns=now)
            ):
                trigger_refresh = True
                if batch_size > 1:
                    result = (
                        False,
                        "GPU memory snapshot stale or unavailable; "
                        "capping batch size to 1 pending refresh.",
                    )
                else:
                    result = None
            elif cached.device_free_bytes is None:
                # Fresh-but-missing telemetry: conservative degraded mode (never unrestricted).
                trigger_refresh = True
                if batch_size > 1:
                    result = (
                        False,
                        "GPU memory telemetry unavailable (device_free_bytes missing); "
                        "capping batch size to 1 pending refresh.",
                    )
                else:
                    result = None
            else:
                # Only subtract unreflected persistent bytes; already-allocated workspaces
                # are reflected inside cached.device_free_bytes (no double subtraction).
                in_flight_ws = (
                    self._active_workspace_bytes + self._total_native_unreflected_locked()
                )
                pending_load = max(cached.pending_load_reserved_bytes, live_load_b)
                usable = max(
                    0,
                    cached.device_free_bytes
                    - pending_load
                    - in_flight_ws
                    - self._memory_config.gpu_headroom_bytes,
                )
                if total_need > usable:
                    return (
                        False,
                        f"Batch workspace {total_need} B exceeds usable GPU budget {usable} B.",
                    )
                # Proactively refresh before expiry so steady-state serving never hits
                # reactive stale bs=1 cliffs (hard cap still applies if refresh fails).
                if cached.age_ms(now_ns=now) >= 0.75 * self._memory_config.snapshot_max_age_ms:
                    trigger_refresh = True
                result = None

            if result is None:
                if reserve_id is not None:
                    if est_ws > 0:
                        self._workspace_reservations[reserve_id] = est_ws
                        self._active_workspace_bytes += est_ws
                    if need_pre > 0 or need_out > 0 or need_post > 0:
                        entry = self._persistent_native_ws.get(spec.identity.key)
                        if entry is None:
                            entry = _NativeWorkspaceReservation()
                            self._persistent_native_ws[spec.identity.key] = entry
                        self._pending_native_reqs[reserve_id] = (
                            spec.identity.key,
                            need_pre,
                            need_out,
                            need_post,
                        )
                        self._recompute_native_reserved_locked(spec.identity.key)
                if not trigger_refresh:
                    return True, ""

        if trigger_refresh:
            self.schedule_async_snapshot_refresh()
            if result is not None:
                return result
        return True, ""

    def _check_batch_memory_budget(
        self,
        compat_key: BatchCompatibilityKey,
        spec: ModelSpec,
        batch_size: int,
        input_bytes: int,
    ) -> tuple[bool, str]:
        """Fast non-IPC memory feasibility check for candidate dynamic batches."""
        return self._evaluate_and_maybe_reserve_batch_memory(
            compat_key, spec, batch_size, input_bytes, reserve_id=None
        )

    def _reserve_batch_memory(
        self,
        compat_key: BatchCompatibilityKey,
        spec: ModelSpec,
        batch_size: int,
        input_bytes: int,
        batch_id: str,
    ) -> tuple[bool, str]:
        """Atomically verify memory budget and reserve workspace before batch dispatch."""
        return self._evaluate_and_maybe_reserve_batch_memory(
            compat_key, spec, batch_size, input_bytes, reserve_id=f"batch-{batch_id}"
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
            self._last_used_ns.clear()
            self._active_request_ids.clear()
            self._in_flight_by_key.clear()
            self._cached_gpu_snapshot = None
            self._workspace_reservations.clear()
            self._active_workspace_bytes = 0
            self._persistent_native_ws.clear()
            self._pending_native_reqs.clear()
            self._refresh_in_flight = False
            self._last_refresh_attempt_ns = 0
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
            self._last_used_ns.clear()
            self._active_request_ids.clear()
            self._in_flight_by_key.clear()
            self._cached_gpu_snapshot = None
            self._workspace_reservations.clear()
            self._active_workspace_bytes = 0
            self._persistent_native_ws.clear()
            self._pending_native_reqs.clear()
            self._refresh_in_flight = False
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
        prof_raw = msg.header["payload"].get("memory_profile")
        if isinstance(prof_raw, dict):
            try:
                pk = ModelMemoryProfileKey(
                    architecture=str(prof_raw["architecture"]),
                    artifact_sha256=(
                        str(prof_raw["artifact_sha256"])
                        if prof_raw.get("artifact_sha256") is not None
                        else None
                    ),
                    backend=str(prof_raw["backend"]),
                    backend_version=str(prof_raw["backend_version"]),
                    device_type=str(prof_raw["device_type"]),
                    device_hardware_identity=str(prof_raw["device_hardware_identity"]),
                    gpu_architecture=str(prof_raw["gpu_architecture"]),
                    precision=str(prof_raw["precision"]),
                    input_shape=tuple(int(d) for d in prof_raw["input_shape"]),
                    input_dtype=str(prof_raw["input_dtype"]),
                    batch_size=int(prof_raw["batch_size"]),
                    allow_tf32=bool(prof_raw["allow_tf32"]),
                )
                profile = ModelMemoryProfile(
                    key=pk,
                    baseline_allocated_bytes=int(prof_raw["baseline_allocated_bytes"]),
                    model_load_allocated_bytes=int(prof_raw["model_load_allocated_bytes"]),
                    model_load_reserved_bytes=int(prof_raw["model_load_reserved_bytes"]),
                    warmup_peak_allocated_bytes=int(prof_raw["warmup_peak_allocated_bytes"]),
                    peak_inference_allocated_bytes=int(prof_raw["peak_inference_allocated_bytes"]),
                    peak_inference_reserved_bytes=int(prof_raw["peak_inference_reserved_bytes"]),
                    incremental_batch_workspace_bytes=int(
                        prof_raw["incremental_batch_workspace_bytes"]
                    ),
                    post_inference_allocated_bytes=int(prof_raw["post_inference_allocated_bytes"]),
                    post_unload_allocated_bytes=(
                        int(prof_raw["post_unload_allocated_bytes"])
                        if prof_raw.get("post_unload_allocated_bytes") is not None
                        else None
                    ),
                    post_unload_reserved_bytes=(
                        int(prof_raw["post_unload_reserved_bytes"])
                        if prof_raw.get("post_unload_reserved_bytes") is not None
                        else None
                    ),
                    measured_at_ns=int(prof_raw["measured_at_ns"]),
                    source=str(prof_raw.get("source") or "worker_load_warmup"),
                )
                self._memory_profile_store.put(profile)
                with self._lock:
                    if pk.backend_version and pk.backend_version != "unknown":
                        self._backend_versions[pk.backend] = pk.backend_version
                        if pk.backend == "pytorch":
                            self._backend_version = pk.backend_version
            except Exception:  # noqa: S110
                pass
        with self._lock:
            self._loaded_specs[spec.identity.key] = spec
            self._last_used_ns[spec.identity.key] = now_ns()
        if spec.backend_config.device is DeviceKind.CUDA:
            with contextlib.suppress(EngineError):
                self.get_gpu_memory_snapshot(
                    device_index=spec.backend_config.device_index,
                    refresh=True,
                    timeout_s=5.0,
                )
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
            removed_spec = self._loaded_specs.pop(identity.key, None)
            self._last_used_ns.pop(identity.key, None)
            self._persistent_native_ws.pop(identity.key, None)
            stale_reqs = [
                rid for rid, rec in self._pending_native_reqs.items() if rec[0] == identity.key
            ]
            for rid in stale_reqs:
                self._pending_native_reqs.pop(rid, None)
        unloaded = bool(msg.header["payload"].get("unloaded", False))
        if removed_spec is not None and removed_spec.backend_config.device is DeviceKind.CUDA:
            with contextlib.suppress(EngineError):
                self.get_gpu_memory_snapshot(
                    device_index=removed_spec.backend_config.device_index,
                    refresh=True,
                    timeout_s=5.0,
                )
        return unloaded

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
        backend: str = "pytorch",
        timeout_s: float = 10.0,
    ) -> HardwareCapabilities:
        """Query verified hardware and memory capabilities inside the worker process."""
        client = self._require_client()
        msg = client.call_sync(
            IPCCommand.GET_HARDWARE_CAPABILITIES,
            {"device_index": device_index, "probe_cuda": probe_cuda, "backend": backend},
            timeout_s=timeout_s,
        )
        caps = hardware_capabilities_from_dict(msg.header["payload"]["capabilities"])
        if caps.backend_version and caps.backend_version != "unknown":
            with self._lock:
                self._backend_versions[backend] = caps.backend_version
                if backend == "pytorch":
                    self._backend_version = caps.backend_version
        return caps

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
                base_sig = (
                    f"({','.join(str(d) for d in spec.input_spec.shape)}):"
                    f"{spec.input_spec.dtype.value}"
                )
                expected_sig = format_execution_config_signature(
                    input_signature=base_sig,
                    backend=cfg.backend.value,
                    device_type=cfg.device.value,
                    allow_tf32=cfg.precision.allow_tf32,
                    onnx_graph_opt_level=cfg.onnx_graph_opt_level,
                    onnx_enable_io_binding=cfg.onnx_enable_io_binding,
                    onnx_cudnn_conv_algo_search=cfg.onnx_cudnn_conv_algo_search,
                    trt_engine_sha256=cfg.artifact_sha256,
                    trt_profile_id=cfg.trt_profile_id,
                    trt_builder_opt_level=cfg.trt_builder_opt_level,
                    trt_fp16_io=cfg.trt_fp16_io,
                    normalize_input=spec.normalize_input,
                    input_mean=spec.input_mean,
                    input_std=spec.input_std,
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
                    expected_input_signature=expected_sig,
                    expected_backend=cfg.backend.value,
                )
                eff_native = (
                    request.native_exec if request.native_exec is not None else spec.native_exec
                )
                out_cls = (
                    int(spec.output_spec.shape[-1])
                    if spec.output_spec.shape and spec.output_spec.shape[-1] > 0
                    else 0
                )
                enforce_native_exec_eligibility(
                    spec_backend=cfg.backend.value,
                    device=cfg.device,
                    precision=cfg.precision.requested,
                    allow_tf32=cfg.precision.allow_tf32,
                    normalize_input=spec.normalize_input,
                    spec_input_mean=spec.input_mean,
                    spec_input_std=spec.input_std,
                    spec_output_classes=out_cls,
                    native_exec=eff_native,
                    execution_mode=mode,
                )
                validate_input_payload(spec, request.tensor, native_exec=eff_native)
            except EngineError:
                self._counters.inc_rejected()
                raise

            self._active_request_ids.add(request.request_id)
            self._in_flight_by_key[key] = self._in_flight_by_key.get(key, 0) + 1
            self._last_used_ns[key] = admission_ns
            self._counters.inc_accepted()
            est_ws = 0
            if (
                self._memory_config.enabled
                and request.request_id not in self._workspace_reservations
                and request.request_id not in self._pending_native_reqs
                and (
                    cfg.device is DeviceKind.CUDA
                    or self._memory_config.synthetic_budget_bytes is not None
                )
            ):
                dev_hw = (
                    self._cached_gpu_snapshot.device_name or cfg.device.value
                    if self._cached_gpu_snapshot is not None and cfg.device is DeviceKind.CUDA
                    else cfg.device.value
                )
                pk = ModelMemoryProfileKey(
                    architecture=spec.architecture,
                    artifact_sha256=cfg.artifact_sha256,
                    backend=cfg.backend.value,
                    backend_version=self._backend_versions.get(
                        cfg.backend.value, self._backend_version
                    ),
                    device_type=cfg.device.value,
                    device_hardware_identity=dev_hw,
                    gpu_architecture=dev_hw,
                    precision=cfg.precision.requested.value,
                    input_shape=request.tensor.shape,
                    input_dtype=request.tensor.dtype.value,
                    batch_size=int(request.tensor.shape[0]),
                    allow_tf32=cfg.precision.allow_tf32,
                )
                prof = self._memory_profile_store.get(pk)
                est_ws = estimate_incremental_workspace_bytes(
                    architecture=spec.architecture,
                    precision=cfg.precision.requested.value,
                    batch_size=int(request.tensor.shape[0]),
                    input_tensor_bytes=request.tensor.byte_size,
                    profile=prof,
                    safety_multiplier=self._memory_config.workspace_safety_multiplier,
                )
                in_chw = (
                    (
                        int(spec.input_spec.shape[1]),
                        int(spec.input_spec.shape[2]),
                        int(spec.input_spec.shape[3]),
                    )
                    if len(spec.input_spec.shape) == 4
                    else (3, 1, 1)
                )
                out_cls_m = (
                    int(spec.output_spec.shape[-1])
                    if spec.output_spec.shape and spec.output_spec.shape[-1] > 0
                    else 0
                )
                if eff_native is not None and eff_native.is_accelerated:
                    b_val = cfg.backend.value
                    need_pre, need_out, need_post = estimate_native_workspace_components(
                        native_exec=eff_native,
                        batch_size=int(request.tensor.shape[0]),
                        alloc_batch_size=max(int(request.tensor.shape[0]), spec.max_batch_size),
                        input_chw=in_chw,
                        num_classes=out_cls_m,
                        include_in_buf=(b_val != "tensorrt"),
                        include_output_buf=(b_val == "onnxruntime"),
                    )
                    # Caller already holds self._lock inside _prepare_infer().
                    prev_entry = self._persistent_native_ws.get(spec.identity.key)
                    prev_pre = prev_entry.reserved_pre if prev_entry is not None else 0
                    prev_out = prev_entry.reserved_out if prev_entry is not None else 0
                    prev_post = prev_entry.reserved_post if prev_entry is not None else 0
                    native_delta = (
                        max(0, need_pre - prev_pre)
                        + max(0, need_out - prev_out)
                        + max(0, need_post - prev_post)
                    )
                    total_need = est_ws + native_delta
                    if self._memory_config.synthetic_budget_bytes is not None:
                        in_flight_ws = (
                            self._active_workspace_bytes + self._total_native_reserved_locked()
                        )
                        avail = max(0, self._memory_config.synthetic_budget_bytes - in_flight_ws)
                        if total_need > avail:
                            self._active_request_ids.discard(request.request_id)
                            rem = self._in_flight_by_key.get(key, 0) - 1
                            if rem <= 0:
                                self._in_flight_by_key.pop(key, None)
                            else:
                                self._in_flight_by_key[key] = rem
                            self._counters.rollback_accepted_to_rejected()
                            raise EngineError(
                                EngineErrorCode.OUT_OF_MEMORY,
                                f"Direct inference workspace {total_need} B exceeds synthetic "
                                f"memory budget {avail} B.",
                            )
                    elif (
                        self._cached_gpu_snapshot is not None
                        and self._cached_gpu_snapshot.worker_generation
                        == self._supervisor.generation
                        and self._cached_gpu_snapshot.is_fresh(
                            self._memory_config.snapshot_max_age_ms, now_ns=admission_ns
                        )
                        and self._cached_gpu_snapshot.device_free_bytes is not None
                    ):
                        live_load_b = (
                            max(0, int(self._load_reserved_bytes_provider()))
                            if self._load_reserved_bytes_provider is not None
                            else 0
                        )
                        in_flight_ws = (
                            self._active_workspace_bytes + self._total_native_unreflected_locked()
                        )
                        pending_load = max(
                            self._cached_gpu_snapshot.pending_load_reserved_bytes, live_load_b
                        )
                        usable = max(
                            0,
                            self._cached_gpu_snapshot.device_free_bytes
                            - pending_load
                            - in_flight_ws
                            - self._memory_config.gpu_headroom_bytes,
                        )
                        if total_need > usable:
                            self._active_request_ids.discard(request.request_id)
                            rem = self._in_flight_by_key.get(key, 0) - 1
                            if rem <= 0:
                                self._in_flight_by_key.pop(key, None)
                            else:
                                self._in_flight_by_key[key] = rem
                            self._counters.rollback_accepted_to_rejected()
                            raise EngineError(
                                EngineErrorCode.OUT_OF_MEMORY,
                                f"Direct inference workspace {total_need} B exceeds usable "
                                f"GPU budget {usable} B.",
                            )
                    if need_pre > 0 or need_out > 0 or need_post > 0:
                        if prev_entry is None:
                            prev_entry = _NativeWorkspaceReservation()
                            self._persistent_native_ws[spec.identity.key] = prev_entry
                        self._pending_native_reqs[request.request_id] = (
                            spec.identity.key,
                            need_pre,
                            need_out,
                            need_post,
                        )
                        self._recompute_native_reserved_locked(spec.identity.key)
        if est_ws > 0:
            self._reserve_workspace(request.request_id, est_ws)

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
        if eff_native is not None:
            payload["native_exec"] = eff_native.to_dict()
        return admission_ns, payload

    def _finalize_request_id(self, request_id: str, model_key: str | None = None) -> None:
        # Release transient workspace and commit any pending native delta that survived
        # to worker execution completion (pre-dispatch errors roll back before done_hook).
        self._commit_native_reservation(request_id)
        self._release_workspace(request_id)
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
            preprocess_ms=raw_timing.preprocess_ms,
            postprocess_ms=raw_timing.postprocess_ms,
            input_bytes=raw_timing.input_bytes,
            output_bytes=raw_timing.output_bytes,
            native_mode=raw_timing.native_mode,
            workspace_reused=raw_timing.workspace_reused,
        )
        compact_meta = body.get("compact_topk")
        classification_out: CompactTopKOutput | None = None
        if isinstance(compact_meta, dict):
            prob_len = int(compact_meta["probabilities_bytes"])
            idx_len = int(compact_meta["indices_bytes"])
            prob_bytes = msg.binary[:prob_len]
            idx_bytes = msg.binary[prob_len : prob_len + idx_len]
            classification_out = CompactTopKOutput(
                batch_size=int(compact_meta["batch_size"]),
                k=int(compact_meta["k"]),
                full_classes=int(compact_meta["full_classes"]),
                probabilities_data=prob_bytes,
                indices_data=idx_bytes,
                normalization_mode=str(
                    compact_meta.get("normalization_mode", "full_distribution_online_softmax")
                ),
                tie_breaking=str(compact_meta.get("tie_breaking", "lower_index_wins")),
            )
            out_payload = tensor_payload_from_parts(body["tensor"], prob_bytes)
        else:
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
            classification_output=classification_out,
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
            self._rollback_native_reservation(request.request_id)
            done_hook()
            if exc.code in {EngineErrorCode.QUEUE_FULL, EngineErrorCode.WORKER_UNAVAILABLE}:
                self._counters.rollback_accepted_to_rejected()
            else:
                self._counters.mark_failed()
            raise

        try:
            msg = _unwrap_response(fut.result(timeout=effective_timeout))
            self._commit_native_reservation(request.request_id)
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
            if exc.code is EngineErrorCode.OUT_OF_MEMORY:
                with self._lock:
                    self._oom_events += 1
                    self._oom_unrecovered += 1
                self._counters.mark_failed()
                with contextlib.suppress(EngineError):
                    self.get_gpu_memory_snapshot(refresh=True, timeout_s=3.0)
            elif exc.code is EngineErrorCode.REQUEST_TIMEOUT:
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
            self._rollback_native_reservation(request.request_id)
            done_hook()
            if exc.code in {EngineErrorCode.QUEUE_FULL, EngineErrorCode.WORKER_UNAVAILABLE}:
                self._counters.rollback_accepted_to_rejected()
            else:
                self._counters.mark_failed()
            raise

        aio_fut = asyncio.wrap_future(cf_fut)
        try:
            msg = _unwrap_response(await asyncio.wait_for(aio_fut, timeout=effective_timeout))
            self._commit_native_reservation(request.request_id)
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
            if exc.code is EngineErrorCode.OUT_OF_MEMORY:
                with self._lock:
                    self._oom_events += 1
                    self._oom_unrecovered += 1
                self._counters.mark_failed()
                with contextlib.suppress(EngineError):
                    self.get_gpu_memory_snapshot(refresh=True, timeout_s=3.0)
            elif exc.code is EngineErrorCode.REQUEST_TIMEOUT:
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
