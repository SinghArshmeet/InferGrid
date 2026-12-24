"""Phase 8.2 deterministic tests: atomic reservation, missing telemetry, cross-accounting."""

from __future__ import annotations

import asyncio
import struct
import time
from dataclasses import replace
from typing import Any
from unittest.mock import MagicMock

import pytest
from backend.deployments.admission import ResourceAdmissionController
from engine.batching.contracts import BatchCompatibilityKey, BatchingConfig
from engine.batching.scheduler import DynamicBatchScheduler
from engine.contracts.configuration import (
    BackendConfig,
    BackendType,
    DeviceKind,
    ModelIdentity,
    ModelSpec,
    PrecisionKind,
    PrecisionPolicy,
    TensorDType,
    TensorSpec,
)
from engine.contracts.metadata import HardwareCapabilities
from engine.contracts.requests import InferenceRequest, TensorPayload
from engine.contracts.responses import InferenceResponse, InferenceTiming
from engine.memory import (
    BYTES_PER_MIB,
    GpuMemorySnapshot,
    MemoryManagementConfig,
    ModelMemoryProfile,
    ModelMemoryProfileKey,
    ModelMemoryProfileStore,
)
from engine.runtime.exceptions import EngineError, EngineErrorCode
from engine.runtime.manager import RuntimeManager
from engine.workers.protocol import IPCMessage, gpu_memory_snapshot_to_dict

torch = pytest.importorskip("torch")


def _cuda_spec(model_id: str = "tiny-p82", max_batch: int = 8) -> ModelSpec:
    return ModelSpec(
        identity=ModelIdentity(model_id=model_id, version="1.0.0"),
        architecture="tiny_conv",
        input_spec=TensorSpec(name="input", shape=(-1, 3, 4, 4), dtype=TensorDType.FLOAT32),
        output_spec=TensorSpec(name="logits", shape=(-1, 10), dtype=TensorDType.FLOAT32),
        backend_config=BackendConfig(
            backend=BackendType.PYTORCH,
            device=DeviceKind.CUDA,
            precision=PrecisionPolicy(requested=PrecisionKind.FP32),
            warmup_iterations=1,
            use_pretrained=False,
        ),
        min_batch_size=1,
        max_batch_size=max_batch,
    )


def _req(req_id: str, spec: ModelSpec, bs: int = 1) -> InferenceRequest:
    floats = 3 * 4 * 4 * bs
    return InferenceRequest(
        request_id=req_id,
        model=spec.identity,
        tensor=TensorPayload(
            name="input",
            shape=(bs, 3, 4, 4),
            dtype=TensorDType.FLOAT32,
            data=struct.pack(f"<{floats}f", *([0.1] * floats)),
        ),
    )


def _fake_resp(req: InferenceRequest) -> InferenceResponse:
    bs = req.tensor.shape[0]
    return InferenceResponse(
        request_id=req.request_id,
        model=req.model,
        backend="pytorch",
        device="cuda",
        precision=PrecisionKind.FP32,
        output=TensorPayload(
            name="logits",
            shape=(bs, 10),
            dtype=TensorDType.FLOAT32,
            data=struct.pack(f"<{bs * 10}f", *([0.2] * (bs * 10))),
        ),
        timing=InferenceTiming(
            admission_timestamp_ns=1,
            queue_wait_ms=0.1,
            input_prep_ms=0.1,
            h2d_transfer_ms=0.1,
            model_exec_ms=0.5,
            d2h_transfer_ms=0.1,
            output_prep_ms=0.1,
            worker_total_ms=1.0,
            ipc_overhead_ms=0.1,
            total_ms=1.2,
        ),
        worker_pid=999,
    )


def _seed_fresh_cuda_snapshot(mgr: RuntimeManager, free_bytes: int, now_ns: int) -> None:
    mgr._cached_gpu_snapshot = GpuMemorySnapshot(
        device_index=0,
        device_name="Mock RTX 4060",
        device_total_bytes=8192 * BYTES_PER_MIB,
        device_free_bytes=free_bytes,
        pending_load_reserved_bytes=0,
        pending_workspace_reserved_bytes=0,
        worker_generation=mgr._supervisor.generation,
        monotonic_ns=now_ns,
        source="mock",
    )


async def test_two_simultaneous_batches_atomic_reservation_and_multi_inflight() -> None:
    """Two batches that individually fit but collectively exceed budget serialize atomically."""
    now = 1_000_000_000_000
    spec_a = _cuda_spec("mod-a", max_batch=2)
    spec_b = _cuda_spec("mod-b", max_batch=2)
    # Force exact profile: 60 MiB incremental workspace for bs=1 (1.25x = 75 MiB each).
    # Budget = 100 MiB -> ONE batch fits (75 <= 100), TWO do NOT (150 > 100)!
    store = ModelMemoryProfileStore()
    for _sp in (spec_a, spec_b):
        pk = ModelMemoryProfileKey(
            architecture="tiny_conv",
            artifact_sha256=None,
            backend="pytorch",
            backend_version="unknown",
            device_type="cuda",
            device_hardware_identity="Mock RTX 4060",
            gpu_architecture="Mock RTX 4060",
            precision="fp32",
            input_shape=(1, 3, 4, 4),
            input_dtype="float32",
            batch_size=1,
            allow_tf32=False,
        )
        store.put(
            ModelMemoryProfile(
                key=pk,
                baseline_allocated_bytes=0,
                model_load_allocated_bytes=1 * BYTES_PER_MIB,
                model_load_reserved_bytes=2 * BYTES_PER_MIB,
                warmup_peak_allocated_bytes=61 * BYTES_PER_MIB,
                peak_inference_allocated_bytes=61 * BYTES_PER_MIB,
                peak_inference_reserved_bytes=64 * BYTES_PER_MIB,
                incremental_batch_workspace_bytes=60 * BYTES_PER_MIB,
                post_inference_allocated_bytes=1 * BYTES_PER_MIB,
                post_unload_allocated_bytes=0,
                post_unload_reserved_bytes=0,
                measured_at_ns=now,
            )
        )

    mgr = RuntimeManager(
        memory_config=MemoryManagementConfig(
            enabled=True,
            gpu_headroom_bytes=0,
            workspace_safety_multiplier=1.25,
            snapshot_max_age_ms=5000.0,
        ),
        memory_profile_store=store,
        clock_ns=lambda: now,
    )
    _seed_fresh_cuda_snapshot(mgr, free_bytes=100 * BYTES_PER_MIB, now_ns=now)

    gate = asyncio.Event()
    entered = asyncio.Event()
    inflight_peak = 0
    inflight_now = 0
    hooks: list[Any] = []

    async def _exec(
        batch_req: InferenceRequest,
        _spec: ModelSpec,
        _timeout_s: float | None,
        *,
        on_execution_complete: Any = None,
    ) -> InferenceResponse:
        nonlocal inflight_now, inflight_peak
        inflight_now += 1
        inflight_peak = max(inflight_peak, inflight_now)
        entered.set()
        hooks.append(on_execution_complete)
        await gate.wait()
        inflight_now -= 1
        return _fake_resp(batch_req)

    sched = DynamicBatchScheduler(
        BatchingConfig(
            enabled=True,
            max_batch_size=1,
            preferred_batch_sizes=(),
            max_queue_delay_ms=0.0,
            max_in_flight_batches=4,
        ),
        _exec,
        memory_budget_check=mgr._check_batch_memory_budget,
        memory_reserve_fn=mgr._reserve_batch_memory,
        memory_release_fn=mgr._release_workspace,
        has_execution_hook=True,
        clock_ns=lambda: now,
    )
    sched.start()
    try:
        t1 = asyncio.create_task(sched.submit(_req("r-a", spec_a), spec_a))
        t2 = asyncio.create_task(sched.submit(_req("r-b", spec_b), spec_b))
        await asyncio.wait_for(entered.wait(), timeout=2.0)
        await asyncio.sleep(0.05)

        # Only ONE batch may be dispatched and reserved (75 MiB <= 100 MiB; second waits).
        assert inflight_peak == 1
        assert mgr.active_workspace_bytes == 75 * BYTES_PER_MIB
        assert sched.metrics().in_flight_batches == 1
        assert sched.metrics().queued_requests == 1

        # Release gate -> first finishes -> second reserves and executes cleanly!
        gate.set()
        res = await asyncio.wait_for(asyncio.gather(t1, t2), timeout=2.0)
        assert len(res) == 2
        assert mgr.active_workspace_bytes == 0
    finally:
        await sched.shutdown(timeout_s=2.0)

    # Verify duplicate callback release is strictly exact-once.
    for h in hooks:
        h()
    assert mgr.active_workspace_bytes == 0

    # Verify atomic reserve contention directly inside _select_next_batch (no pre-check).
    k_a = BatchCompatibilityKey.from_spec_and_request(spec_a, _req("pa", spec_a))
    k_b = BatchCompatibilityKey.from_spec_and_request(spec_b, _req("pb", spec_b))
    _seed_fresh_cuda_snapshot(mgr, free_bytes=100 * BYTES_PER_MIB, now_ns=now)
    ok_r1, _ = mgr._reserve_batch_memory(k_a, spec_a, 1, 192, "race-1")
    ok_r2, _ = mgr._reserve_batch_memory(k_b, spec_b, 1, 192, "race-2")
    assert ok_r1 is True and ok_r2 is False
    assert mgr.active_workspace_bytes == 75 * BYTES_PER_MIB
    mgr._release_workspace("batch-race-1")
    assert mgr.active_workspace_bytes == 0

    # Verify multiple in-flight batches when budget fits (200 MiB >= 2 * 75 MiB).
    _seed_fresh_cuda_snapshot(mgr, free_bytes=200 * BYTES_PER_MIB, now_ns=now)
    ok1, _ = mgr._reserve_batch_memory(k_a, spec_a, 1, 192, "multi-1")
    ok2, _ = mgr._reserve_batch_memory(k_b, spec_b, 1, 192, "multi-2")
    assert ok1 and ok2
    assert mgr.active_workspace_bytes == 150 * BYTES_PER_MIB
    mgr._release_workspace("batch-multi-1")
    mgr._release_workspace("batch-multi-1")  # idempotent
    assert mgr.active_workspace_bytes == 75 * BYTES_PER_MIB
    mgr._release_workspace("batch-multi-2")
    assert mgr.active_workspace_bytes == 0


async def test_concurrent_deployment_load_and_batch_dispatch_mutual_accounting() -> None:
    """ResourceAdmissionController and RuntimeManager account for each other's reservations."""
    now = 1_000_000_000_000
    mgr = RuntimeManager(
        memory_config=MemoryManagementConfig(
            enabled=True,
            gpu_headroom_bytes=512 * BYTES_PER_MIB,
            snapshot_max_age_ms=5000.0,
        ),
        clock_ns=lambda: now,
    )
    adm = ResourceAdmissionController(
        gpu_headroom_mib=512.0,
        workspace_bytes_provider=lambda: mgr.active_workspace_bytes,
    )
    mgr.set_load_reserved_bytes_provider(lambda: adm.reserved_gpu_bytes)

    # 1000 MiB free - 512 MiB headroom = 488 MiB usable.
    # Reserve 300 MiB active workspace -> load requesting 250 MiB MUST fail (300 + 250 > 488).
    mgr._reserve_workspace("batch-ws1", 300 * BYTES_PER_MIB)
    caps = HardwareCapabilities(
        cuda_available=True,
        device_hardware_identity="Mock RTX 4060",
        backend_version="2.15.0+cu132",
        gpu_total_mib=8192.0,
        gpu_free_mib=1000.0,
        cpu_total_mib=16384.0,
        cpu_available_mib=8192.0,
    )
    with pytest.raises(Exception) as exc_info:
        await adm.admit_and_reserve(
            device_type="cuda",
            capabilities=caps,
            estimated_required_mib=250.0,
            worker_generation=1,
            owner_id="dep-1",
        )
    assert "Insufficient GPU memory" in str(exc_info.value)

    # Release workspace -> load succeeds and reserves 250 MiB!
    mgr._release_workspace("batch-ws1")
    res = await adm.admit_and_reserve(
        device_type="cuda",
        capabilities=caps,
        estimated_required_mib=250.0,
        worker_generation=1,
        owner_id="dep-1",
    )
    assert res.reservation_id is not None

    # Now runtime sees live 250 MiB load reservation even though snapshot says pending_load=0!
    _seed_fresh_cuda_snapshot(mgr, free_bytes=764 * BYTES_PER_MIB, now_ns=now)
    spec = _cuda_spec("tiny-mutual")
    req = _req("r-mut", spec)
    key = BatchCompatibilityKey.from_spec_and_request(spec, req)
    # 764 - 250 (load) - 512 (headroom) = 2 MiB usable -> tiny_conv fallback (2.5 MiB) rejected!
    ok, reason = mgr._reserve_batch_memory(key, spec, 1, 192, "blocked-by-load")
    assert ok is False
    assert "exceeds usable GPU budget" in reason
    assert mgr.active_workspace_bytes == 0

    # Release load -> batch reservation succeeds!
    await adm.release(res.reservation_id)
    ok2, _ = mgr._reserve_batch_memory(key, spec, 1, 192, "after-load-release")
    assert ok2 is True
    mgr._release_workspace("batch-after-load-release")
    assert mgr.active_workspace_bytes == 0


async def test_pre_dispatch_cancel_timeout_late_reply_and_worker_restart_release() -> None:
    """Reservations release exact-once on pre-dispatch cancel, late reply, and restart."""
    now = 1_000_000_000_000
    spec = _cuda_spec("tiny-life")
    mgr = RuntimeManager(
        memory_config=MemoryManagementConfig(
            enabled=True,
            gpu_headroom_bytes=0,
            snapshot_max_age_ms=5000.0,
        ),
        clock_ns=lambda: now,
    )
    _seed_fresh_cuda_snapshot(mgr, free_bytes=500 * BYTES_PER_MIB, now_ns=now)

    # 1. Pre-dispatch cancellation releases reservation immediately.
    late_hooks: list[Any] = []

    async def _timeout_then_late(
        _batch_req: InferenceRequest,
        _spec: ModelSpec,
        _timeout_s: float | None,
        *,
        on_execution_complete: Any = None,
    ) -> InferenceResponse:
        late_hooks.append(on_execution_complete)
        raise EngineError(EngineErrorCode.REQUEST_TIMEOUT, "timed out waiting for worker")

    sched = DynamicBatchScheduler(
        BatchingConfig(
            enabled=True, max_batch_size=1, preferred_batch_sizes=(), max_queue_delay_ms=0.0
        ),
        _timeout_then_late,
        memory_budget_check=mgr._check_batch_memory_budget,
        memory_reserve_fn=mgr._reserve_batch_memory,
        memory_release_fn=mgr._release_workspace,
        has_execution_hook=True,
        clock_ns=lambda: now,
    )
    sched.start()
    try:
        with pytest.raises(EngineError) as exc_t:
            await sched.submit(_req("r-to", spec), spec)
        assert exc_t.value.code is EngineErrorCode.REQUEST_TIMEOUT
        # Reservation MUST still be held until actual worker reply!
        assert mgr.active_workspace_bytes > 0
        # Simulate late worker completion -> exact-once release!
        late_hooks[0]()
        assert mgr.active_workspace_bytes == 0
        late_hooks[0]()  # duplicate safe
        assert mgr.active_workspace_bytes == 0
    finally:
        await sched.shutdown(timeout_s=2.0)

    # 2. Pre-dispatch cancelled caller releases reservation inside _execute_batch().
    sched2 = DynamicBatchScheduler(
        BatchingConfig(
            enabled=True, max_batch_size=2, preferred_batch_sizes=(), max_queue_delay_ms=200.0
        ),
        _timeout_then_late,
        memory_budget_check=mgr._check_batch_memory_budget,
        memory_reserve_fn=mgr._reserve_batch_memory,
        memory_release_fn=mgr._release_workspace,
        has_execution_hook=True,
        clock_ns=lambda: now,
    )
    sched2.start()
    task = asyncio.create_task(sched2.submit(_req("r-pre", spec), spec))
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    before_calls = len(late_hooks)
    await asyncio.sleep(0.02)
    assert len(late_hooks) == before_calls
    assert mgr.active_workspace_bytes == 0
    await sched2.shutdown(timeout_s=1.0)

    # 3. Worker restart clears stale workspace reservations & bumps generation.
    mgr._reserve_workspace("orphan-batch", 12 * BYTES_PER_MIB)
    assert mgr.active_workspace_bytes == 12 * BYTES_PER_MIB
    mgr._supervisor.restart = MagicMock()
    mgr.restart_worker()
    assert mgr.active_workspace_bytes == 0
    assert mgr._cached_gpu_snapshot is None


def test_missing_telemetry_degrades_conservatively_and_recovers() -> None:
    """Fresh snapshot with device_free_bytes=None must cap bs>1 to 1 and refresh async."""
    now = 1_000_000_000_000
    mgr = RuntimeManager(
        memory_config=MemoryManagementConfig(
            enabled=True,
            gpu_headroom_bytes=0,
            snapshot_max_age_ms=5000.0,
        ),
        clock_ns=lambda: now,
        refresh_min_interval_ms=100.0,
    )
    gen = mgr._supervisor.generation
    # Fresh snapshot, SAME generation, but device_free_bytes is MISSING (None)!
    mgr._cached_gpu_snapshot = GpuMemorySnapshot(
        device_index=0,
        device_name="Mock RTX 4060",
        device_total_bytes=8192 * BYTES_PER_MIB,
        device_free_bytes=None,
        worker_generation=gen,
        monotonic_ns=now,
        source="nvml_unavailable",
    )
    refresh_calls = 0
    fail_refresh = True

    def _fake_call_sync(cmd: Any, payload: Any, timeout_s: float = 5.0) -> IPCMessage:
        nonlocal refresh_calls
        _ = (cmd, payload, timeout_s)
        refresh_calls += 1
        if fail_refresh:
            raise EngineError(EngineErrorCode.WORKER_UNAVAILABLE, "telemetry failed")
        snap = GpuMemorySnapshot(
            device_index=0,
            device_name="Mock RTX 4060",
            device_total_bytes=8192 * BYTES_PER_MIB,
            device_free_bytes=4096 * BYTES_PER_MIB,
            worker_generation=gen,
            monotonic_ns=now,
            source="recovered",
        )
        return IPCMessage(
            header={"ok": True, "payload": {"snapshot": gpu_memory_snapshot_to_dict(snap)}}
        )

    fake_client = MagicMock()
    fake_client.call_sync.side_effect = _fake_call_sync
    mgr._supervisor.is_alive = MagicMock(return_value=True)
    mgr._supervisor._client = fake_client

    spec = _cuda_spec("tiny-miss")
    key = BatchCompatibilityKey.from_spec_and_request(spec, _req("rm", spec))

    # 1. Fresh-but-missing telemetry: bs=4 MUST be capped; bs=1 allowed (no starvation!).
    ok4, reason4 = mgr._check_batch_memory_budget(key, spec, 4, 192 * 4)
    assert ok4 is False
    assert "unavailable" in reason4.lower()
    ok1, _ = mgr._check_batch_memory_budget(key, spec, 1, 192)
    assert ok1 is True
    time.sleep(0.05)
    # Refresh failed -> STILL capped at bs=1 (never reverts to unrestricted!).
    assert refresh_calls == 1
    ok4_after_fail, _ = mgr._check_batch_memory_budget(key, spec, 4, 192 * 4)
    assert ok4_after_fail is False

    # 2. Advance clock past min interval & allow refresh to recover!
    now += 200_000_000
    fail_refresh = False
    ok4_trig, _ = mgr._check_batch_memory_budget(key, spec, 4, 192 * 4)
    assert ok4_trig is False
    time.sleep(0.05)
    assert refresh_calls == 2
    ok4_rec, _ = mgr._check_batch_memory_budget(key, spec, 4, 192 * 4)
    assert ok4_rec is True

    # 3. Stale snapshot re-triggers degraded bs=1 cap cleanly.
    now += 10_000_000_000
    ok4_stale, _ = mgr._check_batch_memory_budget(key, spec, 4, 192 * 4)
    assert ok4_stale is False
    ok1_stale, _ = mgr._check_batch_memory_budget(key, spec, 1, 192)
    assert ok1_stale is True


def test_profile_store_invalidation_and_exact_key_matching() -> None:
    """Profiles invalidate cleanly per artifact digest and never match wrong provenance."""
    store = ModelMemoryProfileStore(max_entries=2)
    base = ModelMemoryProfileKey(
        architecture="resnet18",
        artifact_sha256="a" * 64,
        backend="pytorch",
        backend_version="2.15.0+cu132",
        device_type="cuda",
        device_hardware_identity="RTX 4060",
        gpu_architecture="RTX 4060",
        precision="fp32",
        input_shape=(1, 3, 224, 224),
        input_dtype="float32",
        batch_size=1,
        allow_tf32=False,
    )
    prof = ModelMemoryProfile(
        key=base,
        baseline_allocated_bytes=0,
        model_load_allocated_bytes=45 * BYTES_PER_MIB,
        model_load_reserved_bytes=96 * BYTES_PER_MIB,
        warmup_peak_allocated_bytes=72 * BYTES_PER_MIB,
        peak_inference_allocated_bytes=72 * BYTES_PER_MIB,
        peak_inference_reserved_bytes=96 * BYTES_PER_MIB,
        incremental_batch_workspace_bytes=27 * BYTES_PER_MIB,
        post_inference_allocated_bytes=45 * BYTES_PER_MIB,
        post_unload_allocated_bytes=0,
        post_unload_reserved_bytes=0,
        measured_at_ns=1,
    )
    store.put(prof)
    assert store.get(base) is not None
    # Every provenance dimension must match exactly; any mismatch returns None.
    assert store.get(replace(base, architecture="resnet50")) is None
    assert store.get(replace(base, artifact_sha256="b" * 64)) is None
    assert store.get(replace(base, backend="onnxruntime")) is None
    assert store.get(replace(base, backend_version="2.14.0")) is None
    assert store.get(replace(base, device_type="cpu")) is None
    assert store.get(replace(base, device_hardware_identity="RTX 4090")) is None
    assert store.get(replace(base, gpu_architecture="Ampere")) is None
    assert store.get(replace(base, precision="fp16")) is None
    assert store.get(replace(base, input_shape=(4, 3, 224, 224))) is None
    assert store.get(replace(base, input_dtype="float16")) is None
    assert store.get(replace(base, batch_size=4)) is None
    assert store.get(replace(base, allow_tf32=True)) is None

    # Measured zero stays 0 (0.0 MiB), distinct from unmeasured None.
    pub_zero = prof.to_public_dict()
    assert pub_zero["post_unload_allocated_mib"] == 0.0
    assert pub_zero["post_unload_reserved_mib"] == 0.0
    prof_unmeasured = replace(
        prof,
        post_unload_allocated_bytes=None,
        post_unload_reserved_bytes=None,
        source="worker_load_warmup",
    )
    pub_none = prof_unmeasured.to_public_dict()
    assert pub_none["post_unload_allocated_mib"] is None
    assert pub_none["post_unload_reserved_mib"] is None

    # Larger unprofiled batch MUST miss the bs=1 profile and use conservative fallback.
    from engine.memory.telemetry import estimate_incremental_workspace_bytes

    bs4_key = replace(base, input_shape=(4, 3, 224, 224), batch_size=4)
    assert store.get(bs4_key) is None
    fallback_bs4 = estimate_incremental_workspace_bytes(
        architecture="resnet18",
        precision="fp32",
        batch_size=4,
        input_tensor_bytes=4 * 3 * 224 * 224 * 4,
        profile=store.get(bs4_key),
        safety_multiplier=1.25,
    )
    assert fallback_bs4 == 120 * BYTES_PER_MIB

    # Artifact invalidation removes bound profiles only.
    assert store.invalidate_artifact("a" * 64) == 1
    assert store.get(base) is None
