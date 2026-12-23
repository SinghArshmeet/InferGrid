"""Unit and deterministic concurrency tests for Phase 8 GPU memory management."""

from __future__ import annotations

import asyncio
import math
import struct
import time

import pytest
from backend.api.app import create_app
from backend.auth.permissions import AuthenticatedPrincipal, Role
from backend.core.config import AppEnvironment, Settings
from backend.deployments.admission import (
    ResourceAdmissionController,
    estimate_required_memory_mib,
)
from backend.deployments.exceptions import DeploymentError, DeploymentErrorCode
from engine.batching.contracts import BatchingConfig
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
    EvictionCandidate,
    GpuMemorySnapshot,
    MemoryManagementConfig,
    MemoryPressureLevel,
    ModelMemoryProfile,
    ModelMemoryProfileKey,
    ModelMemoryProfileStore,
    bytes_to_mib,
    classify_memory_pressure,
    compute_conservative_fallback_bytes,
    estimate_incremental_workspace_bytes,
    mib_to_bytes,
    select_eviction_candidates,
)
from engine.runtime.exceptions import EngineError, EngineErrorCode
from fastapi.testclient import TestClient


def _sample_profile(
    *,
    arch: str = "resnet18",
    sha: str = "a" * 64,
    prec: str = "fp32",
    bs: int = 1,
    device: str = "cuda",
    hw: str = "RTX 4060",
    allow_tf32: bool = False,
) -> ModelMemoryProfile:
    key = ModelMemoryProfileKey(
        architecture=arch,
        artifact_sha256=sha,
        backend="pytorch",
        backend_version="2.15.0+cu132",
        device_type=device,
        device_hardware_identity=hw,
        gpu_architecture="sm_89",
        precision=prec,
        input_shape=(bs, 3, 224, 224),
        input_dtype="float32",
        batch_size=bs,
        allow_tf32=allow_tf32,
    )
    return ModelMemoryProfile(
        key=key,
        baseline_allocated_bytes=0,
        model_load_allocated_bytes=45 * BYTES_PER_MIB,
        model_load_reserved_bytes=64 * BYTES_PER_MIB,
        warmup_peak_allocated_bytes=80 * BYTES_PER_MIB,
        peak_inference_allocated_bytes=96 * BYTES_PER_MIB,
        peak_inference_reserved_bytes=128 * BYTES_PER_MIB,
        incremental_batch_workspace_bytes=32 * BYTES_PER_MIB,
        post_inference_allocated_bytes=45 * BYTES_PER_MIB,
        post_unload_allocated_bytes=0,
        post_unload_reserved_bytes=0,
        measured_at_ns=time.monotonic_ns(),
    )


def _cpu_spec(max_batch: int = 8) -> ModelSpec:
    return ModelSpec(
        identity=ModelIdentity(model_id="tiny", version="1.0.0"),
        architecture="tiny_conv",
        input_spec=TensorSpec(name="input", shape=(-1, 3, 4, 4), dtype=TensorDType.FLOAT32),
        output_spec=TensorSpec(name="logits", shape=(-1, 10), dtype=TensorDType.FLOAT32),
        backend_config=BackendConfig(
            backend=BackendType.PYTORCH,
            device=DeviceKind.CPU,
            precision=PrecisionPolicy(requested=PrecisionKind.FP32),
        ),
        min_batch_size=1,
        max_batch_size=max_batch,
    )


def _make_req(req_id: str, spec: ModelSpec) -> InferenceRequest:
    return InferenceRequest(
        request_id=req_id,
        model=spec.identity,
        tensor=TensorPayload(
            name="input",
            shape=(1, 3, 4, 4),
            dtype=TensorDType.FLOAT32,
            data=struct.pack("<48f", *([0.1] * 48)),
        ),
    )


def test_memory_unit_conversions_and_config_validation() -> None:
    assert bytes_to_mib(None) is None
    assert bytes_to_mib(1024 * 1024) == 1.0
    assert mib_to_bytes(2.5) == int(2.5 * BYTES_PER_MIB)
    with pytest.raises(ValueError):
        mib_to_bytes(-1.0)
    with pytest.raises(ValueError):
        mib_to_bytes(math.nan)
    with pytest.raises(ValueError):
        MemoryManagementConfig(elevated_threshold=0.9, high_threshold=0.8)
    with pytest.raises(ValueError):
        MemoryManagementConfig(max_oom_retries=2)


def test_snapshot_freshness_unavailable_telemetry_and_pressure() -> None:
    now = time.monotonic_ns()
    unavail = GpuMemorySnapshot()
    assert unavail.effective_free_bytes is None
    assert unavail.pressure_level is MemoryPressureLevel.UNKNOWN
    assert not unavail.is_fresh(5000.0, now_ns=now)
    disp = unavail.to_display_dict(now_ns=now)
    assert disp["device_total_mib"] is None
    assert disp["device_free_mib"] is None

    fresh = GpuMemorySnapshot(
        device_total_bytes=8192 * BYTES_PER_MIB,
        device_free_bytes=2000 * BYTES_PER_MIB,
        device_used_bytes=6192 * BYTES_PER_MIB,
        allocator_allocated_bytes=1024 * BYTES_PER_MIB,
        allocator_reserved_bytes=1536 * BYTES_PER_MIB,
        external_used_bytes=4656 * BYTES_PER_MIB,
        pending_load_reserved_bytes=500 * BYTES_PER_MIB,
        monotonic_ns=now,
        pressure_level=MemoryPressureLevel.HIGH,
        source="torch_cuda+nvml",
    )
    assert fresh.is_fresh(5000.0, now_ns=now + 100_000_000)
    assert not fresh.is_fresh(50.0, now_ns=now + 100_000_000)
    assert fresh.effective_free_bytes == 1500 * BYTES_PER_MIB

    assert (
        classify_memory_pressure(
            device_total_bytes=1000, device_free_bytes=500, pending_reserved_bytes=0
        )
        is MemoryPressureLevel.NORMAL
    )
    assert (
        classify_memory_pressure(
            device_total_bytes=1000, device_free_bytes=250, pending_reserved_bytes=0
        )
        is MemoryPressureLevel.ELEVATED
    )
    assert (
        classify_memory_pressure(
            device_total_bytes=1000, device_free_bytes=100, pending_reserved_bytes=0
        )
        is MemoryPressureLevel.HIGH
    )
    assert (
        classify_memory_pressure(
            device_total_bytes=1000, device_free_bytes=50, pending_reserved_bytes=0
        )
        is MemoryPressureLevel.CRITICAL
    )


def test_profile_store_compatibility_lru_invalidation_and_fallback_floor() -> None:
    store = ModelMemoryProfileStore(max_entries=2)
    p1 = _sample_profile(sha="1" * 64, bs=1)
    p2 = _sample_profile(sha="2" * 64, bs=1)
    p3 = _sample_profile(sha="3" * 64, bs=1)
    store.put(p1)
    store.put(p2)
    assert store.get(p1.key) is not None  # hits p1 -> LRU order becomes [p2, p1]
    store.put(p3)  # evicts p2
    assert store.get(p2.key) is None
    assert store.get(p1.key) is not None

    # Exact provenance mismatch must miss (never silent cross-precision/batch reuse).
    wrong_prec = _sample_profile(sha="1" * 64, prec="fp16", bs=1).key
    wrong_bs = _sample_profile(sha="1" * 64, prec="fp32", bs=2).key
    wrong_tf32 = _sample_profile(sha="1" * 64, prec="fp32", bs=1, allow_tf32=True).key
    assert store.get(wrong_prec) is None
    assert store.get(wrong_bs) is None
    assert store.get(wrong_tf32) is None

    removed = store.invalidate_artifact("1" * 64)
    assert removed == 1
    assert store.get(p1.key) is None

    # Caller override cannot bypass conservative admission floor.
    floor_mib = estimate_required_memory_mib(
        architecture="resnet50",
        device_type="cuda",
        precision="fp32",
        artifact_size_bytes=100 * BYTES_PER_MIB,
        max_batch_size=1,
        override_mib=1.0,
    )
    assert floor_mib >= 512.0  # 50% of 1024 MiB fallback floor

    fallback_b = compute_conservative_fallback_bytes(
        architecture="unknown_net",
        device_type="cuda",
        precision="fp32",
        artifact_size_bytes=50 * BYTES_PER_MIB,
        max_batch_size=4,
    )
    assert fallback_b > 450 * BYTES_PER_MIB
    ws = estimate_incremental_workspace_bytes(
        architecture="resnet18",
        precision="fp32",
        batch_size=2,
        input_tensor_bytes=1024,
        profile=p1,
    )
    assert ws == math.ceil(p1.incremental_batch_workspace_bytes * 1.25)


async def test_concurrent_reservations_no_double_counting_cancellation_and_restart() -> None:
    ctrl = ResourceAdmissionController(
        gpu_headroom_mib=512.0,
        memory_config=MemoryManagementConfig(
            gpu_headroom_bytes=512 * BYTES_PER_MIB,
            max_pending_reservations=2,
        ),
    )
    caps = HardwareCapabilities(
        backend_version="2.15.0+cu132",
        cuda_available=True,
        device_hardware_identity="RTX 4060",
        gpu_total_mib=8192.0,
        gpu_free_mib=1500.0,
    )
    barrier = asyncio.Barrier(2)

    async def _attempt() -> str:
        await barrier.wait()
        try:
            res = await ctrl.admit_and_reserve(
                device_type="cuda",
                capabilities=caps,
                estimated_required_mib=700.0,
                worker_generation=1,
            )
            return res.reservation_id or "ok"
        except DeploymentError as exc:
            assert exc.code is DeploymentErrorCode.INSUFFICIENT_RESOURCES
            return "rejected"

    outcomes = await asyncio.gather(_attempt(), _attempt())
    admitted = [o for o in outcomes if o != "rejected"]
    rejected = [o for o in outcomes if o == "rejected"]
    assert len(admitted) == 1
    assert len(rejected) == 1

    # Marking reflected in device_free prevents double-counting.
    assert ctrl.reserved_gpu_bytes == 700 * BYTES_PER_MIB
    await ctrl.mark_reflected_in_device_free(admitted[0])
    assert ctrl.reserved_gpu_bytes == 0

    # Exact-once release.
    assert await ctrl.release(admitted[0]) is True
    assert await ctrl.release(admitted[0]) is False

    # Worker restart reconciles stale reservations from previous generation.
    r_old = await ctrl.admit_and_reserve(
        device_type="cuda",
        capabilities=caps,
        estimated_required_mib=100.0,
        worker_generation=1,
    )
    assert r_old.reservation_id is not None
    cleared = await ctrl.reconcile_worker_generation(2)
    assert cleared == 1
    assert ctrl.active_reservation_count == 0

    # Stale snapshot and pending reservation limits enforced.
    stale = GpuMemorySnapshot(
        device_total_bytes=8192 * BYTES_PER_MIB,
        device_free_bytes=4096 * BYTES_PER_MIB,
        monotonic_ns=1,
    )
    dec, res_none = await ctrl.admit_with_snapshot(
        owner_id="d1",
        snapshot=stale,
        required_bytes=100 * BYTES_PER_MIB,
        worker_generation=2,
        require_telemetry=True,
    )
    assert dec.admitted is False and res_none is None
    assert ctrl.metrics().stale_snapshot_rejections == 1


def test_eviction_eligibility_rules_and_lru_order() -> None:
    def _cand(key: str, last_used: int, **overrides: object) -> EvictionCandidate:
        base: dict[str, object] = {
            "runtime_key": key,
            "deployment_id": None,
            "model_id": key,
            "version": "1.0.0",
            "estimated_reclaim_bytes": 100 * BYTES_PER_MIB,
            "last_used_ns": last_used,
            "explicitly_evictable": True,
            "ownership_certain": True,
            "is_active": False,
            "is_required_ready": False,
            "is_pinned": False,
            "is_reserved_for_transition": False,
            "queued_requests": 0,
            "active_leases": 0,
            "physical_in_flight": 0,
            "lifecycle_state": "ready",
        }
        base.update(overrides)
        return EvictionCandidate(**base)  # type: ignore[arg-type]

    candidates = [
        _cand("active", 1, is_active=True),
        _cand("req_ready", 2, is_required_ready=True),
        _cand("pinned", 3, is_pinned=True),
        _cand("reserved", 4, is_reserved_for_transition=True),
        _cand("queued", 5, queued_requests=1),
        _cand("leased", 6, active_leases=1),
        _cand("in_flight", 7, physical_in_flight=1),
        _cand("draining", 8, lifecycle_state="draining"),
        _cand("uncertain", 9, ownership_certain=False),
        _cand("not_flagged", 10, explicitly_evictable=False),
        _cand("idle_new", 200),
        _cand("idle_old", 100),
    ]
    selected, skipped = select_eviction_candidates(
        candidates, required_bytes=150 * BYTES_PER_MIB, max_attempts=2
    )
    assert skipped == 10
    assert [c.runtime_key for c in selected] == ["idle_old", "idle_new"]


async def test_admit_with_optional_eviction_disabled_vs_enabled() -> None:
    now = time.monotonic_ns()
    snap = GpuMemorySnapshot(
        device_total_bytes=2048 * BYTES_PER_MIB,
        device_free_bytes=600 * BYTES_PER_MIB,
        monotonic_ns=now,
    )
    idle = EvictionCandidate(
        runtime_key="idle:1.0.0",
        deployment_id=None,
        model_id="idle",
        version="1.0.0",
        estimated_reclaim_bytes=500 * BYTES_PER_MIB,
        last_used_ns=10,
        explicitly_evictable=True,
    )
    evicted: list[str] = []

    async def _evict(cand: EvictionCandidate) -> bool:
        evicted.append(cand.runtime_key)
        return True

    # Disabled by default -> rejects without touching idle model.
    ctrl_off = ResourceAdmissionController(
        memory_config=MemoryManagementConfig(
            gpu_headroom_bytes=512 * BYTES_PER_MIB, eviction_enabled=False
        )
    )
    dec_off, _ = await ctrl_off.admit_with_snapshot(
        owner_id="new",
        snapshot=snap,
        required_bytes=400 * BYTES_PER_MIB,
        worker_generation=1,
        eviction_candidates=[idle],
        evict_fn=_evict,
    )
    assert dec_off.admitted is False
    assert evicted == []

    # Enabled -> evicts eligible idle LRU model and admits.
    ctrl_on = ResourceAdmissionController(
        memory_config=MemoryManagementConfig(
            gpu_headroom_bytes=512 * BYTES_PER_MIB, eviction_enabled=True
        )
    )
    dec_on, res_on = await ctrl_on.admit_with_snapshot(
        owner_id="new",
        snapshot=snap,
        required_bytes=400 * BYTES_PER_MIB,
        worker_generation=1,
        eviction_candidates=[idle],
        evict_fn=_evict,
    )
    assert dec_on.admitted is True and res_on is not None
    assert dec_on.evicted_keys == ("idle:1.0.0",)
    assert evicted == ["idle:1.0.0"]


async def test_memory_aware_dynamic_batch_reduction_and_single_oom_rejection() -> None:
    spec = _cpu_spec(max_batch=8)
    executed_batches: list[int] = []

    async def _fake_exec(
        batch_req: InferenceRequest,
        _spec: ModelSpec,
        _timeout_s: float | None,
        *,
        on_execution_complete: object = None,
    ) -> InferenceResponse:
        bs = int(batch_req.tensor.shape[0])
        executed_batches.append(bs)
        out = TensorPayload(
            name="logits",
            shape=(bs, 10),
            dtype=TensorDType.FLOAT32,
            data=struct.pack(f"<{bs * 10}f", *([0.5] * (bs * 10))),
        )
        return InferenceResponse(
            request_id=batch_req.request_id,
            model=batch_req.model,
            backend="pytorch",
            device="cpu",
            precision=PrecisionKind.FP32,
            output=out,
            timing=InferenceTiming(admission_timestamp_ns=0, model_exec_ms=0.1, total_ms=0.2),
        )

    # Allow only batch sizes <= 2 via memory budget callback.
    def _budget(_key: object, _spec: ModelSpec, bs: int, _bytes: int) -> tuple[bool, str]:
        if bs > 2:
            return False, f"budget allows <=2, got {bs}"
        return True, ""

    sched = DynamicBatchScheduler(
        BatchingConfig(
            enabled=True, max_batch_size=8, preferred_batch_sizes=(4,), max_queue_delay_ms=50.0
        ),
        _fake_exec,
        memory_budget_check=_budget,
    )
    sched.start()
    try:
        tasks = [
            asyncio.create_task(sched.submit(_make_req(f"r{i}", spec), spec, timeout_s=2.0))
            for i in range(4)
        ]
        resps = await asyncio.gather(*tasks)
        assert len(resps) == 4
        assert max(executed_batches) == 2
        m = sched.metrics()
        assert m.memory_batch_reductions >= 1
    finally:
        await sched.shutdown()

    # Head request exceeding budget with zero in-flight work fails cleanly with OUT_OF_MEMORY.
    sched_oom = DynamicBatchScheduler(
        BatchingConfig(
            enabled=True, max_batch_size=4, preferred_batch_sizes=(2,), max_queue_delay_ms=0.0
        ),
        _fake_exec,
        memory_budget_check=lambda _k, _s, _b, _nb: (False, "simulated budget exhausted"),
    )
    sched_oom.start()
    try:
        with pytest.raises(EngineError) as exc_info:
            await sched_oom.submit(_make_req("oom-1", spec), spec, timeout_s=1.0)
        assert exc_info.value.code is EngineErrorCode.OUT_OF_MEMORY
        assert sched_oom.metrics().memory_batch_rejections == 1
    finally:
        await sched_oom.shutdown()


def test_runtime_memory_endpoint_authorization_and_shape() -> None:
    from uuid import uuid4

    from backend.api.dependencies import get_current_principal

    app = create_app(
        settings=Settings(
            environment=AppEnvironment.TESTING,
            jwt_secret="phase8-test-secret-key-min-32-chars!!",
            inference_enabled=False,
        )
    )
    with TestClient(app) as client:
        # Unauthenticated rejected.
        assert client.get("/api/v1/runtime/memory").status_code == 401

        # Viewer lacks RUNTIME_READ -> 403.
        app.dependency_overrides[get_current_principal] = lambda: AuthenticatedPrincipal(
            user_id=uuid4(),
            email="viewer@infergrid.local",
            display_name="Viewer",
            role=Role.VIEWER,
            auth_method="jwt",
        )
        assert client.get("/api/v1/runtime/memory").status_code == 403

        # Admin has RUNTIME_READ -> 200 structured response without secrets.
        app.dependency_overrides[get_current_principal] = lambda: AuthenticatedPrincipal(
            user_id=uuid4(),
            email="admin@infergrid.local",
            display_name="Admin",
            role=Role.ADMIN,
            auth_method="jwt",
        )
        r = client.get("/api/v1/runtime/memory")
        assert r.status_code == 200
        body = r.json()
        assert body["worker_alive"] is False
        assert body["eviction_enabled"] is False
        assert "profiles" in body
        app.dependency_overrides.clear()


def test_collect_cuda_memory_snapshot_mocked_torch_and_nvml(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    from engine.memory.telemetry import collect_cuda_memory_snapshot

    fake_cuda = types.SimpleNamespace(
        is_initialized=lambda: True,
        is_available=lambda: True,
        get_device_name=lambda _idx: "Mock RTX 4060",
        mem_get_info=lambda _idx: (5000 * BYTES_PER_MIB, 8192 * BYTES_PER_MIB),
        memory_allocated=lambda _idx: 512 * BYTES_PER_MIB,
        memory_reserved=lambda _idx: 1024 * BYTES_PER_MIB,
        max_memory_allocated=lambda _idx: 768 * BYTES_PER_MIB,
        max_memory_reserved=lambda _idx: 1280 * BYTES_PER_MIB,
        memory_stats=lambda _idx: {
            "inactive_split_bytes.all.current": 64 * BYTES_PER_MIB,
            "num_alloc_retries": 2,
            "num_ooms": 1,
        },
    )
    fake_torch = types.SimpleNamespace(cuda=fake_cuda)
    fake_mem_info = types.SimpleNamespace(
        total=8192 * BYTES_PER_MIB,
        free=5000 * BYTES_PER_MIB,
    )
    fake_nvml = types.SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlDeviceGetHandleByIndex=lambda _idx: object(),
        nvmlDeviceGetMemoryInfo=lambda _h: fake_mem_info,
        nvmlDeviceGetName=lambda _h: b"Mock RTX 4060",
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "pynvml", fake_nvml)

    snap = collect_cuda_memory_snapshot(
        device_index=0,
        worker_generation=3,
        pending_load_reserved_bytes=256 * BYTES_PER_MIB,
        extra_oom_count=2,
    )
    assert snap.source == "torch_cuda+nvml"
    assert snap.nvml_available is True
    assert snap.cuda_initialized is True
    assert snap.device_name == "Mock RTX 4060"
    assert snap.device_used_bytes == 3192 * BYTES_PER_MIB
    assert snap.external_used_bytes == (3192 - 1024) * BYTES_PER_MIB
    assert snap.inactive_split_bytes == 64 * BYTES_PER_MIB
    assert snap.allocation_retries == 2
    assert snap.allocator_oom_count == 3
    assert snap.effective_free_bytes == (5000 - 256) * BYTES_PER_MIB

    # Fallback when neither CUDA nor NVML is available returns explicit None/unavailable.
    monkeypatch.setitem(sys.modules, "pynvml", types.SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "torch",
        types.SimpleNamespace(
            cuda=types.SimpleNamespace(is_initialized=lambda: False, is_available=lambda: False)
        ),
    )
    unavail = collect_cuda_memory_snapshot(probe_cuda=False)
    assert unavail.source == "unavailable"
    assert unavail.device_total_bytes is None
    assert unavail.allocator_allocated_bytes is None
    assert unavail.pressure_level is MemoryPressureLevel.UNKNOWN

    # Fallback workspace estimator when no profile is present.
    ws_fb = estimate_incremental_workspace_bytes(
        architecture="unknown",
        precision="fp32",
        batch_size=2,
        input_tensor_bytes=1024,
        profile=None,
    )
    assert ws_fb >= 64 * BYTES_PER_MIB


def test_runtime_manager_memory_budget_checks_and_metrics() -> None:
    from engine.batching.contracts import BatchCompatibilityKey
    from engine.runtime.manager import RuntimeManager

    spec = _cpu_spec(max_batch=8)
    req = _make_req("mb-1", spec)
    ck = BatchCompatibilityKey.from_spec_and_request(spec, req)

    rt = RuntimeManager(
        memory_config=MemoryManagementConfig(
            enabled=True,
            synthetic_budget_bytes=8 * BYTES_PER_MIB,
            gpu_headroom_bytes=512 * BYTES_PER_MIB,
        )
    )
    ok, _ = rt._check_batch_memory_budget(ck, spec, 1, 1024)
    assert ok is True
    # Conservative tiny_conv fallback for bs=4 is 10 MiB > 8 MiB synthetic budget -> rejected.
    ok2, reason = rt._check_batch_memory_budget(ck, spec, 4, 4096)
    assert ok2 is False and "synthetic memory budget" in reason

    # Fresh cached GPU snapshot path.
    rt_gpu = RuntimeManager(
        memory_config=MemoryManagementConfig(
            enabled=True,
            gpu_headroom_bytes=512 * BYTES_PER_MIB,
        )
    )
    rt_gpu._cached_gpu_snapshot = GpuMemorySnapshot(
        device_total_bytes=8192 * BYTES_PER_MIB,
        device_free_bytes=520 * BYTES_PER_MIB,
        device_used_bytes=7672 * BYTES_PER_MIB,
        monotonic_ns=time.monotonic_ns(),
        pressure_level=MemoryPressureLevel.CRITICAL,
        source="torch_cuda",
    )
    ok3, reason3 = rt_gpu._check_batch_memory_budget(
        ck.__class__(**{**ck.__dict__, "device": "cuda"}), spec, 4, 4096
    )
    assert ok3 is False and "usable GPU budget" in reason3
    mm = rt_gpu.get_memory_management_metrics()
    assert mm.enabled is True
    assert mm.pressure_level is MemoryPressureLevel.CRITICAL
