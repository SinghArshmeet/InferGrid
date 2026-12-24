"""Phase 8.1 deterministic OOM fault-injection, stale-snapshot, and accounting tests."""

from __future__ import annotations

import asyncio
import struct
import threading
import time
from typing import Any
from unittest.mock import MagicMock

import pytest
from backend.deployments.admission import (
    ResourceAdmissionController,
    estimate_required_memory_mib,
)
from engine.backends.pytorch import PyTorchBackend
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
)
from engine.runtime.exceptions import EngineError, EngineErrorCode
from engine.runtime.manager import RuntimeManager
from engine.workers.protocol import IPCMessage, gpu_memory_snapshot_to_dict

torch = pytest.importorskip("torch")


def _cpu_spec(model_id: str = "tiny-oom", max_batch: int = 8) -> ModelSpec:
    return ModelSpec(
        identity=ModelIdentity(model_id=model_id, version="1.0.0"),
        architecture="tiny_conv",
        input_spec=TensorSpec(name="input", shape=(-1, 3, 4, 4), dtype=TensorDType.FLOAT32),
        output_spec=TensorSpec(name="logits", shape=(-1, 10), dtype=TensorDType.FLOAT32),
        backend_config=BackendConfig(
            backend=BackendType.PYTORCH,
            device=DeviceKind.CPU,
            precision=PrecisionPolicy(requested=PrecisionKind.FP32),
            warmup_iterations=1,
            use_pretrained=False,
        ),
        min_batch_size=1,
        max_batch_size=max_batch,
    )


def _req(req_id: str, spec: ModelSpec) -> InferenceRequest:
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


def test_fault_injected_oom_in_load_warmup_and_infer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inject torch.OutOfMemoryError into load(), warmup(), and infer() without GPU exhaustion."""
    # 1. Load OOM -> partial cleanup + OUT_OF_MEMORY + _oom_count incremented.
    backend = PyTorchBackend()
    spec = _cpu_spec()

    def _boom_load(*_args: Any, **_kwargs: Any) -> Any:
        raise torch.OutOfMemoryError("injected load OOM")

    monkeypatch.setattr("engine.backends.pytorch._instantiate_architecture", _boom_load)
    with pytest.raises(EngineError) as exc_load:
        backend.load(spec)
    assert exc_load.value.code is EngineErrorCode.OUT_OF_MEMORY
    assert exc_load.value.retryable is True
    assert backend.is_loaded is False
    assert backend._oom_count == 1
    monkeypatch.undo()

    # 2. Warmup OOM -> structured OUT_OF_MEMORY + cleanup, model remains usable afterward.
    backend.load(spec)
    assert backend.is_loaded is True
    orig_model = backend._model

    class _FailOnceWarmup(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fail = True

        def forward(self, x: Any) -> Any:
            if self.fail:
                self.fail = False
                raise torch.OutOfMemoryError("injected warmup OOM")
            return orig_model(x)

    backend._model = _FailOnceWarmup()
    with pytest.raises(EngineError) as exc_warm:
        backend.warmup(1)
    assert exc_warm.value.code is EngineErrorCode.OUT_OF_MEMORY
    assert backend._oom_count == 2
    assert backend.is_loaded is True

    # 3. Infer OOM -> structured OUT_OF_MEMORY, NO CPU/precision switch, subsequent infer OK!
    backend._model.fail = True
    payload = _req("oom-1", spec).tensor
    with pytest.raises(EngineError) as exc_inf:
        backend.infer(payload, admission_timestamp_ns=0)
    assert exc_inf.value.code is EngineErrorCode.OUT_OF_MEMORY
    assert backend._oom_count == 3
    assert backend._spec is not None
    assert backend._spec.backend_config.precision.requested is PrecisionKind.FP32

    # Subsequent healthy inference succeeds on the very same loaded instance.
    out, _timing = backend.infer(payload, admission_timestamp_ns=0)
    assert out.shape == (1, 10)
    backend.unload()


async def test_aggregate_batch_oom_preserves_callbacks_and_sibling_model() -> None:
    """Aggregate batch OUT_OF_MEMORY fires every callback once with zero unresolved futures."""
    spec_bad = _cpu_spec("bad-oom", max_batch=4)
    spec_good = _cpu_spec("good-sib", max_batch=4)
    cbs: dict[str, int] = {"b0": 0, "b1": 0, "g0": 0}

    async def _exec(
        batch_req: InferenceRequest,
        _spec: ModelSpec,
        _to: float | None,
        *,
        on_execution_complete: Any = None,
    ) -> InferenceResponse:
        try:
            if batch_req.model.model_id == "bad-oom":
                raise EngineError(
                    EngineErrorCode.OUT_OF_MEMORY,
                    "injected aggregate batch OOM",
                    retryable=True,
                )
            bs = int(batch_req.tensor.shape[0])
            return InferenceResponse(
                request_id=batch_req.request_id,
                model=batch_req.model,
                backend="pytorch",
                device="cpu",
                precision=PrecisionKind.FP32,
                output=TensorPayload(
                    name="logits",
                    shape=(bs, 10),
                    dtype=TensorDType.FLOAT32,
                    data=struct.pack(f"<{bs * 10}f", *([0.2] * (bs * 10))),
                ),
                timing=InferenceTiming(admission_timestamp_ns=0, model_exec_ms=0.1),
            )
        finally:
            if on_execution_complete is not None:
                on_execution_complete()

    sched = DynamicBatchScheduler(
        BatchingConfig(
            enabled=True, max_batch_size=4, preferred_batch_sizes=(2,), max_queue_delay_ms=30.0
        ),
        _exec,
        has_execution_hook=True,
    )
    sched.start()
    try:
        t_b0 = asyncio.create_task(
            sched.submit(
                _req("b0", spec_bad),
                spec_bad,
                timeout_s=2.0,
                on_execution_complete=lambda: cbs.__setitem__("b0", cbs["b0"] + 1),
            )
        )
        t_b1 = asyncio.create_task(
            sched.submit(
                _req("b1", spec_bad),
                spec_bad,
                timeout_s=2.0,
                on_execution_complete=lambda: cbs.__setitem__("b1", cbs["b1"] + 1),
            )
        )
        t_g0 = asyncio.create_task(
            sched.submit(
                _req("g0", spec_good),
                spec_good,
                timeout_s=2.0,
                on_execution_complete=lambda: cbs.__setitem__("g0", cbs["g0"] + 1),
            )
        )
        res = await asyncio.gather(t_b0, t_b1, t_g0, return_exceptions=True)
        assert isinstance(res[0], EngineError) and res[0].code is EngineErrorCode.OUT_OF_MEMORY
        assert isinstance(res[1], EngineError) and res[1].code is EngineErrorCode.OUT_OF_MEMORY
        assert isinstance(res[2], InferenceResponse) and res[2].output.shape == (1, 10)
        assert cbs == {"b0": 1, "b1": 1, "g0": 1}
        assert sched.metrics().outstanding_requests == 0
        assert sched.metrics().in_flight_batches == 0
    finally:
        await sched.shutdown()


def test_stale_snapshot_fake_clock_coalescing_and_generation_guard() -> None:
    """Stale snapshot triggers coalesced async refresh, caps batch=1, rejects old generation."""
    clock = [1_000_000_000]  # 1s
    rt = RuntimeManager(
        memory_config=MemoryManagementConfig(enabled=True, snapshot_max_age_ms=5000.0),
        clock_ns=lambda: clock[0],
        refresh_min_interval_ms=250.0,
    )
    # Simulate live supervisor at generation 2 with a fake IPC client.
    started_ipc = threading.Event()
    release_ipc = threading.Event()
    calls = [0]

    def _fake_call_sync(_cmd: Any, _payload: dict[str, Any], timeout_s: float = 5.0) -> IPCMessage:
        calls[0] += 1
        started_ipc.set()
        release_ipc.wait(timeout=3.0)
        snap = GpuMemorySnapshot(
            device_index=0,
            device_name="Fake CUDA",
            device_total_bytes=8192 * BYTES_PER_MIB,
            device_free_bytes=4096 * BYTES_PER_MIB,
            device_used_bytes=4096 * BYTES_PER_MIB,
            monotonic_ns=clock[0],
            pressure_level=MemoryPressureLevel.NORMAL,
            source="torch_cuda",
        )
        return IPCMessage(
            header={"ok": True, "payload": {"snapshot": gpu_memory_snapshot_to_dict(snap)}}
        )

    fake_client = MagicMock()
    fake_client.call_sync.side_effect = _fake_call_sync
    rt._supervisor._generation = 2
    rt._supervisor._client = fake_client
    rt._supervisor.is_alive = lambda: True  # type: ignore[method-assign]

    # Seed a snapshot that is fresh at t=1s, then advance clock past 5000ms limit.
    rt._cached_gpu_snapshot = GpuMemorySnapshot(
        device_total_bytes=8192 * BYTES_PER_MIB,
        device_free_bytes=4096 * BYTES_PER_MIB,
        device_used_bytes=4096 * BYTES_PER_MIB,
        worker_generation=2,
        monotonic_ns=clock[0],
        pressure_level=MemoryPressureLevel.NORMAL,
        source="torch_cuda",
    )
    clock[0] += 6_000_000_000  # +6000ms -> stale!

    spec = _cpu_spec(max_batch=8)
    req = _req("stale-1", spec)
    ck = BatchCompatibilityKey.from_spec_and_request(spec, req)
    ck_cuda = ck.__class__(**{**ck.__dict__, "device": "cuda"})

    # Batch size > 1 capped safely while snapshot is stale (no unlimited admission!).
    ok_big, reason = rt._check_batch_memory_budget(ck_cuda, spec, 4, 4096)
    assert ok_big is False and "stale" in reason.lower()
    # Batch size == 1 still allowed (no starvation or permanent rejection!).
    ok_one, _ = rt._check_batch_memory_budget(ck_cuda, spec, 1, 1024)
    assert ok_one is True

    # Concurrent refresh coalesces to a single IPC call.
    assert started_ipc.wait(timeout=2.0)
    assert rt.schedule_async_snapshot_refresh() is False
    release_ipc.set()
    # Wait briefly for bg thread cleanup.
    deadline = time.monotonic() + 2.0
    while rt._refresh_in_flight and time.monotonic() < deadline:
        time.sleep(0.01)
    assert calls[0] == 1

    # Rate limit prevents immediate repeat refresh within 250ms.
    assert rt.schedule_async_snapshot_refresh() is False

    # Snapshot from an older worker generation (1 < 2) must NOT overwrite current cache.
    old_gen_before = rt._cached_gpu_snapshot
    rt.get_gpu_memory_snapshot(refresh=True, expected_generation=1)
    assert rt._cached_gpu_snapshot is not None
    assert rt._cached_gpu_snapshot.worker_generation == 2
    assert rt._cached_gpu_snapshot.device_free_bytes == old_gen_before.device_free_bytes


def test_workspace_reservation_accounting_and_strict_override_floor() -> None:
    """Workspace reservations are tracked, released exact-once, and overrides cannot undercut."""
    rt = RuntimeManager(memory_config=MemoryManagementConfig(enabled=True))
    rt._reserve_workspace("w1", 10 * BYTES_PER_MIB)
    rt._reserve_workspace("w1", 10 * BYTES_PER_MIB)  # idempotent duplicate guard
    assert rt.active_workspace_bytes == 10 * BYTES_PER_MIB
    rt._reserve_workspace("w2", 5 * BYTES_PER_MIB)
    assert rt.active_workspace_bytes == 15 * BYTES_PER_MIB
    rt._release_workspace("w1")
    rt._release_workspace("w1")  # exact-once
    assert rt.active_workspace_bytes == 5 * BYTES_PER_MIB
    rt._release_workspace("w2")
    assert rt.active_workspace_bytes == 0

    # Caller override cannot drop below 100% of conservative fallback when unprofiled.
    unprof_mib = estimate_required_memory_mib(
        architecture="resnet50",
        device_type="cuda",
        precision="fp32",
        artifact_size_bytes=98 * BYTES_PER_MIB,
        max_batch_size=1,
        override_mib=1.0,
    )
    assert unprof_mib == 1024.0

    # Exact provenance profile IS consumed by estimate_required_memory_mib().
    store = ModelMemoryProfileStore()
    pk = ModelMemoryProfileKey(
        architecture="resnet50",
        artifact_sha256="b" * 64,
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
    store.put(
        ModelMemoryProfile(
            key=pk,
            baseline_allocated_bytes=0,
            model_load_allocated_bytes=98 * BYTES_PER_MIB,
            model_load_reserved_bytes=120 * BYTES_PER_MIB,
            warmup_peak_allocated_bytes=120 * BYTES_PER_MIB,
            peak_inference_allocated_bytes=126 * BYTES_PER_MIB,
            peak_inference_reserved_bytes=168 * BYTES_PER_MIB,
            incremental_batch_workspace_bytes=28 * BYTES_PER_MIB,
            post_inference_allocated_bytes=98 * BYTES_PER_MIB,
            post_unload_allocated_bytes=0,
            post_unload_reserved_bytes=0,
            measured_at_ns=time.monotonic_ns(),
        )
    )
    prof_mib = estimate_required_memory_mib(
        architecture="resnet50",
        device_type="cuda",
        precision="fp32",
        artifact_size_bytes=98 * BYTES_PER_MIB,
        max_batch_size=1,
        profile_store=store,
        profile_key=pk,
        safety_multiplier=1.25,
    )
    assert prof_mib == 157.5  # 126 * 1.25 MiB (strictly below 1024 MiB static fallback!)


async def test_eviction_stale_candidate_revalidation_and_no_eligible_candidate() -> None:
    """Revalidating candidate right before eviction prevents racing activation/in-flight work."""
    now = time.monotonic_ns()
    snap = GpuMemorySnapshot(
        device_total_bytes=2048 * BYTES_PER_MIB,
        device_free_bytes=600 * BYTES_PER_MIB,
        monotonic_ns=now,
    )
    ctrl = ResourceAdmissionController(
        memory_config=MemoryManagementConfig(
            gpu_headroom_bytes=512 * BYTES_PER_MIB,
            eviction_enabled=True,
        )
    )
    cand = EvictionCandidate(
        runtime_key="idle:1.0.0",
        deployment_id="dep-1",
        model_id="idle",
        version="1.0.0",
        estimated_reclaim_bytes=500 * BYTES_PER_MIB,
        last_used_ns=10,
        explicitly_evictable=True,
    )
    # Simulate activation racing eviction: re-check inside callback refuses eviction!
    live_active = {"dep-1": True}

    async def _revalidating_evict(c: EvictionCandidate) -> bool:
        return not (c.deployment_id is not None and live_active.get(c.deployment_id, False))

    dec, res = await ctrl.admit_with_snapshot(
        owner_id="new",
        snapshot=snap,
        required_bytes=400 * BYTES_PER_MIB,
        worker_generation=1,
        eviction_candidates=[cand],
        evict_fn=_revalidating_evict,
    )
    assert dec.admitted is False and res is None
    assert dec.evicted_keys == ()


def test_batch_budget_does_not_double_count_snapshot_workspace() -> None:
    """Live in-flight workspace must not be double-subtracted with snapshot workspace."""
    now = 1_000_000_000_000
    mgr = RuntimeManager(
        memory_config=MemoryManagementConfig(
            enabled=True,
            gpu_headroom_bytes=0,
            snapshot_max_age_ms=5000.0,
        ),
        clock_ns=lambda: now,
    )
    gen = mgr._supervisor.generation
    # 100 MiB device free, 50 MiB already reserved in-flight AND baked into cached snapshot.
    ws_50 = 50 * BYTES_PER_MIB
    mgr._reserve_workspace("req-inflight", ws_50)
    mgr._cached_gpu_snapshot = GpuMemorySnapshot(
        device_index=0,
        device_name="Mock GPU",
        device_total_bytes=8192 * BYTES_PER_MIB,
        device_free_bytes=100 * BYTES_PER_MIB,
        pending_load_reserved_bytes=0,
        pending_workspace_reserved_bytes=ws_50,
        worker_generation=gen,
        monotonic_ns=now,
        source="mock",
    )
    from dataclasses import replace

    base_spec = _cpu_spec()
    spec = replace(
        base_spec,
        backend_config=replace(base_spec.backend_config, device=DeviceKind.CUDA),
    )
    req = _req("req-dc", spec)
    key = BatchCompatibilityKey.from_spec_and_request(spec, req)
    # Remaining usable should be 100 - 50 = 50 MiB (NOT 0 MiB from double subtraction).
    ok, reason = mgr._check_batch_memory_budget(key, spec, 1, 3 * 4 * 4 * 4)
    assert ok is True, reason
    mgr._release_workspace("req-inflight")
