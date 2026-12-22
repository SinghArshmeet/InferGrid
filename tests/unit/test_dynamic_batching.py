"""Deterministic unit tests for Phase 7 dynamic batching scheduler (zero flaky sleeps)."""

from __future__ import annotations

import asyncio
import struct
from typing import Any

import pytest
from engine.batching.contracts import BatchCompatibilityKey, BatchingConfig
from engine.batching.scheduler import DynamicBatchScheduler
from engine.contracts.configuration import (
    BackendConfig,
    BackendType,
    DeviceKind,
    ExecutionMode,
    ModelIdentity,
    ModelSpec,
    PrecisionKind,
    PrecisionPolicy,
    TensorDType,
    TensorSpec,
)
from engine.contracts.requests import InferenceRequest, TensorPayload
from engine.contracts.responses import InferenceResponse, InferenceTiming
from engine.runtime.exceptions import EngineError, EngineErrorCode
from engine.runtime.precision import ArtifactBatchValidationSnapshot


class _FakeClock:
    def __init__(self, start_ns: int = 1_000_000_000) -> None:
        self.now_ns = start_ns

    def __call__(self) -> int:
        return self.now_ns

    def advance_ms(self, ms: float) -> None:
        self.now_ns += int(ms * 1_000_000)


def _make_spec(
    *,
    model_id: str = "tiny_conv",
    version: str = "1.0.0",
    instance_id: str | None = None,
    architecture: str = "tiny_conv",
    device: DeviceKind = DeviceKind.CPU,
    precision: PrecisionKind = PrecisionKind.FP32,
    input_shape: tuple[int, ...] = (-1, 3, 2, 2),
    output_shape: tuple[int, ...] = (-1, 4),
    dtype: TensorDType = TensorDType.FLOAT32,
    max_batch_size: int = 32,
    max_input_bytes: int = 64 * 1024 * 1024,
    normalize_input: bool = False,
    input_mean: tuple[float, ...] = (),
    input_std: tuple[float, ...] = (),
    artifact_sha256: str | None = None,
    validation_snapshot: ArtifactBatchValidationSnapshot | None = None,
    execution_mode: ExecutionMode = ExecutionMode.STANDARD,
) -> ModelSpec:
    return ModelSpec(
        identity=ModelIdentity(model_id=model_id, version=version, instance_id=instance_id),
        architecture=architecture,
        input_spec=TensorSpec(name="input", shape=input_shape, dtype=dtype),
        output_spec=TensorSpec(name="output", shape=output_shape, dtype=dtype),
        min_batch_size=1,
        max_batch_size=max_batch_size,
        max_input_bytes=max_input_bytes,
        normalize_input=normalize_input,
        input_mean=input_mean,
        input_std=input_std,
        backend_config=BackendConfig(
            backend=BackendType.PYTORCH,
            device=device,
            precision=PrecisionPolicy(
                requested=precision,
                execution_mode=execution_mode,
            ),
            use_pretrained=False,
            artifact_sha256=artifact_sha256,
        ),
        validation_snapshot=validation_snapshot,
    )


def _make_req(
    req_id: str,
    spec: ModelSpec,
    batch_size: int = 1,
    *,
    fill_base: float = 1.0,
    dtype: TensorDType | None = None,
    non_batch_shape: tuple[int, ...] | None = None,
    precision: PrecisionKind | None = None,
    deadline_ms: float | None = None,
) -> InferenceRequest:
    dt = dtype if dtype is not None else spec.input_spec.dtype
    nb = non_batch_shape if non_batch_shape is not None else spec.input_spec.shape[1:]
    per_sample = 1
    for d in nb:
        per_sample *= d
    vals: list[float] = []
    for b in range(batch_size):
        tag = fill_base + b * 0.01
        vals.extend([tag] * per_sample)
    raw = struct.pack(f"<{len(vals)}{dt.struct_format}", *vals)
    return InferenceRequest(
        request_id=req_id,
        model=spec.identity,
        tensor=TensorPayload(
            name=spec.input_spec.name,
            shape=(batch_size, *nb),
            dtype=dt,
            data=raw,
        ),
        precision=precision,
        deadline_ms=deadline_ms,
    )


def _make_echo_executor(
    clock: _FakeClock,
    observed_batches: list[int],
    *,
    gate: asyncio.Event | None = None,
    started_event: asyncio.Event | None = None,
    fail_with: EngineError | None = None,
) -> Any:
    async def _exec(
        batch_req: InferenceRequest,
        spec: ModelSpec,
        _timeout_s: float | None,
    ) -> InferenceResponse:
        bs = batch_req.tensor.shape[0]
        observed_batches.append(bs)
        if started_event is not None:
            started_event.set()
        if gate is not None:
            await gate.wait()
        if fail_with is not None:
            raise fail_with
        dt = batch_req.tensor.dtype
        in_nb = 1
        for d in batch_req.tensor.shape[1:]:
            in_nb *= d
        in_vals = struct.unpack(
            f"<{batch_req.tensor.element_count}{dt.struct_format}", batch_req.tensor.data
        )
        out_classes = spec.output_spec.shape[1]
        out_vals: list[float] = []
        for b in range(bs):
            sample_first = float(in_vals[b * in_nb])
            out_vals.extend([sample_first * 10.0 + c for c in range(out_classes)])
        out_raw = struct.pack(f"<{len(out_vals)}{spec.output_spec.dtype.struct_format}", *out_vals)
        return InferenceResponse(
            request_id=batch_req.request_id,
            model=batch_req.model,
            backend="pytorch",
            device=spec.backend_config.device.value,
            precision=spec.backend_config.precision.requested,
            output=TensorPayload(
                name=spec.output_spec.name,
                shape=(bs, out_classes),
                dtype=spec.output_spec.dtype,
                data=out_raw,
            ),
            timing=InferenceTiming(
                admission_timestamp_ns=clock(),
                model_exec_ms=1.25,
                worker_total_ms=1.5,
                total_ms=2.0,
            ),
            worker_pid=1234,
        )

    return _exec


def test_batching_config_validation() -> None:
    cfg = BatchingConfig(preferred_batch_sizes=(16, 4, 4, 8))
    assert cfg.enabled is False
    assert cfg.max_batch_size == 32
    assert cfg.preferred_batch_sizes == (4, 8, 16)

    for kwargs in (
        {"max_batch_size": 0},
        {"max_batch_size": 512},
        {"preferred_batch_sizes": (0,)},
        {"preferred_batch_sizes": (64,), "max_batch_size": 32},
        {"preferred_batch_sizes": (True,)},  # type: ignore[dict-item]
        {"max_queue_delay_ms": -1.0},
        {"max_queue_delay_ms": float("nan")},
        {"max_queue_delay_ms": 10_000.0},
        {"max_queue_requests": 0},
        {"max_queue_tensor_bytes": 0},
        {"max_in_flight_batches": 0},
        {"max_queue_requests": 4, "max_queue_requests_per_key": 5},
    ):
        with pytest.raises(EngineError) as exc_info:
            BatchingConfig(**kwargs)  # type: ignore[arg-type]
        assert exc_info.value.code is EngineErrorCode.INVALID_BATCHING_CONFIG


def test_compatibility_key_isolates_all_dimensions() -> None:
    base_spec = _make_spec(version="1.0.0", instance_id="dep-a")
    base_key = BatchCompatibilityKey.from_spec_and_request(base_spec, _make_req("r0", base_spec))

    # Distinct version
    v2 = _make_spec(version="2.0.0", instance_id="dep-a")
    assert BatchCompatibilityKey.from_spec_and_request(v2, _make_req("r1", v2)) != base_key
    # Distinct runtime instance / deployment generation
    inst_b = _make_spec(version="1.0.0", instance_id="dep-b")
    assert BatchCompatibilityKey.from_spec_and_request(inst_b, _make_req("r2", inst_b)) != base_key
    # Distinct artifact SHA-256
    art = _make_spec(version="1.0.0", instance_id="dep-a", artifact_sha256="a" * 64)
    assert BatchCompatibilityKey.from_spec_and_request(art, _make_req("r3", art)) != base_key
    # Distinct normalization semantics
    norm = _make_spec(
        version="1.0.0",
        instance_id="dep-a",
        normalize_input=True,
        input_mean=(0.5, 0.5, 0.5),
        input_std=(0.25, 0.25, 0.25),
    )
    assert BatchCompatibilityKey.from_spec_and_request(norm, _make_req("r4", norm)) != base_key
    # Distinct non-batch shape
    shp = _make_spec(version="1.0.0", instance_id="dep-a", input_shape=(-1, 3, 4, 4))
    assert BatchCompatibilityKey.from_spec_and_request(shp, _make_req("r5", shp)) != base_key
    # Distinct precision
    fp16 = _make_spec(
        version="1.0.0",
        instance_id="dep-a",
        device=DeviceKind.CUDA,
        precision=PrecisionKind.FP16,
    )
    assert BatchCompatibilityKey.from_spec_and_request(fp16, _make_req("r6", fp16)) != base_key


async def test_max_preferred_deadline_and_output_splitting() -> None:
    clock = _FakeClock()
    observed: list[int] = []
    spec = _make_spec()
    sched = DynamicBatchScheduler(
        BatchingConfig(
            enabled=True,
            max_batch_size=8,
            preferred_batch_sizes=(4, 8),
            max_queue_delay_ms=10.0,
        ),
        _make_echo_executor(clock, observed),
        clock_ns=clock,
    )
    sched.start()
    try:
        # 1. Preferred batch of 4 dispatches immediately with distinct outputs preserved.
        tasks = [
            asyncio.create_task(sched.submit(_make_req(f"p-{i}", spec, fill_base=i + 1.0), spec))
            for i in range(4)
        ]
        resps = await asyncio.gather(*tasks)
        assert observed == [4]
        for i, r in enumerate(resps):
            assert r.request_id == f"p-{i}"
            assert r.batch_size == 4
            assert r.is_batched is True
            assert r.batch_exec_ms == 1.25
            vals = struct.unpack("<4f", r.output.data)
            assert pytest.approx(vals[0], abs=1e-5) == (i + 1.0) * 10.0

        # 2. Variable multi-sample requests aggregate by sample count (2 + 3 + 3 = 8 = max_batch).
        var_tasks = [
            asyncio.create_task(
                sched.submit(_make_req("v-0", spec, batch_size=2, fill_base=1.0), spec)
            ),
            asyncio.create_task(
                sched.submit(_make_req("v-1", spec, batch_size=3, fill_base=2.0), spec)
            ),
            asyncio.create_task(
                sched.submit(_make_req("v-2", spec, batch_size=3, fill_base=3.0), spec)
            ),
        ]
        vres = await asyncio.gather(*var_tasks)
        assert observed == [4, 8]
        assert [r.output.shape for r in vres] == [(2, 4), (3, 4), (3, 4)]
        assert pytest.approx(struct.unpack("<f", vres[1].output.data[:4])[0], abs=1e-5) == 20.0
        assert pytest.approx(struct.unpack("<f", vres[2].output.data[:4])[0], abs=1e-5) == 30.0

        # 3. Single request waits until deadline, then dispatches via controlled clock.
        single_task = asyncio.create_task(
            sched.submit(_make_req("solo", spec, fill_base=7.0), spec)
        )
        await asyncio.sleep(0)
        assert sched.queued_requests_for_key(spec.identity.key) == 1
        clock.advance_ms(11.0)
        sched.notify()
        solo_resp = await single_task
        assert observed == [4, 8, 1]
        assert solo_resp.request_id == "solo"
        assert solo_resp.is_batched is False
        assert pytest.approx(struct.unpack("<f", solo_resp.output.data[:4])[0], abs=1e-5) == 70.0

        m = sched.metrics()
        assert m.submitted_requests == 8
        assert m.completed_requests == 8
        assert m.outstanding_requests == 0
        assert m.total_batches_executed == 3
        assert m.batch_size_distribution == {1: 1, 4: 1, 8: 1}
        assert m.total_samples_completed == 13
    finally:
        await sched.shutdown()


async def test_resnet50_fp16_two_bs16_never_merged_into_bs32() -> None:
    clock = _FakeClock()
    observed: list[int] = []
    spec = _make_spec(
        model_id="resnet50",
        architecture="resnet50",
        device=DeviceKind.CUDA,
        precision=PrecisionKind.FP16,
        input_shape=(-1, 3, 2, 2),
        output_shape=(-1, 4),
        dtype=TensorDType.FLOAT32,
        max_batch_size=32,
        execution_mode=ExecutionMode.STANDARD,
    )
    sched = DynamicBatchScheduler(
        BatchingConfig(
            enabled=True,
            max_batch_size=32,
            preferred_batch_sizes=(4, 8, 16, 32),
            max_queue_delay_ms=50.0,
        ),
        _make_echo_executor(clock, observed),
        clock_ns=clock,
    )
    sched.start()
    try:
        t1 = asyncio.create_task(
            sched.submit(_make_req("r1", spec, batch_size=16, fill_base=1.0), spec)
        )
        t2 = asyncio.create_task(
            sched.submit(_make_req("r2", spec, batch_size=16, fill_base=2.0), spec)
        )
        r1, r2 = await asyncio.gather(t1, t2)
        assert observed == [16, 16]
        assert 32 not in observed
        assert r1.output.shape == (16, 4)
        assert r2.output.shape == (16, 4)
    finally:
        await sched.shutdown()


async def test_artifact_snapshot_blocks_unvalidated_aggregate_batch() -> None:
    clock = _FakeClock()
    observed: list[int] = []
    snap = ArtifactBatchValidationSnapshot(
        model_id="resnet50",
        model_version="1.0.0",
        artifact_id="art-1",
        artifact_sha256="b" * 64,
        backend="pytorch",
        backend_version="2.15",
        device_type="cuda",
        device_hardware_identity="RTX-4060",
        precision="fp16",
        input_signature="(-1,3,2,2):float32",
        policy_version="combined_v1",
        passed_batch_sizes=frozenset({16}),
        failed_batch_sizes=frozenset({32}),
    )
    spec = _make_spec(
        model_id="resnet50",
        architecture="resnet50",
        device=DeviceKind.CUDA,
        precision=PrecisionKind.FP16,
        artifact_sha256="b" * 64,
        validation_snapshot=snap,
    )
    sched = DynamicBatchScheduler(
        BatchingConfig(
            enabled=True, max_batch_size=32, preferred_batch_sizes=(32,), max_queue_delay_ms=10.0
        ),
        _make_echo_executor(clock, observed),
        clock_ns=clock,
    )
    sched.start()
    try:
        t1 = asyncio.create_task(sched.submit(_make_req("a1", spec, batch_size=16), spec))
        t2 = asyncio.create_task(sched.submit(_make_req("a2", spec, batch_size=16), spec))
        r1 = await t1
        assert r1.output.shape == (16, 4)
        assert observed == [16]
        # Second solo BS=16 waits until batching deadline expires on controlled clock.
        clock.advance_ms(11.0)
        sched.notify()
        r2 = await t2
        assert r2.output.shape == (16, 4)
        assert observed == [16, 16]
    finally:
        await sched.shutdown()


async def test_queue_limits_bytes_and_ipc_frame_boundary() -> None:
    clock = _FakeClock()
    observed: list[int] = []
    spec = _make_spec(input_shape=(-1, 3, 2, 2))  # 48 bytes per sample
    sched = DynamicBatchScheduler(
        BatchingConfig(
            enabled=True,
            max_batch_size=8,
            preferred_batch_sizes=(8,),
            max_queue_delay_ms=100.0,
            max_queue_requests=2,
            max_queue_tensor_bytes=96,  # holds exactly 2 samples (2 * 48 = 96)
        ),
        _make_echo_executor(clock, observed),
        clock_ns=clock,
    )
    sched.start()
    try:
        t1 = asyncio.create_task(sched.submit(_make_req("q1", spec, batch_size=1), spec))
        t2 = asyncio.create_task(sched.submit(_make_req("q2", spec, batch_size=1), spec))
        await asyncio.sleep(0)
        with pytest.raises(EngineError) as exc_full:
            await sched.submit(_make_req("q3", spec, batch_size=1), spec)
        assert exc_full.value.code is EngineErrorCode.QUEUE_FULL
        clock.advance_ms(101.0)
        sched.notify()
        await asyncio.gather(t1, t2)
    finally:
        await sched.shutdown()

    # Byte budget exceeded on second request.
    sched_mem = DynamicBatchScheduler(
        BatchingConfig(
            enabled=True,
            max_batch_size=8,
            preferred_batch_sizes=(8,),
            max_queue_delay_ms=100.0,
            max_queue_requests=10,
            max_queue_tensor_bytes=80,  # fits 1 sample (48B), rejects 2nd (96B)
        ),
        _make_echo_executor(clock, observed),
        clock_ns=clock,
    )
    sched_mem.start()
    try:
        t1 = asyncio.create_task(sched_mem.submit(_make_req("m1", spec, batch_size=1), spec))
        await asyncio.sleep(0)
        with pytest.raises(EngineError) as exc_mem:
            await sched_mem.submit(_make_req("m2", spec, batch_size=1), spec)
        assert exc_mem.value.code is EngineErrorCode.QUEUE_MEMORY_EXCEEDED
        clock.advance_ms(101.0)
        sched_mem.notify()
        await t1
    finally:
        await sched_mem.shutdown()

    # Output IPC frame boundary enforcement: input (48B * 2 = 96B) fits budget (100B),
    # single output (20 floats = 80B) fits budget (100B), aggregate output (160B) splits!
    out_spec = _make_spec(input_shape=(-1, 3, 2, 2), output_shape=(-1, 20))
    sched_ipc = DynamicBatchScheduler(
        BatchingConfig(
            enabled=True, max_batch_size=4, preferred_batch_sizes=(4,), max_queue_delay_ms=10.0
        ),
        _make_echo_executor(clock, observed),
        clock_ns=clock,
        max_frame_bytes=1024 * 1024 + 100,
    )
    sched_ipc.start()
    try:
        t1 = asyncio.create_task(
            sched_ipc.submit(_make_req("i1", out_spec, batch_size=1), out_spec)
        )
        t2 = asyncio.create_task(
            sched_ipc.submit(_make_req("i2", out_spec, batch_size=1), out_spec)
        )
        await t1
        assert observed[-1] == 1
        clock.advance_ms(11.0)
        sched_ipc.notify()
        await t2
        assert observed[-2:] == [1, 1]
    finally:
        await sched_ipc.shutdown()


async def test_cancellation_before_and_after_dispatch_and_lease_conservation() -> None:
    clock = _FakeClock()
    observed: list[int] = []
    gate = asyncio.Event()
    started = asyncio.Event()
    spec = _make_spec()
    hooks: dict[str, int] = {"q_cancel": 0, "d_cancel": 0, "d_ok": 0}

    sched = DynamicBatchScheduler(
        BatchingConfig(
            enabled=True,
            max_batch_size=2,
            preferred_batch_sizes=(2,),
            max_queue_delay_ms=100.0,
        ),
        _make_echo_executor(clock, observed, gate=gate, started_event=started),
        clock_ns=clock,
    )
    sched.start()
    try:
        # 1. Cancel BEFORE batch formation: releases hook immediately, never executes.
        tq = asyncio.create_task(
            sched.submit(
                _make_req("q-cancel", spec),
                spec,
                on_execution_complete=lambda: hooks.__setitem__("q_cancel", hooks["q_cancel"] + 1),
            )
        )
        await asyncio.sleep(0)
        assert sched.queued_requests_for_key(spec.identity.key) == 1
        tq.cancel()
        with pytest.raises(asyncio.CancelledError):
            await tq
        assert hooks["q_cancel"] == 1
        assert sched.queued_requests_for_key(spec.identity.key) == 0

        # 2. Form a batch of 2, cancel caller A AFTER dispatch; caller B still succeeds!
        ta = asyncio.create_task(
            sched.submit(
                _make_req("d-cancel", spec, fill_base=1.0),
                spec,
                on_execution_complete=lambda: hooks.__setitem__("d_cancel", hooks["d_cancel"] + 1),
            )
        )
        tb = asyncio.create_task(
            sched.submit(
                _make_req("d-ok", spec, fill_base=2.0),
                spec,
                on_execution_complete=lambda: hooks.__setitem__("d_ok", hooks["d_ok"] + 1),
            )
        )
        await started.wait()
        ta.cancel()
        with pytest.raises(asyncio.CancelledError):
            await ta
        # Execution lease MUST remain held until batch actually finishes.
        assert hooks["d_cancel"] == 0
        assert hooks["d_ok"] == 0

        gate.set()
        res_b = await tb
        await asyncio.sleep(0)
        assert res_b.request_id == "d-ok"
        assert pytest.approx(struct.unpack("<f", res_b.output.data[:4])[0], abs=1e-5) == 20.0
        # Every hook fired strictly once.
        assert hooks == {"q_cancel": 1, "d_cancel": 1, "d_ok": 1}

        m = sched.metrics()
        assert m.submitted_requests == 3
        assert m.completed_requests == 1
        assert m.cancelled_requests == 2
        assert m.outstanding_requests == 0
        assert observed == [2]
    finally:
        await sched.shutdown()


async def test_starvation_resistant_fair_scheduling_and_shutdown_pending() -> None:
    clock = _FakeClock()
    dispatch_order: list[str] = []
    spec_a = _make_spec(model_id="m_a")
    spec_b = _make_spec(model_id="m_b")

    async def _order_exec(
        batch_req: InferenceRequest,
        spec: ModelSpec,
        _timeout_s: float | None,
    ) -> InferenceResponse:
        dispatch_order.append(batch_req.model.model_id)
        bs = batch_req.tensor.shape[0]
        raw = struct.pack(f"<{bs * 4}f", *([0.0] * (bs * 4)))
        return InferenceResponse(
            request_id=batch_req.request_id,
            model=batch_req.model,
            backend="pytorch",
            device="cpu",
            precision=PrecisionKind.FP32,
            output=TensorPayload(name="output", shape=(bs, 4), dtype=TensorDType.FLOAT32, data=raw),
            timing=InferenceTiming(admission_timestamp_ns=clock(), model_exec_ms=0.5),
        )

    sched = DynamicBatchScheduler(
        BatchingConfig(
            enabled=True,
            max_batch_size=2,
            preferred_batch_sizes=(2,),
            max_queue_delay_ms=100.0,
            max_in_flight_batches=1,
        ),
        _order_exec,
        clock_ns=clock,
    )
    sched.start()
    try:
        tasks = [
            asyncio.create_task(sched.submit(_make_req(f"a-{i}", spec_a), spec_a)) for i in range(4)
        ] + [
            asyncio.create_task(sched.submit(_make_req(f"b-{i}", spec_b), spec_b)) for i in range(4)
        ]
        await asyncio.gather(*tasks)
        # Round-robin alternates queues cleanly: no model starves behind the other.
        assert dispatch_order.count("m_a") == 2
        assert dispatch_order.count("m_b") == 2
        assert dispatch_order[0] != dispatch_order[1]
    finally:
        await sched.shutdown()

    # Shutdown fails queued requests cleanly and fires every execution hook once.
    shut_hooks = [0]
    sched2 = DynamicBatchScheduler(
        BatchingConfig(
            enabled=True, max_batch_size=8, preferred_batch_sizes=(8,), max_queue_delay_ms=500.0
        ),
        _make_echo_executor(clock, []),
        clock_ns=clock,
    )
    sched2.start()
    pending_t = asyncio.create_task(
        sched2.submit(
            _make_req("pend", spec_a),
            spec_a,
            on_execution_complete=lambda: shut_hooks.__setitem__(0, shut_hooks[0] + 1),
        )
    )
    await asyncio.sleep(0)
    await sched2.shutdown()
    with pytest.raises(EngineError) as exc_shut:
        await pending_t
    assert exc_shut.value.code is EngineErrorCode.SCHEDULER_UNAVAILABLE
    assert shut_hooks[0] == 1
    assert sched2.metrics().outstanding_requests == 0


async def test_poison_pill_head_per_key_limit_and_backend_error() -> None:
    clock = _FakeClock()
    observed: list[int] = []
    snap_ok = ArtifactBatchValidationSnapshot(
        model_id="tiny_conv",
        model_version="1.0.0",
        artifact_id="art-p",
        artifact_sha256="c" * 64,
        backend="pytorch",
        backend_version="2.15",
        device_type="cpu",
        device_hardware_identity="cpu",
        precision="fp32",
        input_signature="(-1,3,2,2):float32",
        policy_version="combined_v1",
        passed_batch_sizes=frozenset({1, 2}),
    )
    snap_revoked = ArtifactBatchValidationSnapshot(
        model_id="tiny_conv",
        model_version="1.0.0",
        artifact_id="art-p",
        artifact_sha256="c" * 64,
        backend="pytorch",
        backend_version="2.15",
        device_type="cpu",
        device_hardware_identity="cpu",
        precision="fp32",
        input_signature="(-1,3,2,2):float32",
        policy_version="combined_v1",
        passed_batch_sizes=frozenset(),
        failed_batch_sizes=frozenset({1}),
    )
    live_snap: list[ArtifactBatchValidationSnapshot] = [snap_ok]
    spec = _make_spec(artifact_sha256="c" * 64, validation_snapshot=snap_ok)
    sched = DynamicBatchScheduler(
        BatchingConfig(
            enabled=True,
            max_batch_size=4,
            preferred_batch_sizes=(2,),
            max_queue_delay_ms=10.0,
            max_queue_requests=4,
            max_queue_requests_per_key=1,
        ),
        _make_echo_executor(clock, observed),
        clock_ns=clock,
        snapshot_provider=lambda _k: live_snap[0],
    )
    sched.start()
    try:
        t1 = asyncio.create_task(sched.submit(_make_req("k1", spec), spec))
        await asyncio.sleep(0)
        with pytest.raises(EngineError) as exc_pk:
            await sched.submit(_make_req("k2", spec), spec)
        assert exc_pk.value.code is EngineErrorCode.QUEUE_FULL
        # Revoke snapshot while k1 is queued -> head fails with PRECISION_NOT_VALIDATED cleanly.
        live_snap[0] = snap_revoked
        sched.notify()
        with pytest.raises(EngineError) as exc_rev:
            await t1
        assert exc_rev.value.code is EngineErrorCode.PRECISION_NOT_VALIDATED
        assert sched.metrics().rejected_requests == 2
        assert sched.metrics().outstanding_requests == 0
    finally:
        await sched.shutdown()

    # Worker failure fails all items in batch and releases every lease once.
    fail_hooks = [0, 0]
    sched_fail = DynamicBatchScheduler(
        BatchingConfig(
            enabled=True, max_batch_size=2, preferred_batch_sizes=(2,), max_queue_delay_ms=50.0
        ),
        _make_echo_executor(
            clock,
            observed,
            fail_with=EngineError(EngineErrorCode.WORKER_UNAVAILABLE, "worker crashed"),
        ),
        clock_ns=clock,
    )
    sched_fail.start()
    try:
        f1 = asyncio.create_task(
            sched_fail.submit(
                _make_req("f1", _make_spec()),
                _make_spec(),
                on_execution_complete=lambda: fail_hooks.__setitem__(0, fail_hooks[0] + 1),
            )
        )
        f2 = asyncio.create_task(
            sched_fail.submit(
                _make_req("f2", _make_spec()),
                _make_spec(),
                on_execution_complete=lambda: fail_hooks.__setitem__(1, fail_hooks[1] + 1),
            )
        )
        results = await asyncio.gather(f1, f2, return_exceptions=True)
        assert all(isinstance(r, EngineError) for r in results)
        assert fail_hooks == [1, 1]
        assert sched_fail.metrics().failed_requests == 2
        assert sched_fail.metrics().outstanding_requests == 0
    finally:
        await sched_fail.shutdown()


async def test_phase71_timeout_isolation_deployment_replacement_and_overload() -> None:
    """Covers single-caller timeout isolation, deployment replacement isolation,
    sustained overload memory bounds, and exact single terminal outcome per request.
    """
    clock = _FakeClock()
    observed: list[tuple[str, int]] = []
    gate = asyncio.Event()
    started = asyncio.Event()

    async def _tracked_exec(
        batch_req: InferenceRequest,
        spec: ModelSpec,
        _timeout_s: float | None,
    ) -> InferenceResponse:
        bs = batch_req.tensor.shape[0]
        observed.append((batch_req.model.key, bs))
        if batch_req.model.instance_id == "dep-v1":
            started.set()
            await gate.wait()
        raw = struct.pack(f"<{bs * 4}f", *([float(bs)] * (bs * 4)))
        return InferenceResponse(
            request_id=batch_req.request_id,
            model=batch_req.model,
            backend="pytorch",
            device="cpu",
            precision=PrecisionKind.FP32,
            output=TensorPayload(name="output", shape=(bs, 4), dtype=TensorDType.FLOAT32, data=raw),
            timing=InferenceTiming(admission_timestamp_ns=clock(), model_exec_ms=0.5),
        )

    v1_spec = _make_spec(version="1.0.0", instance_id="dep-v1")
    v2_spec = _make_spec(version="2.0.0", instance_id="dep-v2")
    sched = DynamicBatchScheduler(
        BatchingConfig(
            enabled=True,
            max_batch_size=4,
            preferred_batch_sizes=(2,),
            max_queue_delay_ms=10.0,
            max_queue_requests=4,
            max_queue_tensor_bytes=1024,
        ),
        _tracked_exec,
        clock_ns=clock,
    )
    sched.start()
    leases = {"fast_to": 0, "slow_ok": 0, "v2": 0}
    try:
        # 1. Timeout of ONE caller during shared batch leaves sibling succeeding + lease held.
        t_to = asyncio.create_task(
            sched.submit(
                _make_req("to-1", v1_spec),
                v1_spec,
                timeout_s=0.05,
                on_execution_complete=lambda: leases.__setitem__("fast_to", leases["fast_to"] + 1),
            )
        )
        t_ok = asyncio.create_task(
            sched.submit(
                _make_req("ok-1", v1_spec),
                v1_spec,
                timeout_s=5.0,
                on_execution_complete=lambda: leases.__setitem__("slow_ok", leases["slow_ok"] + 1),
            )
        )
        await started.wait()
        with pytest.raises(EngineError) as exc_to:
            await t_to
        assert exc_to.value.code is EngineErrorCode.REQUEST_TIMEOUT
        assert leases["fast_to"] == 0  # lease retained until shared worker batch completes!

        # 2. Deployment replacement while v1 is executing: v2 runs strictly on v2's slot.
        t_v2 = asyncio.create_task(
            sched.submit(
                _make_req("v2-1", v2_spec),
                v2_spec,
                on_execution_complete=lambda: leases.__setitem__("v2", leases["v2"] + 1),
            )
        )
        await asyncio.sleep(0)
        clock.advance_ms(11.0)
        sched.notify()
        r_v2 = await t_v2
        assert r_v2.model.instance_id == "dep-v2"
        assert leases["v2"] == 1

        gate.set()
        r_ok = await t_ok
        await asyncio.sleep(0)
        assert r_ok.request_id == "ok-1"
        assert r_ok.model.instance_id == "dep-v1"
        assert leases == {"fast_to": 1, "slow_ok": 1, "v2": 1}

        assert ("tiny_conv:1.0.0#dep-v1", 2) in observed
        assert ("tiny_conv:2.0.0#dep-v2", 1) in observed

        m = sched.metrics()
        terminal = (
            m.completed_requests + m.failed_requests + m.cancelled_requests + m.timed_out_requests
        )
        assert m.submitted_requests == terminal == 3
        assert m.outstanding_requests == 0
    finally:
        await sched.shutdown()

    # 3. Sustained overload: bounded queue caps reject excess cleanly & conserve counters.
    overload_gate = asyncio.Event()
    overload_started = asyncio.Event()

    async def _slow_exec(
        batch_req: InferenceRequest,
        _spec: ModelSpec,
        _timeout_s: float | None,
    ) -> InferenceResponse:
        bs = batch_req.tensor.shape[0]
        overload_started.set()
        await overload_gate.wait()
        raw = struct.pack(f"<{bs * 4}f", *([0.0] * (bs * 4)))
        return InferenceResponse(
            request_id=batch_req.request_id,
            model=batch_req.model,
            backend="pytorch",
            device="cpu",
            precision=PrecisionKind.FP32,
            output=TensorPayload(name="output", shape=(bs, 4), dtype=TensorDType.FLOAT32, data=raw),
            timing=InferenceTiming(admission_timestamp_ns=clock(), model_exec_ms=0.2),
        )

    ol_spec = _make_spec(instance_id="ol")
    ol_sched = DynamicBatchScheduler(
        BatchingConfig(
            enabled=True,
            max_batch_size=2,
            preferred_batch_sizes=(2,),
            max_queue_delay_ms=100.0,
            max_queue_requests=2,
            max_queue_tensor_bytes=1024,
            max_in_flight_batches=1,
        ),
        _slow_exec,
        clock_ns=clock,
    )
    ol_sched.start()
    try:
        # Fill in-flight batch (2) + queue (2), then burst 10 excess requests.
        inflight = [
            asyncio.create_task(ol_sched.submit(_make_req(f"i-{i}", ol_spec), ol_spec))
            for i in range(2)
        ]
        await overload_started.wait()
        queued = [
            asyncio.create_task(ol_sched.submit(_make_req(f"q-{i}", ol_spec), ol_spec))
            for i in range(2)
        ]
        await asyncio.sleep(0)
        excess = await asyncio.gather(
            *[ol_sched.submit(_make_req(f"x-{i}", ol_spec), ol_spec) for i in range(10)],
            return_exceptions=True,
        )
        assert all(
            isinstance(e, EngineError) and e.code is EngineErrorCode.QUEUE_FULL for e in excess
        )
        assert ol_sched.metrics().queued_requests == 2
        assert ol_sched.metrics().queued_tensor_bytes == 2 * 48
        overload_gate.set()
        await asyncio.gather(*inflight, *queued)
        mm = ol_sched.metrics()
        assert mm.completed_requests == 4
        assert mm.rejected_requests == 10
        assert mm.submitted_requests == 4
        assert mm.outstanding_requests == 0
    finally:
        await ol_sched.shutdown()
