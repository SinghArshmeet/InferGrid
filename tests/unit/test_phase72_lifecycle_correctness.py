"""Deterministic Phase 7.2 regression tests for aggregate timeout ownership & forced shutdown."""

from __future__ import annotations

import asyncio
import struct
from collections.abc import Callable
from uuid import uuid4

import pytest
from backend.deployments.routing import DeploymentRouter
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
from engine.contracts.requests import InferenceRequest, TensorPayload
from engine.contracts.responses import InferenceResponse
from engine.runtime.exceptions import EngineError, EngineErrorCode


def _make_spec(instance_id: str = "p72") -> ModelSpec:
    return ModelSpec(
        identity=ModelIdentity(model_id="tiny_conv", version="1.0.0", instance_id=instance_id),
        architecture="tiny_conv",
        input_spec=TensorSpec(name="input", shape=(-1, 3, 2, 2), dtype=TensorDType.FLOAT32),
        output_spec=TensorSpec(name="output", shape=(-1, 4), dtype=TensorDType.FLOAT32),
        min_batch_size=1,
        max_batch_size=8,
        backend_config=BackendConfig(
            backend=BackendType.PYTORCH,
            device=DeviceKind.CPU,
            precision=PrecisionPolicy(requested=PrecisionKind.FP32),
            use_pretrained=False,
        ),
    )


def _make_req(req_id: str, spec: ModelSpec) -> InferenceRequest:
    vals = [1.0] * 12
    raw = struct.pack("<12f", *vals)
    return InferenceRequest(
        request_id=req_id,
        model=spec.identity,
        tensor=TensorPayload(name="input", shape=(1, 3, 2, 2), dtype=TensorDType.FLOAT32, data=raw),
    )


async def test_aggregate_timeout_preserves_execution_lease_until_late_worker_reply() -> None:
    """When aggregate execution times out, execution leases MUST stay held until worker finishes."""
    spec = _make_spec("timeout-late")
    started = asyncio.Event()
    worker_finish = asyncio.Event()
    captured_hook: list[Callable[[], None] | None] = [None]
    lease_counts = {"a": 0, "b": 0}

    async def _timeout_but_worker_continues(
        _batch_req: InferenceRequest,
        _spec: ModelSpec,
        _timeout_s: float | None,
        *,
        on_execution_complete: Callable[[], None] | None = None,
    ) -> InferenceResponse:
        captured_hook[0] = on_execution_complete
        started.set()
        # Simulate RuntimeManager._async_infer_direct raising REQUEST_TIMEOUT
        # while WorkerClient still holds on_execution_complete until late reply!
        await asyncio.sleep(0.02)
        raise EngineError(
            EngineErrorCode.REQUEST_TIMEOUT,
            "Aggregate batch timed out; worker still executing.",
            retryable=True,
        )

    sched = DynamicBatchScheduler(
        BatchingConfig(
            enabled=True,
            max_batch_size=2,
            preferred_batch_sizes=(2,),
            max_queue_delay_ms=100.0,
            max_in_flight_batches=1,
        ),
        _timeout_but_worker_continues,
        has_execution_hook=True,
    )
    sched.start()
    try:
        ta = asyncio.create_task(
            sched.submit(
                _make_req("a", spec),
                spec,
                timeout_s=0.05,
                on_execution_complete=lambda: lease_counts.__setitem__("a", lease_counts["a"] + 1),
            )
        )
        tb = asyncio.create_task(
            sched.submit(
                _make_req("b", spec),
                spec,
                timeout_s=0.05,
                on_execution_complete=lambda: lease_counts.__setitem__("b", lease_counts["b"] + 1),
            )
        )
        await started.wait()
        res = await asyncio.gather(ta, tb, return_exceptions=True)
        assert all(
            isinstance(r, EngineError) and r.code is EngineErrorCode.REQUEST_TIMEOUT for r in res
        )

        # CRITICAL: Worker has NOT finished yet -> leases MUST NOT be released and
        # in_flight_batches MUST remain 1 so no hidden backlog or premature unload happens!
        assert lease_counts == {"a": 0, "b": 0}
        assert sched.metrics().in_flight_batches == 1
        assert sched.active_requests_for_key(spec.identity.key) == 2

        # Late worker completion arrives -> leases fire STRICTLY ONCE and counters drain to 0.
        assert captured_hook[0] is not None
        captured_hook[0]()
        captured_hook[0]()  # duplicate completion must be ignored
        worker_finish.set()
        await asyncio.sleep(0)
        assert lease_counts == {"a": 1, "b": 1}
        assert sched.metrics().in_flight_batches == 0
        assert sched.active_requests_for_key(spec.identity.key) == 0
        assert sched.metrics().outstanding_requests == 0
    finally:
        await sched.shutdown()


async def test_deployment_stop_waits_for_timed_out_aggregate_execution() -> None:
    """DeploymentRouter.wait_for_drain() MUST stay blocked until late worker reply fires."""
    spec = _make_spec("drain-late")
    router = DeploymentRouter()
    dep_id = uuid4()
    await router.register_ready(
        deployment_id=dep_id,
        model_id=uuid4(),
        version="1.0.0",
        runtime_instance_id="drain-late",
    )
    started = asyncio.Event()
    hook_box: list[Callable[[], None] | None] = [None]

    async def _late_worker_exec(
        _batch_req: InferenceRequest,
        _spec: ModelSpec,
        _timeout_s: float | None,
        *,
        on_execution_complete: Callable[[], None] | None = None,
    ) -> InferenceResponse:
        hook_box[0] = on_execution_complete
        started.set()
        raise EngineError(EngineErrorCode.REQUEST_TIMEOUT, "timed out while executing")

    sched = DynamicBatchScheduler(
        BatchingConfig(
            enabled=True, max_batch_size=2, preferred_batch_sizes=(2,), max_queue_delay_ms=50.0
        ),
        _late_worker_exec,
        has_execution_hook=True,
    )
    sched.start()
    loop = asyncio.get_running_loop()
    try:
        lease_a = await router.acquire_lease(dep_id)
        lease_b = await router.acquire_lease(dep_id)
        ta = asyncio.create_task(
            sched.submit(
                _make_req("da", spec),
                spec,
                timeout_s=0.1,
                on_execution_complete=lambda: lease_a.release_execution_nowait_from_thread(loop),
            )
        )
        tb = asyncio.create_task(
            sched.submit(
                _make_req("db", spec),
                spec,
                timeout_s=0.1,
                on_execution_complete=lambda: lease_b.release_execution_nowait_from_thread(loop),
            )
        )
        await started.wait()
        await asyncio.gather(ta, tb, return_exceptions=True)
        await lease_a.release_caller(succeeded=False)
        await lease_b.release_caller(succeeded=False)

        assert await router.begin_drain(dep_id) == 2
        assert await router.wait_for_drain(dep_id, timeout_s=0.05) is False

        # Now late worker completion arrives -> drain unblocks cleanly!
        assert hook_box[0] is not None
        hook_box[0]()
        assert await router.wait_for_drain(dep_id, timeout_s=1.0) is True
    finally:
        await sched.shutdown()


async def test_forced_shutdown_during_blocked_execution_resolves_all_futures_and_leases() -> None:
    """When shutdown() times out and forcibly cancels batch tasks, zero futures/leases leak."""
    spec = _make_spec("forced-shut")
    started = asyncio.Event()
    never_done = asyncio.Event()
    leases = {"s1": 0, "s2": 0}

    async def _blocked_exec(
        _batch_req: InferenceRequest,
        _spec: ModelSpec,
        _timeout_s: float | None,
    ) -> InferenceResponse:
        started.set()
        await never_done.wait()
        raise AssertionError("unreachable")

    sched = DynamicBatchScheduler(
        BatchingConfig(
            enabled=True, max_batch_size=2, preferred_batch_sizes=(2,), max_queue_delay_ms=50.0
        ),
        _blocked_exec,
    )
    sched.start()
    t1 = asyncio.create_task(
        sched.submit(
            _make_req("s1", spec),
            spec,
            on_execution_complete=lambda: leases.__setitem__("s1", leases["s1"] + 1),
        )
    )
    t2 = asyncio.create_task(
        sched.submit(
            _make_req("s2", spec),
            spec,
            on_execution_complete=lambda: leases.__setitem__("s2", leases["s2"] + 1),
        )
    )
    await started.wait()

    # Force cancellation after short shutdown timeout.
    await sched.shutdown(timeout_s=0.05)
    # Repeated shutdown must be idempotent.
    await sched.shutdown(timeout_s=0.05)

    results = await asyncio.gather(t1, t2, return_exceptions=True)
    assert all(
        isinstance(r, EngineError) and r.code is EngineErrorCode.SCHEDULER_UNAVAILABLE
        for r in results
    )
    assert leases == {"s1": 1, "s2": 1}
    m = sched.metrics()
    assert m.outstanding_requests == 0
    assert m.in_flight_batches == 0
    assert m.failed_requests == 2
    assert sched.active_requests_for_key(spec.identity.key) == 0


async def test_all_callers_timeout_then_worker_crashes_releases_leases_once() -> None:
    """All callers disconnect before worker crash -> crash fires leases strictly once."""
    spec = _make_spec("disconnect-crash")
    started = asyncio.Event()
    hook_box: list[Callable[[], None] | None] = [None]
    leases = {"x1": 0, "x2": 0}

    async def _exec(
        _batch_req: InferenceRequest,
        _spec: ModelSpec,
        _timeout_s: float | None,
        *,
        on_execution_complete: Callable[[], None] | None = None,
    ) -> InferenceResponse:
        hook_box[0] = on_execution_complete
        started.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    sched = DynamicBatchScheduler(
        BatchingConfig(
            enabled=True, max_batch_size=2, preferred_batch_sizes=(2,), max_queue_delay_ms=50.0
        ),
        _exec,
        has_execution_hook=True,
    )
    sched.start()
    t1 = asyncio.create_task(
        sched.submit(
            _make_req("x1", spec),
            spec,
            on_execution_complete=lambda: leases.__setitem__("x1", leases["x1"] + 1),
        )
    )
    t2 = asyncio.create_task(
        sched.submit(
            _make_req("x2", spec),
            spec,
            on_execution_complete=lambda: leases.__setitem__("x2", leases["x2"] + 1),
        )
    )
    await started.wait()
    t1.cancel()
    t2.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t1
    with pytest.raises(asyncio.CancelledError):
        await t2

    # Still executing in worker -> leases NOT yet released.
    assert leases == {"x1": 0, "x2": 0}
    assert sched.metrics().in_flight_batches == 1

    # Forced shutdown cancels task; then simulated WorkerClient._fail_all_pending fires hook!
    await sched.shutdown(timeout_s=0.05)
    assert leases == {"x1": 0, "x2": 0}  # worker still owned execution until crash callback!
    assert hook_box[0] is not None
    hook_box[0]()
    hook_box[0]()  # duplicate ignored
    await asyncio.sleep(0)
    assert leases == {"x1": 1, "x2": 1}
    assert sched.metrics().in_flight_batches == 0
    assert sched.metrics().outstanding_requests == 0
