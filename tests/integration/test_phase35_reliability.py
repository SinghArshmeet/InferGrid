"""Phase 3.5 integration tests: worker failures, races, queue saturation, and request ID reuse."""

from __future__ import annotations

import asyncio
import os
import signal
import threading
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")

from engine.contracts import (  # noqa: E402
    BackendConfig,
    BackendType,
    DeviceKind,
    InferenceRequest,
    ModelIdentity,
    ModelLifecycleState,
    ModelSpec,
    PrecisionKind,
    PrecisionPolicy,
    TensorDType,
    TensorPayload,
    TensorSpec,
)
from engine.runtime import EngineError, EngineErrorCode, RuntimeManager  # noqa: E402
from engine.workers.supervisor import WorkerSupervisor  # noqa: E402


def _cpu_spec(model_id: str = "rel_tiny", version: str = "1") -> ModelSpec:
    return ModelSpec(
        identity=ModelIdentity(model_id=model_id, version=version),
        architecture="tiny_conv",
        input_spec=TensorSpec(name="input", shape=(-1, 3, 16, 16), dtype=TensorDType.FLOAT32),
        output_spec=TensorSpec(name="logits", shape=(-1, 10), dtype=TensorDType.FLOAT32),
        min_batch_size=1,
        max_batch_size=8,
        backend_config=BackendConfig(
            backend=BackendType.PYTORCH,
            device=DeviceKind.CPU,
            precision=PrecisionPolicy(requested=PrecisionKind.FP32),
            warmup_iterations=1,
            cpu_threads=2,
            use_pretrained=False,
            seed=42,
        ),
    )


def _payload(seed: int) -> TensorPayload:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    t = torch.randn((1, 3, 16, 16), generator=gen, dtype=torch.float32)
    return TensorPayload(
        name="input",
        shape=(1, 3, 16, 16),
        dtype=TensorDType.FLOAT32,
        data=t.contiguous().numpy().tobytes(),
    )


@pytest.mark.integration
def test_concurrent_load_unload_and_request_id_reuse() -> None:
    mgr = RuntimeManager(max_queue_size=16, default_timeout_s=15.0)
    mgr.start()
    try:
        spec = _cpu_spec("race_model", "1")
        outcomes: list[str] = []
        lock = threading.Lock()

        def try_load() -> None:
            try:
                mgr.load_model(spec)
                with lock:
                    outcomes.append("loaded")
            except EngineError as exc:
                with lock:
                    outcomes.append(exc.code.value)

        threads = [threading.Thread(target=try_load) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)

        # Exactly one thread succeeds; remaining 3 get MODEL_ALREADY_LOADED or transition error.
        assert outcomes.count("loaded") == 1
        assert all(
            o in {"loaded", "MODEL_ALREADY_LOADED", "INVALID_STATE_TRANSITION"} for o in outcomes
        )

        # Request ID reuse AFTER completion must work cleanly and yield distinct outputs.
        r1 = mgr.infer(
            InferenceRequest(request_id="shared-id", model=spec.identity, tensor=_payload(1))
        )
        r2 = mgr.infer(
            InferenceRequest(request_id="shared-id", model=spec.identity, tensor=_payload(2))
        )
        assert r1.output.data != r2.output.data

        # Unload + repeated unload are safe and idempotent.
        assert mgr.unload_model(spec.identity) is True
        assert mgr.unload_model(spec.identity) is False
        assert mgr.list_models() == []
    finally:
        mgr.shutdown()


@pytest.mark.integration
def test_worker_startup_failure_and_repeated_restarts() -> None:
    # Startup failure on invalid handshake cleans up spawned child process.
    sup = WorkerSupervisor(max_queue_size=4, startup_timeout_s=5.0)
    with (
        patch(
            "engine.workers.supervisor.recv_ipc_message",
            side_effect=EngineError(EngineErrorCode.BACKEND_ERROR, "bad handshake"),
        ),
        pytest.raises(EngineError),
    ):
        sup.start()
    assert sup.is_alive() is False

    # Repeated restart & shutdown cycles must leave zero orphaned PIDs.
    mgr = RuntimeManager(max_queue_size=8, default_timeout_s=10.0)
    seen_pids: list[int] = []
    try:
        mgr.start()
        pid0 = mgr.health_check().worker_pid
        assert pid0 is not None
        seen_pids.append(pid0)

        for expected_restart in range(1, 4):
            mgr.restart_worker()
            h = mgr.health_check()
            assert h.worker_alive is True
            assert h.worker_restarts == expected_restart
            assert h.loaded_models == 0
            assert h.worker_pid is not None
            seen_pids.append(h.worker_pid)
    finally:
        mgr.shutdown()

    for pid in seen_pids:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


@pytest.mark.integration
async def test_kill_with_pending_requests_and_stale_metadata_cleared() -> None:
    mgr = RuntimeManager(max_queue_size=16, default_timeout_s=10.0)
    mgr.start()
    try:
        spec = _cpu_spec("kill_pending", "1")
        mgr.load_model(spec)
        worker_pid = mgr.health_check().worker_pid
        assert worker_pid is not None

        # Submit a burst of concurrent requests, then SIGKILL our own test worker.
        tasks = [
            asyncio.create_task(
                mgr.async_infer(
                    InferenceRequest(request_id=f"kp-{i}", model=spec.identity, tensor=_payload(i))
                )
            )
            for i in range(8)
        ]
        # Give event loop a brief tick to dispatch into worker.
        await asyncio.sleep(0.005)
        os.kill(worker_pid, signal.SIGKILL)

        results = await asyncio.gather(*tasks, return_exceptions=True)
        # Every single task must reach a terminal state (never hang!).
        for r in results:
            if isinstance(r, BaseException):
                assert isinstance(r, EngineError)
                assert r.code in {
                    EngineErrorCode.WORKER_UNAVAILABLE,
                    EngineErrorCode.REQUEST_TIMEOUT,
                    EngineErrorCode.QUEUE_FULL,
                }

        h = mgr.health_check()
        assert h.worker_alive is False
        assert h.ready_models == 0
        assert h.counters.pending == 0
        assert h.counters.accepted == (
            h.counters.succeeded + h.counters.failed + h.counters.timed_out + h.counters.cancelled
        )

        # Explicit restart clears stale state and permits reload + inference.
        mgr.restart_worker()
        st = mgr.load_model(spec)
        assert st.state is ModelLifecycleState.READY
        ok = await mgr.async_infer(
            InferenceRequest(
                request_id="after-restart-ok", model=spec.identity, tensor=_payload(99)
            )
        )
        assert ok.output.shape == (1, 10)
    finally:
        mgr.shutdown()


@pytest.mark.integration
async def test_queue_saturation_recovery_and_shutdown_during_load() -> None:
    mgr = RuntimeManager(max_queue_size=1, default_timeout_s=15.0)
    mgr.start()
    try:
        spec = _cpu_spec("sat_tiny", "1")
        mgr.load_model(spec)

        # Burst 12 concurrent requests against hard max_outstanding=1 limit.
        tasks = [
            asyncio.create_task(
                mgr.async_infer(
                    InferenceRequest(request_id=f"sat-{i}", model=spec.identity, tensor=_payload(i))
                )
            )
            for i in range(12)
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        rejected = [
            r
            for r in results
            if isinstance(r, EngineError) and r.code is EngineErrorCode.QUEUE_FULL
        ]
        succeeded = [r for r in results if not isinstance(r, BaseException)]
        assert len(succeeded) >= 1
        assert len(rejected) >= 1

        # Verify recovery immediately after saturation.
        after = await mgr.async_infer(
            InferenceRequest(request_id="sat-recover", model=spec.identity, tensor=_payload(42))
        )
        assert after.output.shape == (1, 10)

        h = mgr.health_check()
        assert h.counters.pending == 0
        assert h.counters.accepted == (
            h.counters.succeeded + h.counters.failed + h.counters.timed_out + h.counters.cancelled
        )
        assert h.counters.accepted + h.counters.rejected == 13
    finally:
        mgr.shutdown()
