"""Integration tests for isolated spawn worker, IPC, concurrency, and crash recovery."""

from __future__ import annotations

import asyncio
import math
import os
import signal
import struct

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


def _cpu_tiny_spec(model_id: str = "tiny", version: str = "v1") -> ModelSpec:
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
            warmup_iterations=2,
            cpu_threads=2,
            use_pretrained=False,
            seed=42,
        ),
    )


def _tensor_payload(batch_size: int, seed: int = 42) -> TensorPayload:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    t = torch.randn((batch_size, 3, 16, 16), generator=gen, dtype=torch.float32)
    return TensorPayload(
        name="input",
        shape=(batch_size, 3, 16, 16),
        dtype=TensorDType.FLOAT32,
        data=t.contiguous().numpy().tobytes(),
    )


@pytest.mark.integration
def test_worker_cpu_lifecycle_parity_multiple_models_and_cleanup() -> None:
    mgr = RuntimeManager(max_queue_size=16, default_timeout_s=15.0)
    mgr.start()
    worker_pid = mgr.health_check().worker_pid
    assert worker_pid is not None and worker_pid != os.getpid()

    try:
        spec1 = _cpu_tiny_spec("tiny_a", "v1")
        spec2 = _cpu_tiny_spec("tiny_b", "v1")

        # Inference before loading must fail cleanly.
        with pytest.raises(EngineError) as exc_nf:
            mgr.infer(
                InferenceRequest(
                    request_id="req-missing",
                    model=spec1.identity,
                    tensor=_tensor_payload(1),
                )
            )
        assert exc_nf.value.code is EngineErrorCode.MODEL_NOT_FOUND

        # Load + duplicate load check
        st1 = mgr.load_model(spec1)
        assert st1.state is ModelLifecycleState.READY
        assert st1.metadata is not None
        assert st1.load_duration_ms is not None and st1.load_duration_ms >= 0.0
        assert st1.warmup_duration_ms is not None and st1.warmup_duration_ms >= 0.0

        with pytest.raises(EngineError) as exc_dup:
            mgr.load_model(spec1)
        assert exc_dup.value.code is EngineErrorCode.MODEL_ALREADY_LOADED

        # Multiple model instances coexisting
        st2 = mgr.load_model(spec2)
        assert st2.state is ModelLifecycleState.READY
        assert len(mgr.list_models()) == 2

        # Direct PyTorch numerical parity check
        payload = _tensor_payload(2, seed=123)
        resp = mgr.infer(
            InferenceRequest(request_id="req-ok-1", model=spec1.identity, tensor=payload)
        )
        assert resp.output.shape == (2, 10)
        assert resp.output.dtype is TensorDType.FLOAT32
        assert resp.worker_pid == worker_pid
        assert resp.timing.total_ms >= resp.timing.worker_total_ms >= 0.0
        assert resp.timing.model_exec_ms >= 0.0

        from engine.backends.pytorch import PyTorchBackend

        direct = PyTorchBackend()
        direct.load(spec1)
        direct_out, _ = direct.infer(payload, 0)
        direct.unload()

        got = struct.unpack(f"<{resp.output.element_count}f", resp.output.data)
        exp = struct.unpack(f"<{direct_out.element_count}f", direct_out.data)
        assert max(abs(a - b) for a, b in zip(got, exp, strict=True)) == pytest.approx(
            0.0, abs=1e-6
        )

        # Repeated load/unload idempotency
        assert mgr.unload_model(spec1.identity) is True
        assert mgr.unload_model(spec1.identity) is False
        st1_re = mgr.load_model(spec1)
        assert st1_re.state is ModelLifecycleState.READY
        assert mgr.unload_model(spec1.identity) is True
        assert mgr.unload_model(spec2.identity) is True
        assert mgr.list_models() == []
    finally:
        mgr.shutdown()

    # Verify child worker exited cleanly (no orphaned process).
    health_after = mgr.health_check()
    assert health_after.status == "stopped"
    assert health_after.worker_alive is False
    with pytest.raises(ProcessLookupError):
        os.kill(worker_pid, 0)


@pytest.mark.integration
async def test_concurrent_async_requests_correlation_and_cancellation() -> None:
    mgr = RuntimeManager(max_queue_size=16, default_timeout_s=15.0)
    mgr.start()
    try:
        spec = _cpu_tiny_spec("tiny_conc", "v1")
        mgr.load_model(spec)

        # Submit multiple distinct outstanding requests concurrently and verify correlation.
        async def run_one(idx: int) -> tuple[str, list[float]]:
            p = _tensor_payload(1, seed=100 + idx)
            req = InferenceRequest(request_id=f"conc-{idx}", model=spec.identity, tensor=p)
            resp = await mgr.async_infer(req)
            assert resp.request_id == f"conc-{idx}"
            vals = list(struct.unpack(f"<{resp.output.element_count}f", resp.output.data))
            return resp.request_id, vals

        results = await asyncio.gather(*(run_one(i) for i in range(6)))
        assert len({r[0] for r in results}) == 6
        # Different seeds must yield distinct outputs (confirms no response misrouting).
        assert results[0][1] != results[1][1]

        # Expired deadline rejected cleanly.
        with pytest.raises(EngineError) as exc_to:
            await mgr.async_infer(
                InferenceRequest(
                    request_id="tiny-deadline",
                    model=spec.identity,
                    tensor=_tensor_payload(1),
                    deadline_ms=0.001,
                )
            )
        assert exc_to.value.code is EngineErrorCode.REQUEST_TIMEOUT

        # Cancelled task leaves zero pending requests.
        task = asyncio.create_task(
            mgr.async_infer(
                InferenceRequest(
                    request_id="cancel-me",
                    model=spec.identity,
                    tensor=_tensor_payload(1),
                )
            )
        )
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        health = mgr.health_check()
        assert health.counters.pending == 0
        assert math.isclose(health.counters.succeeded, 6)
    finally:
        mgr.shutdown()


@pytest.mark.integration
def test_unexpected_worker_crash_and_explicit_restart() -> None:
    mgr = RuntimeManager(max_queue_size=8, default_timeout_s=10.0)
    mgr.start()
    try:
        spec = _cpu_tiny_spec("tiny_crash", "v1")
        mgr.load_model(spec)
        old_pid = mgr.health_check().worker_pid
        assert old_pid is not None

        # Simulate sudden worker crash with SIGKILL.
        os.kill(old_pid, signal.SIGKILL)

        # Next request fails cleanly with WORKER_UNAVAILABLE (never hangs).
        with pytest.raises(EngineError) as exc_crash:
            mgr.infer(
                InferenceRequest(
                    request_id="after-crash",
                    model=spec.identity,
                    tensor=_tensor_payload(1),
                )
            )
        assert exc_crash.value.code is EngineErrorCode.WORKER_UNAVAILABLE
        assert mgr.health_check().status == "degraded"

        # Explicit restart spawns a fresh healthy worker.
        mgr.restart_worker()
        new_pid = mgr.health_check().worker_pid
        assert new_pid is not None and new_pid != old_pid
        assert mgr.health_check().worker_restarts == 1

        st = mgr.load_model(spec)
        assert st.state is ModelLifecycleState.READY
        resp = mgr.infer(
            InferenceRequest(
                request_id="after-restart",
                model=spec.identity,
                tensor=_tensor_payload(1),
            )
        )
        assert resp.worker_pid == new_pid
        assert resp.output.shape == (1, 10)
    finally:
        mgr.shutdown()
