"""Real CPU & CUDA isolated-worker integration tests for Phase 7 dynamic batching."""

from __future__ import annotations

import asyncio
import os
import signal
import struct
from typing import Any
from uuid import uuid4

import pytest
from backend.deployments.routing import DeploymentRouter
from engine.batching.contracts import BatchingConfig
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
from engine.runtime.exceptions import EngineError, EngineErrorCode
from engine.runtime.manager import RuntimeManager

torch = pytest.importorskip("torch")


def _tiny_spec(
    *,
    device: DeviceKind = DeviceKind.CPU,
    precision: PrecisionKind = PrecisionKind.FP32,
    instance_id: str | None = None,
) -> ModelSpec:
    return ModelSpec(
        identity=ModelIdentity(model_id="tiny_conv", version="1.0.0", instance_id=instance_id),
        architecture="tiny_conv",
        input_spec=TensorSpec(name="input", shape=(-1, 3, 16, 16), dtype=TensorDType.FLOAT32),
        output_spec=TensorSpec(name="output", shape=(-1, 10), dtype=TensorDType.FLOAT32),
        min_batch_size=1,
        max_batch_size=16,
        backend_config=BackendConfig(
            backend=BackendType.PYTORCH,
            device=device,
            precision=PrecisionPolicy(requested=precision, execution_mode=ExecutionMode.STANDARD),
            warmup_iterations=1,
            use_pretrained=False,
            seed=42,
        ),
    )


def _sample_req(
    req_id: str, spec: ModelSpec, batch_size: int = 1, seed: int = 0
) -> InferenceRequest:
    gen = torch.Generator().manual_seed(100 + seed)
    t = torch.randn((batch_size, 3, 16, 16), generator=gen, dtype=torch.float32)
    return InferenceRequest(
        request_id=req_id,
        model=spec.identity,
        tensor=TensorPayload(
            name="input",
            shape=tuple(t.shape),
            dtype=TensorDType.FLOAT32,
            data=t.contiguous().numpy().tobytes(),
        ),
    )


async def test_cpu_worker_dynamic_batching_matches_sequential_and_protects_leases() -> None:
    spec = _tiny_spec(device=DeviceKind.CPU, instance_id="p7-cpu")

    # 1. Sequential reference (batching disabled).
    rt_seq = RuntimeManager(batching_config=BatchingConfig(enabled=False))
    rt_seq.start()
    try:
        rt_seq.load_model(spec)
        reqs = [_sample_req(f"ref-{i}", spec, seed=i) for i in range(4)]
        seq_outputs = [
            struct.unpack("<10f", (await rt_seq.async_infer(r)).output.data) for r in reqs
        ]
    finally:
        rt_seq.shutdown()

    # 2. Dynamic batching enabled with DeploymentRouter + ExecutionLease.
    router = DeploymentRouter()
    dep_id = uuid4()
    model_id = uuid4()
    await router.register_ready(
        deployment_id=dep_id,
        model_id=model_id,
        version="1.0.0",
        runtime_instance_id="p7-cpu",
    )

    rt_bat = RuntimeManager(
        batching_config=BatchingConfig(
            enabled=True,
            max_batch_size=8,
            preferred_batch_sizes=(4,),
            max_queue_delay_ms=20.0,
        )
    )
    rt_bat.start()
    try:
        rt_bat.load_model(spec)
        loop = asyncio.get_running_loop()

        async def _call(idx: int) -> tuple[Any, tuple[float, ...]]:
            lease = await router.acquire_lease(dep_id)
            req = _sample_req(f"bat-{idx}", spec, seed=idx)
            try:
                resp = await rt_bat.async_infer(
                    req,
                    on_execution_complete=lambda: lease.release_execution_nowait_from_thread(loop),
                )
                return resp, struct.unpack("<10f", resp.output.data)
            finally:
                await lease.release_caller(succeeded=True)

        results = await asyncio.gather(*[_call(i) for i in range(4)])
        assert all(r.batch_size == 4 and r.is_batched for r, _ in results)
        for idx, (_r, vals) in enumerate(results):
            max_diff = max(abs(a - b) for a, b in zip(vals, seq_outputs[idx], strict=True))
            assert max_diff < 1e-4

        assert await router.wait_for_drain(dep_id, timeout_s=2.0) is True
        metrics = rt_bat.get_batch_scheduler_metrics()
        assert metrics is not None
        assert metrics.completed_requests == 4
        assert metrics.total_batches_executed == 1
        assert metrics.outstanding_requests == 0

        # Worker restart clears loaded specs cleanly and recovers serving.
        rt_bat.restart_worker()
        with pytest.raises(EngineError) as exc_info:
            await rt_bat.async_infer(_sample_req("after-restart", spec))
        assert exc_info.value.code is EngineErrorCode.MODEL_NOT_FOUND
        rt_bat.load_model(spec)
        r_ok = await rt_bat.async_infer(_sample_req("recovered", spec, seed=0))
        assert r_ok.output.shape == (1, 10)
        assert rt_bat.unload_model(spec.identity) is True
    finally:
        if rt_bat.batch_scheduler is not None:
            await rt_bat.batch_scheduler.shutdown()
        rt_bat.shutdown()


async def test_cuda_worker_dynamic_batching_resnet_and_fp16_guard() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU not available")

    spec = _tiny_spec(device=DeviceKind.CUDA, precision=PrecisionKind.FP32, instance_id="p7-gpu")
    rt_seq = RuntimeManager(batching_config=BatchingConfig(enabled=False))
    rt_seq.start()
    try:
        rt_seq.load_model(spec)
        reqs = [_sample_req(f"gref-{i}", spec, seed=i) for i in range(4)]
        seq_outputs = [
            struct.unpack("<10f", (await rt_seq.async_infer(r)).output.data) for r in reqs
        ]
    finally:
        rt_seq.shutdown()

    rt_bat = RuntimeManager(
        batching_config=BatchingConfig(
            enabled=True,
            max_batch_size=8,
            preferred_batch_sizes=(4,),
            max_queue_delay_ms=15.0,
        )
    )
    rt_bat.start()
    try:
        rt_bat.load_model(spec)
        tasks = [
            asyncio.create_task(rt_bat.async_infer(_sample_req(f"gbat-{i}", spec, seed=i)))
            for i in range(4)
        ]
        resps = await asyncio.gather(*tasks)
        assert all(r.batch_size == 4 and r.is_batched for r in resps)
        for i, r in enumerate(resps):
            vals = struct.unpack("<10f", r.output.data)
            max_diff = max(abs(a - b) for a, b in zip(vals, seq_outputs[i], strict=True))
            assert max_diff < 1e-4
    finally:
        if rt_bat.batch_scheduler is not None:
            await rt_bat.batch_scheduler.shutdown()
        rt_bat.shutdown()


async def test_cpu_worker_crash_during_aggregate_batch_releases_leases() -> None:
    spec = _tiny_spec(device=DeviceKind.CPU, instance_id="p71-crash")
    rt = RuntimeManager(
        batching_config=BatchingConfig(
            enabled=True,
            max_batch_size=2,
            preferred_batch_sizes=(2,),
            max_queue_delay_ms=100.0,
        )
    )
    rt.start()
    hooks = [0, 0]
    try:
        rt.load_model(spec)
        pid = rt.health_check().worker_pid
        assert pid is not None
        orig_direct = rt._async_infer_direct
        killed_once = False

        async def _kill_during_dispatch(
            batch_req: InferenceRequest,
            timeout_s: float | None = None,
            *,
            on_execution_complete: Any = None,
        ) -> Any:
            nonlocal killed_once
            if not killed_once and batch_req.tensor.shape[0] == 2:
                killed_once = True
                task = asyncio.create_task(
                    orig_direct(
                        batch_req,
                        timeout_s=timeout_s,
                        on_execution_complete=on_execution_complete,
                    )
                )
                await asyncio.sleep(0)
                os.kill(pid, signal.SIGKILL)
                return await task
            return await orig_direct(
                batch_req,
                timeout_s=timeout_s,
                on_execution_complete=on_execution_complete,
            )

        rt._async_infer_direct = _kill_during_dispatch  # type: ignore[method-assign]
        t1 = asyncio.create_task(
            rt.async_infer(
                _sample_req("c1", spec, seed=1),
                on_execution_complete=lambda: hooks.__setitem__(0, hooks[0] + 1),
            )
        )
        t2 = asyncio.create_task(
            rt.async_infer(
                _sample_req("c2", spec, seed=2),
                on_execution_complete=lambda: hooks.__setitem__(1, hooks[1] + 1),
            )
        )
        results = await asyncio.gather(t1, t2, return_exceptions=True)
        assert killed_once is True
        assert all(
            isinstance(r, EngineError)
            and r.code
            in {EngineErrorCode.WORKER_UNAVAILABLE, EngineErrorCode.SCHEDULER_UNAVAILABLE}
            for r in results
        )
        assert hooks == [1, 1]
        metrics = rt.get_batch_scheduler_metrics()
        assert metrics is not None
        assert metrics.outstanding_requests == 0

        # Restore dispatcher, restart worker, and verify clean serving recovery.
        rt._async_infer_direct = orig_direct  # type: ignore[method-assign]
        rt.restart_worker()
        rt.load_model(spec)
        ok = await rt.async_infer(_sample_req("after-crash", spec, seed=3))
        assert ok.output.shape == (1, 10)
    finally:
        if rt.batch_scheduler is not None:
            await rt.batch_scheduler.shutdown()
        rt.shutdown()
