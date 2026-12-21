"""Standalone Phase 3 smoke demonstration of the isolated inference engine.

Demonstrates:
1. Runtime startup & spawn-isolated worker handshake (zero CUDA init in parent)
2. Lightweight CPU inference (tiny_conv)
3. Real GPU inference with official ResNet-18 weights (CUDA FP32, strict)
4. Concurrent async request submission & correlation
5. Invalid request rejection before GPU dispatch
6. Parity verification vs direct PyTorch execution
7. Small controlled IPC overhead comparison (separate from Phase 2 baseline)
8. Clean unload, memory reporting, and graceful shutdown

Usage:
    uv run python examples/engine_smoke_demo.py
"""

from __future__ import annotations

import asyncio
import math
import os
import statistics
import struct
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torchvision.models as tv_models  # noqa: E402
from engine.contracts import (  # noqa: E402
    BackendConfig,
    BackendType,
    DeviceKind,
    InferenceRequest,
    ModelIdentity,
    ModelSpec,
    PrecisionKind,
    PrecisionPolicy,
    TensorDType,
    TensorPayload,
    TensorSpec,
)
from engine.runtime import EngineError, RuntimeManager  # noqa: E402


def _make_payload(shape: tuple[int, ...], seed: int) -> TensorPayload:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    tensor = torch.randn(shape, generator=gen, dtype=torch.float32)
    arr = np.ascontiguousarray(tensor.numpy(), dtype=np.float32)
    return TensorPayload(
        name="input",
        shape=shape,
        dtype=TensorDType.FLOAT32,
        data=arr.tobytes(),
    )


def _unpack_f32(payload: TensorPayload) -> list[float]:
    return list(struct.unpack(f"<{payload.element_count}f", payload.data))


async def _run_demo() -> int:
    print(f"=== InferGrid Phase 3 Engine Smoke Demo (parent PID={os.getpid()}) ===")
    # Ensure parent process never initializes CUDA before spawning worker.
    if torch.cuda.is_initialized():
        raise RuntimeError("Parent initialized CUDA before worker spawn!")

    mgr = RuntimeManager(max_queue_size=16, default_timeout_s=30.0)
    mgr.start()
    worker_pid = mgr.health_check().worker_pid
    print(f"[1-2] Runtime & isolated worker started (worker PID={worker_pid})")

    try:
        # --- Lightweight CPU Demonstration ---
        cpu_spec = ModelSpec(
            identity=ModelIdentity(model_id="tiny_cpu", version="1.0.0"),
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
                cpu_threads=4,
                use_pretrained=False,
                seed=42,
            ),
        )
        cpu_status = mgr.load_model(cpu_spec)
        print(
            f"[3-4] CPU model loaded: {cpu_status.identity.key} "
            f"state={cpu_status.state.value} load={cpu_status.load_duration_ms}ms "
            f"warmup={cpu_status.warmup_duration_ms}ms"
        )
        cpu_resp = mgr.infer(
            InferenceRequest(
                request_id="cpu-smoke-1",
                model=cpu_spec.identity,
                tensor=_make_payload((1, 3, 16, 16), seed=7),
            )
        )
        print(
            f"[5-6] CPU infer OK: shape={cpu_resp.output.shape} "
            f"exec={cpu_resp.timing.model_exec_ms:.3f}ms total={cpu_resp.timing.total_ms:.3f}ms "
            f"ipc={cpu_resp.timing.ipc_overhead_ms:.3f}ms"
        )
        mgr.unload_model(cpu_spec.identity)

        # --- Real GPU Demonstration (ResNet-18 FP32) ---
        if not torch.cuda.is_available():
            print("CUDA unavailable; skipping GPU section.")
            return 0

        r18_spec = ModelSpec(
            identity=ModelIdentity(model_id="resnet18", version="1.0.0"),
            architecture="resnet18",
            input_spec=TensorSpec(name="input", shape=(-1, 3, 224, 224), dtype=TensorDType.FLOAT32),
            output_spec=TensorSpec(name="logits", shape=(-1, 1000), dtype=TensorDType.FLOAT32),
            min_batch_size=1,
            max_batch_size=8,
            backend_config=BackendConfig(
                backend=BackendType.PYTORCH,
                device=DeviceKind.CUDA,
                precision=PrecisionPolicy(requested=PrecisionKind.FP32, allow_tf32=False),
                warmup_iterations=3,
                use_pretrained=True,
                seed=42,
            ),
        )
        gpu_status = mgr.load_model(r18_spec)
        mem = gpu_status.memory
        print(
            f"[3-4] GPU ResNet-18 loaded: state={gpu_status.state.value} "
            f"load={gpu_status.load_duration_ms}ms warmup={gpu_status.warmup_duration_ms}ms "
            f"weights={gpu_status.metadata.weights_id if gpu_status.metadata else 'n/a'} "
            f"gpu_alloc={mem.gpu_allocated_mib if mem else 'n/a'}MiB "
            f"gpu_res={mem.gpu_reserved_mib if mem else 'n/a'}MiB"
        )

        # Single request
        r18_payload = _make_payload((1, 3, 224, 224), seed=42)
        gpu_resp = mgr.infer(
            InferenceRequest(
                request_id="gpu-smoke-1",
                model=r18_spec.identity,
                tensor=r18_payload,
            )
        )
        print(
            f"[5-6] GPU infer OK: shape={gpu_resp.output.shape} "
            f"qwait={gpu_resp.timing.queue_wait_ms:.3f}ms "
            f"h2d={gpu_resp.timing.h2d_transfer_ms:.3f}ms "
            f"exec={gpu_resp.timing.model_exec_ms:.3f}ms "
            f"d2h={gpu_resp.timing.d2h_transfer_ms:.3f}ms "
            f"ipc={gpu_resp.timing.ipc_overhead_ms:.3f}ms "
            f"total={gpu_resp.timing.total_ms:.3f}ms"
        )

        # Concurrent async requests
        async def submit_one(i: int) -> tuple[str, float]:
            resp = await mgr.async_infer(
                InferenceRequest(
                    request_id=f"gpu-conc-{i}",
                    model=r18_spec.identity,
                    tensor=_make_payload((1, 3, 224, 224), seed=100 + i),
                )
            )
            return resp.request_id, resp.timing.total_ms

        conc = await asyncio.gather(*(submit_one(i) for i in range(4)))
        print(f"[7]   Concurrent async OK: {[(r, round(t, 2)) for r, t in conc]}")

        # Reject invalid shape request before GPU execution
        try:
            mgr.infer(
                InferenceRequest(
                    request_id="gpu-bad-shape",
                    model=r18_spec.identity,
                    tensor=_make_payload((1, 3, 64, 64), seed=1),
                )
            )
        except EngineError as exc:
            print(f"[8]   Invalid request rejected cleanly: {exc}")

        # Small controlled direct-vs-worker comparison (10 calls each, separate from Phase 2)
        worker_totals: list[float] = []
        worker_execs: list[float] = []
        for i in range(10):
            r = mgr.infer(
                InferenceRequest(
                    request_id=f"overhead-{i}",
                    model=r18_spec.identity,
                    tensor=r18_payload,
                )
            )
            worker_totals.append(r.timing.total_ms)
            worker_execs.append(r.timing.model_exec_ms)

        # Unload GPU model before creating direct PyTorch check inside parent
        unloaded = mgr.unload_model(r18_spec.identity)
        post_health = mgr.health_check()
        alloc_after = post_health.memory.gpu_allocated_mib if post_health.memory else "n/a"
        res_after = post_health.memory.gpu_reserved_mib if post_health.memory else "n/a"
        print(
            f"[9]   Unloaded ResNet-18={unloaded}; loaded_models={post_health.loaded_models} "
            f"gpu_alloc_after={alloc_after}MiB gpu_res_after={res_after}MiB"
        )
    finally:
        mgr.shutdown()

    # Confirm child worker exited cleanly
    pid_gone = False
    if worker_pid is not None:
        try:
            os.kill(worker_pid, 0)
        except ProcessLookupError:
            pid_gone = True
    print(f"[10]  Shutdown complete; worker PID {worker_pid} exited={pid_gone}")

    # Direct PyTorch parity & timing comparison (in-process, after worker exited)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        direct_model = tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT).cuda().eval()
        inp = torch.from_numpy(
            np.frombuffer(r18_payload.data, dtype=np.float32).reshape(r18_payload.shape).copy()
        )
        with torch.inference_mode():
            for _ in range(3):
                _ = direct_model(inp.cuda())
            torch.cuda.synchronize()
            direct_totals: list[float] = []
            for _ in range(10):
                t0 = time.perf_counter_ns()
                out = direct_model(inp.cuda()).cpu()
                torch.cuda.synchronize()
                direct_totals.append((time.perf_counter_ns() - t0) / 1_000_000.0)

        direct_vals = out.numpy().ravel().tolist()
        worker_vals = _unpack_f32(gpu_resp.output)
        max_abs = max(abs(a - b) for a, b in zip(worker_vals, direct_vals, strict=True))
        mean_abs = sum(abs(a - b) for a, b in zip(worker_vals, direct_vals, strict=True)) / len(
            worker_vals
        )
        print(
            f"[PARITY] Worker vs direct ResNet-18 CUDA FP32: "
            f"max_abs_diff={max_abs:.3e} mean_abs_diff={mean_abs:.3e} "
            f"all_finite={all(math.isfinite(x) for x in worker_vals)}"
        )
        d_med = statistics.median(direct_totals)
        w_med = statistics.median(worker_totals)
        we_med = statistics.median(worker_execs)
        print(
            f"[OVERHEAD] (10-call controlled smoke, separate from Phase 2 baseline) "
            f"direct_e2e_median={d_med:.3f}ms | worker_total_median={w_med:.3f}ms | "
            f"worker_model_exec_median={we_med:.3f}ms | "
            f"delta(worker_total - direct_e2e)={w_med - d_med:+.3f}ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_run_demo()))
