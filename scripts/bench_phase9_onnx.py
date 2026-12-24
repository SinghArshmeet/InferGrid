"""Phase 9 comprehensive ONNX Runtime vs PyTorch benchmark & numerical audit.

Experiments (all raw evidence saved to gitignored ``benchmarks/results/phase-09/``):
1. Numerical correctness matrix: PyTorch CPU FP32 ref vs PyTorch CUDA FP32,
   ORT CPU FP32, ORT CUDA FP32 across batch sizes 1, 2, 4, 8, 16, 32.
2. Execution-provider node placement audit via ORT profiler JSON.
3. Graph optimization ablation: disabled, basic, extended, all (init, warmup,
   steady-state latency, throughput, max numerical delta).
4. Performance matrix (ResNet-18 & ResNet-50, bs=1,2,4,8,16,32, 5 alternating
   paired repetitions): model-only latency/throughput, cold-start/session init,
   warmup, standard ORT vs CUDA I/O binding, NVML VRAM/util/temp/power.
5. Worker IPC & dynamic batching comparison (PyTorch CUDA vs ORT CUDA, c=16).

Does NOT modify laptop power settings or historical Phase 2-8 results.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from engine.backends.onnxruntime import ONNXRuntimeBackend
from engine.backends.pytorch import PyTorchBackend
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
from engine.runtime.manager import RuntimeManager

OUT_PATH = Path("benchmarks/results/phase-09/phase9_onnx.json")
ONNX_DIR = Path("artifacts/onnx")
BATCH_SIZES = (1, 2, 4, 8, 16, 32)
OPT_LEVELS = ("disabled", "basic", "extended", "all")


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (p / 100.0) * (len(s) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    return round(s[lo] + (s[hi] - s[lo]) * (idx - lo), 4)


def _nvml_sample() -> dict[str, Any]:
    try:
        import pynvml

        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
        util = pynvml.nvmlDeviceGetUtilizationRates(h)
        temp = int(pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU))
        power_w = round(float(pynvml.nvmlDeviceGetPowerUsage(h)) / 1000.0, 2)
        name = pynvml.nvmlDeviceGetName(h)
        driver = pynvml.nvmlSystemGetDriverVersion()
        return {
            "gpu_name": name.decode() if isinstance(name, bytes) else str(name),
            "driver": driver.decode() if isinstance(driver, bytes) else str(driver),
            "vram_total_mib": round(mem.total / 1048576.0, 2),
            "vram_used_mib": round(mem.used / 1048576.0, 2),
            "vram_free_mib": round(mem.free / 1048576.0, 2),
            "gpu_util_pct": int(util.gpu),
            "temp_c": temp,
            "power_w": power_w,
        }
    except Exception:
        return {}


def _spec(
    arch: str,
    backend: BackendType,
    device: DeviceKind,
    *,
    opt_level: str = "all",
    io_binding: bool = False,
    max_bs: int = 32,
) -> ModelSpec:
    manifest = json.loads((ONNX_DIR / f"{arch}_fp32.manifest.json").read_text(encoding="utf-8"))
    return ModelSpec(
        identity=ModelIdentity(
            model_id=f"p9-{arch}-{backend.value}-{device.value}-{opt_level}-{int(io_binding)}",
            version="1.0.0",
        ),
        architecture=arch,
        input_spec=TensorSpec(name="input", shape=(-1, 3, 224, 224), dtype=TensorDType.FLOAT32),
        output_spec=TensorSpec(name="logits", shape=(-1, 1000), dtype=TensorDType.FLOAT32),
        backend_config=BackendConfig(
            backend=backend,
            device=device,
            precision=PrecisionPolicy(
                requested=PrecisionKind.FP32,
                execution_mode=ExecutionMode.EXPERIMENTAL,
                allow_tf32=False,
            ),
            warmup_iterations=2,
            use_pretrained=True,
            seed=42,
            artifact_path=(
                str(ONNX_DIR / f"{arch}_fp32.onnx") if backend is BackendType.ONNXRUNTIME else None
            ),
            artifact_sha256=(
                str(manifest["artifact_sha256"]) if backend is BackendType.ONNXRUNTIME else None
            ),
            onnx_graph_opt_level=opt_level,
            onnx_enable_io_binding=io_binding,
        ),
        min_batch_size=1,
        max_batch_size=max_bs,
    )


def _input_payload(bs: int, seed: int = 42) -> TensorPayload:
    gen = torch.Generator().manual_seed(seed)
    t = torch.randn((bs, 3, 224, 224), generator=gen, dtype=torch.float32)
    arr = np.ascontiguousarray(t.numpy(), dtype="<f4")
    return TensorPayload(
        name="input", shape=tuple(arr.shape), dtype=TensorDType.FLOAT32, data=arr.tobytes()
    )


def _compare_logits(ref: np.ndarray[Any, Any], cand: np.ndarray[Any, Any]) -> dict[str, Any]:
    diff = np.abs(cand - ref)
    max_abs = float(np.max(diff))
    mean_abs = float(np.mean(diff))
    # Defined near-zero handling: compute relative error strictly on |ref| >= 1e-4.
    mask = np.abs(ref) >= 1e-4
    max_rel = float(np.max(diff[mask] / np.abs(ref[mask]))) if np.any(mask) else 0.0
    near_zero_pct = round(100.0 * float(np.mean(~mask)), 4)

    ref_flat = ref.reshape(-1).astype(np.float64)
    cand_flat = cand.reshape(-1).astype(np.float64)
    denom = float(np.linalg.norm(ref_flat) * np.linalg.norm(cand_flat))
    cosine = float(np.dot(ref_flat, cand_flat) / denom) if denom > 0 else 1.0

    ref_t1 = np.argmax(ref, axis=1)
    cand_t1 = np.argmax(cand, axis=1)
    top1 = float(np.mean(ref_t1 == cand_t1))

    top5_hits = 0
    for i in range(ref.shape[0]):
        r5 = set(np.argsort(ref[i])[-5:].tolist())
        c5 = set(np.argsort(cand[i])[-5:].tolist())
        if r5 == c5:
            top5_hits += 1
    top5 = top5_hits / max(1, ref.shape[0])

    # Phase 2.5 combined_v1 FP32 tolerance: atol=1e-5, rtol=1.3e-6.
    allowed = 1e-5 + 1.3e-6 * np.abs(ref)
    fail_cnt = int(np.sum(diff > allowed))
    total = int(ref.size)
    return {
        "max_abs_err": max_abs,
        "mean_abs_err": mean_abs,
        "max_rel_err_ge_1e4": max_rel,
        "near_zero_pct": near_zero_pct,
        "cosine_sim": cosine,
        "top1_agree": round(top1, 6),
        "top5_agree": round(top5, 6),
        "nan_count": int(np.sum(np.isnan(cand))),
        "inf_count": int(np.sum(np.isinf(cand))),
        "combined_v1_fail_count": fail_cnt,
        "combined_v1_fail_pct": round(100.0 * fail_cnt / max(1, total), 5),
        "combined_v1_pass": fail_cnt == 0,
    }


def _numerical_matrix() -> list[dict[str, Any]]:
    print("=== 1. NUMERICAL CORRECTNESS MATRIX (bs=1,2,4,8,16,32) ===", flush=True)
    rows: list[dict[str, Any]] = []
    for arch in ("resnet18", "resnet50"):
        pt_cpu = PyTorchBackend()
        pt_cpu.load(_spec(arch, BackendType.PYTORCH, DeviceKind.CPU))
        pt_cuda = PyTorchBackend()
        pt_cuda.load(_spec(arch, BackendType.PYTORCH, DeviceKind.CUDA))
        ort_cpu = ONNXRuntimeBackend()
        ort_cpu.load(_spec(arch, BackendType.ONNXRUNTIME, DeviceKind.CPU))
        ort_cuda = ONNXRuntimeBackend()
        ort_cuda.load(_spec(arch, BackendType.ONNXRUNTIME, DeviceKind.CUDA))
        try:
            for bs in BATCH_SIZES:
                pl = _input_payload(bs, seed=42)
                o_ref, _ = pt_cpu.infer(pl, 1)
                ref = np.frombuffer(o_ref.data, dtype=np.float32).reshape(bs, 1000)
                for label, be in (
                    ("pytorch_cuda", pt_cuda),
                    ("ort_cpu", ort_cpu),
                    ("ort_cuda", ort_cuda),
                ):
                    o_c, _ = be.infer(pl, 1)
                    cand = np.frombuffer(o_c.data, dtype=np.float32).reshape(bs, 1000)
                    metrics = _compare_logits(ref, cand)
                    rows.append({"arch": arch, "backend": label, "batch_size": bs, **metrics})
                    print(
                        f"  {arch:8s} {label:12s} bs={bs:2d}: "
                        f"maxAbs={metrics['max_abs_err']:.3e} "
                        f"meanAbs={metrics['mean_abs_err']:.3e} "
                        f"top1={metrics['top1_agree']:.3f} top5={metrics['top5_agree']:.3f} "
                        f"comb_v1={metrics['combined_v1_pass']}",
                        flush=True,
                    )
        finally:
            pt_cpu.unload()
            pt_cuda.unload()
            ort_cpu.unload()
            ort_cuda.unload()
    return rows


def _provider_profiling_audit() -> dict[str, Any]:
    print("\n=== 2. ORT PROFILER EXECUTION-PROVIDER NODE AUDIT ===", flush=True)
    audit: dict[str, Any] = {}
    for arch in ("resnet18", "resnet50"):
        be = ONNXRuntimeBackend(enable_profiling=True)
        be.load(_spec(arch, BackendType.ONNXRUNTIME, DeviceKind.CUDA))
        pl = _input_payload(8, seed=42)
        be.warmup(2)
        be.infer(pl, 1)
        prof_path = be.end_profiling()
        if prof_path is None:
            raise RuntimeError(f"Expected ORT profiling output for {arch}")
        events = json.loads(Path(prof_path).read_text(encoding="utf-8"))
        counts: dict[str, int] = {}
        cpu_ops: dict[str, int] = {}
        for ev in events:
            if ev.get("cat") != "Node":
                continue
            prov = str(ev.get("args", {}).get("provider", "unknown"))
            counts[prov] = counts.get(prov, 0) + 1
            if prov == "CPUExecutionProvider":
                op = str(ev.get("args", {}).get("op_name", "unknown"))
                cpu_ops[op] = cpu_ops.get(op, 0) + 1
        Path(prof_path).unlink(missing_ok=True)
        active = list(be.active_providers)
        be.unload()
        audit[arch] = {
            "active_providers": active,
            "node_counts_by_provider": counts,
            "cpu_fallback_op_counts": cpu_ops,
        }
        print(f"  {arch}: active={active} nodes={counts} cpu_ops={cpu_ops}", flush=True)
    return audit


def _graph_opt_ablation() -> list[dict[str, Any]]:
    print("\n=== 3. GRAPH OPTIMIZATION LEVEL ABLATION (bs=8, 20 iters) ===", flush=True)
    rows: list[dict[str, Any]] = []
    for arch in ("resnet18", "resnet50"):
        pl = _input_payload(8, seed=42)
        pt_cpu = PyTorchBackend()
        pt_cpu.load(_spec(arch, BackendType.PYTORCH, DeviceKind.CPU))
        o_ref, _ = pt_cpu.infer(pl, 1)
        ref = np.frombuffer(o_ref.data, dtype=np.float32).reshape(8, 1000)
        pt_cpu.unload()
        for dev in (DeviceKind.CUDA, DeviceKind.CPU):
            iters = 30 if dev is DeviceKind.CUDA else 10
            for opt in OPT_LEVELS:
                be = ONNXRuntimeBackend()
                t0 = time.perf_counter()
                be.load(_spec(arch, BackendType.ONNXRUNTIME, dev, opt_level=opt))
                load_ms = (time.perf_counter() - t0) * 1000.0
                warm_ms = be.warmup(3)
                mem_before = _nvml_sample() if dev is DeviceKind.CUDA else {}
                exec_ms: list[float] = []
                last_out = None
                for _ in range(iters):
                    last_out, tm = be.infer(pl, 1)
                    exec_ms.append(tm.model_exec_ms)
                mem_after = _nvml_sample() if dev is DeviceKind.CUDA else {}
                cand = np.frombuffer(last_out.data, dtype=np.float32).reshape(8, 1000)  # type: ignore[union-attr]
                max_err = float(np.max(np.abs(cand - ref)))
                med = _pct(exec_ms, 50)
                ips = round(8.0 / max(1e-6, med / 1000.0), 2)
                row = {
                    "arch": arch,
                    "device": dev.value,
                    "opt_level": opt,
                    "session_init_ms": round(be.session_init_ms, 3),
                    "total_load_ms": round(load_ms, 3),
                    "warmup_ms": round(warm_ms, 3),
                    "p50_ms": med,
                    "p95_ms": _pct(exec_ms, 95),
                    "p99_ms": _pct(exec_ms, 99),
                    "images_per_sec": ips,
                    "max_abs_err_vs_pt_cpu": max_err,
                    "vram_used_mib": mem_after.get("vram_used_mib"),
                    "vram_delta_mib": (
                        round(mem_after["vram_used_mib"] - mem_before["vram_used_mib"], 2)
                        if mem_after and mem_before
                        else None
                    ),
                }
                rows.append(row)
                be.unload()
                print(
                    f"  {arch:8s} {dev.value:4s} opt={opt:8s}: "
                    f"init={row['session_init_ms']:7.2f}ms "
                    f"warm={row['warmup_ms']:7.2f}ms P50={med:6.3f}ms ips={ips:7.1f} "
                    f"maxErr={max_err:.3e}",
                    flush=True,
                )
    return rows


def _make_backend(backend: BackendType, dev: DeviceKind, io_binding: bool) -> Any:
    _ = (dev, io_binding)
    return PyTorchBackend() if backend is BackendType.PYTORCH else ONNXRuntimeBackend()


def _perf_matrix() -> list[dict[str, Any]]:
    print("\n=== 4. PERFORMANCE MATRIX (5 alternating reps, bs=1,2,4,8,16,32) ===", flush=True)
    rows: list[dict[str, Any]] = []
    configs = [
        ("pytorch_cpu", BackendType.PYTORCH, DeviceKind.CPU, False),
        ("ort_cpu", BackendType.ONNXRUNTIME, DeviceKind.CPU, False),
        ("pytorch_cuda", BackendType.PYTORCH, DeviceKind.CUDA, False),
        ("ort_cuda", BackendType.ONNXRUNTIME, DeviceKind.CUDA, False),
        ("ort_cuda_iobind", BackendType.ONNXRUNTIME, DeviceKind.CUDA, True),
    ]
    for arch in ("resnet18", "resnet50"):
        for bs in BATCH_SIZES:
            pl = _input_payload(bs, seed=42)
            # 5 alternating paired orders to minimize thermal/ordering bias.
            rep_data: dict[str, dict[str, list[float]]] = {
                lbl: {
                    "exec_ms": [],
                    "e2e_ms": [],
                    "h2d_ms": [],
                    "d2h_ms": [],
                    "load_ms": [],
                    "warm_ms": [],
                }
                for lbl, *_ in configs
            }
            vram_peak: dict[str, float | None] = {lbl: None for lbl, *_ in configs}
            for rep in range(5):
                order = configs if rep % 2 == 0 else list(reversed(configs))
                for lbl, bt, dev, iob in order:
                    # Keep CPU runs concise while keeping GPU percentile counts strong.
                    n_iters = 25 if dev is DeviceKind.CUDA else (5 if bs >= 16 else 8)
                    be = _make_backend(bt, dev, iob)
                    t0 = time.perf_counter()
                    be.load(_spec(arch, bt, dev, io_binding=iob))
                    load_ms = (time.perf_counter() - t0) * 1000.0
                    warm_ms = be.warmup(2)
                    rep_data[lbl]["load_ms"].append(load_ms)
                    rep_data[lbl]["warm_ms"].append(warm_ms)
                    for _ in range(n_iters):
                        w0 = time.perf_counter()
                        _, tm = be.infer(pl, 1)
                        e2e = (time.perf_counter() - w0) * 1000.0
                        rep_data[lbl]["exec_ms"].append(tm.model_exec_ms)
                        rep_data[lbl]["e2e_ms"].append(e2e)
                        rep_data[lbl]["h2d_ms"].append(tm.h2d_transfer_ms)
                        rep_data[lbl]["d2h_ms"].append(tm.d2h_transfer_ms)
                    if dev is DeviceKind.CUDA:
                        nv = _nvml_sample()
                        if nv.get("vram_used_mib") is not None:
                            prev = vram_peak[lbl]
                            vram_peak[lbl] = (
                                max(prev, nv["vram_used_mib"])
                                if prev is not None
                                else nv["vram_used_mib"]
                            )
                    be.unload()

            for lbl, _bt, dev, iob in configs:
                ex = rep_data[lbl]["exec_ms"]
                e2e = rep_data[lbl]["e2e_ms"]
                med_ex = _pct(ex, 50)
                med_e2e = _pct(e2e, 50)
                row = {
                    "arch": arch,
                    "backend": lbl,
                    "device": dev.value,
                    "io_binding": iob,
                    "batch_size": bs,
                    "samples_measured": len(ex),
                    "load_ms_median": round(statistics.median(rep_data[lbl]["load_ms"]), 3),
                    "warmup_ms_median": round(statistics.median(rep_data[lbl]["warm_ms"]), 3),
                    "exec_p50_ms": med_ex,
                    "exec_p95_ms": _pct(ex, 95),
                    "exec_p99_ms": _pct(ex, 99),
                    "exec_mean_ms": round(statistics.mean(ex), 4),
                    "exec_std_ms": round(statistics.stdev(ex), 4) if len(ex) > 1 else 0.0,
                    "e2e_p50_ms": med_e2e,
                    "e2e_p95_ms": _pct(e2e, 95),
                    "h2d_p50_ms": _pct(rep_data[lbl]["h2d_ms"], 50),
                    "d2h_p50_ms": _pct(rep_data[lbl]["d2h_ms"], 50),
                    "exec_images_per_sec": round(bs / max(1e-6, med_ex / 1000.0), 2),
                    "e2e_images_per_sec": round(bs / max(1e-6, med_e2e / 1000.0), 2),
                    "device_vram_used_mib_max": vram_peak[lbl],
                }
                rows.append(row)
                print(
                    f"  {arch:8s} {lbl:15s} bs={bs:2d}: execP50={med_ex:7.3f}ms "
                    f"P99={row['exec_p99_ms']:7.3f}ms e2eIPS={row['e2e_images_per_sec']:7.1f} "
                    f"load={row['load_ms_median']:7.1f}ms",
                    flush=True,
                )
    return rows


async def _worker_and_batching() -> list[dict[str, Any]]:
    print("\n=== 5. WORKER IPC & DYNAMIC BATCHING (CUDA FP32, c=16, N=256) ===", flush=True)
    rows: list[dict[str, Any]] = []
    raw = _input_payload(1, seed=42).data
    for arch in ("resnet18", "resnet50"):
        for lbl, bt, batch_on in (
            ("pytorch_cuda_single", BackendType.PYTORCH, False),
            ("ort_cuda_single", BackendType.ONNXRUNTIME, False),
            ("pytorch_cuda_batched", BackendType.PYTORCH, True),
            ("ort_cuda_batched", BackendType.ONNXRUNTIME, True),
        ):
            rt = RuntimeManager(
                batching_config=BatchingConfig(
                    enabled=batch_on,
                    max_batch_size=32,
                    preferred_batch_sizes=(4, 8, 16, 32),
                    max_queue_delay_ms=2.0,
                )
            )
            rt.start()
            try:
                sp = _spec(arch, bt, DeviceKind.CUDA)
                rt.load_model(sp)
                for w in range(8):
                    await rt.async_infer(
                        InferenceRequest(
                            request_id=f"w-{lbl}-{w}",
                            model=sp.identity,
                            tensor=TensorPayload(
                                name="input",
                                shape=(1, 3, 224, 224),
                                dtype=TensorDType.FLOAT32,
                                data=raw,
                            ),
                        )
                    )
                sem = asyncio.Semaphore(16)
                lats: list[float] = []
                errs = 0
                n_req = 256
                t0 = time.perf_counter()

                async def _one(
                    i: int,
                    _sem: asyncio.Semaphore = sem,
                    _rt: RuntimeManager = rt,
                    _lbl: str = lbl,
                    _sp: ModelSpec = sp,
                    _lats: list[float] = lats,
                ) -> None:
                    nonlocal errs
                    async with _sem:
                        s0 = time.perf_counter()
                        try:
                            await _rt.async_infer(
                                InferenceRequest(
                                    request_id=f"wb-{_lbl}-{i}",
                                    model=_sp.identity,
                                    tensor=TensorPayload(
                                        name="input",
                                        shape=(1, 3, 224, 224),
                                        dtype=TensorDType.FLOAT32,
                                        data=raw,
                                    ),
                                )
                            )
                            _lats.append((time.perf_counter() - s0) * 1000.0)
                        except Exception:
                            errs += 1

                await asyncio.gather(*[_one(i) for i in range(n_req)])
                elapsed = max(1e-6, time.perf_counter() - t0)
                bs_m = rt.get_batch_scheduler_metrics()
                row = {
                    "arch": arch,
                    "config": lbl,
                    "batching_enabled": batch_on,
                    "requests_ok": len(lats),
                    "errors": errs,
                    "rps": round(len(lats) / elapsed, 2),
                    "p50_ms": _pct(lats, 50),
                    "p95_ms": _pct(lats, 95),
                    "p99_ms": _pct(lats, 99),
                    "mean_batch_size": bs_m.mean_effective_batch_size if bs_m else 1.0,
                }
                rows.append(row)
                if rt.batch_scheduler is not None:
                    await rt.batch_scheduler.shutdown(timeout_s=5.0)
                print(
                    f"  {arch:8s} {lbl:20s}: rps={row['rps']:6.2f} P50={row['p50_ms']:6.2f}ms "
                    f"P99={row['p99_ms']:6.2f}ms meanBS={row['mean_batch_size']:.2f} err={errs}",
                    flush=True,
                )
            finally:
                rt.shutdown()
    return rows


async def _run() -> dict[str, Any]:
    import onnxruntime as ort

    import onnx

    return {
        "timestamp_utc": datetime.now(tz=UTC).isoformat(),
        "environment": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
            "available_providers": ort.get_available_providers(),
            "gpu": _nvml_sample(),
        },
        "numerical_matrix": _numerical_matrix(),
        "provider_profiling_audit": _provider_profiling_audit(),
        "graph_opt_ablation": _graph_opt_ablation(),
        "performance_matrix": _perf_matrix(),
        "worker_and_batching": await _worker_and_batching(),
    }


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    res = asyncio.run(_run())
    OUT_PATH.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 9 benchmark evidence to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
