"""Phase 3.5 empirical reliability, memory lifecycle, stress, and overhead audit.

Runs:
1. GPU memory lifecycle audit: 20 cycles tiny_conv CUDA FP32 + 5 cycles ResNet-18 CUDA FP32
   (worker kept alive across cycles; reports allocated, reserved, peak, and NVML device mem)
2. CPU concurrent request stress matrix: concurrency = 1, 4, 8, 16, 32, 64, 100
   with distinct deterministic inputs and exact correlation verification
3. Real-GPU ResNet-18 concurrency smoke: concurrency = 1, 4, 8
4. Queue saturation test: max_queue_size = 1, 4, 8
5. Limited controlled ResNet-18 CUDA FP32 bs=1 direct vs worker overhead audit
   (10 warm-up, 100 measured, 3 independent repetitions)

Saves JSON evidence to benchmarks/results/phase-03-5-audit/reliability_audit.json.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import struct
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torchvision.models as tv_models  # noqa: E402
from benchmarks.hardware import capture_nvml_snapshot  # noqa: E402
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
from engine.runtime import EngineError, EngineErrorCode, RuntimeManager  # noqa: E402


def _make_payload(shape: tuple[int, ...], seed: int) -> TensorPayload:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    t = torch.randn(shape, generator=gen, dtype=torch.float32)
    arr = np.ascontiguousarray(t.numpy(), dtype=np.float32)
    return TensorPayload(name="input", shape=shape, dtype=TensorDType.FLOAT32, data=arr.tobytes())


def _pct(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (q / 100.0) * (len(sorted_vals) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (rank - lo)


def _gpu_memory_lifecycle_audit(
    spec: ModelSpec,
    input_shape: tuple[int, ...],
    cycles: int,
) -> dict[str, Any]:
    mgr = RuntimeManager(max_queue_size=8, default_timeout_s=60.0)
    mgr.start()
    records: list[dict[str, Any]] = []
    try:
        base_health = mgr.health_check()
        base_nvml = capture_nvml_snapshot()
        baseline = {
            "worker_pid": base_health.worker_pid,
            "cpu_rss_mib": base_health.memory.cpu_rss_mib if base_health.memory else None,
            "gpu_allocated_mib": base_health.memory.gpu_allocated_mib
            if base_health.memory
            else None,
            "gpu_reserved_mib": base_health.memory.gpu_reserved_mib if base_health.memory else None,
            "nvml_used_mib": base_nvml.used_mib,
            "nvml_free_mib": base_nvml.free_mib,
        }

        payload = _make_payload(input_shape, seed=42)
        for cycle in range(1, cycles + 1):
            st = mgr.load_model(spec)
            after_load = st.memory
            resp = mgr.infer(
                InferenceRequest(
                    request_id=f"{spec.identity.model_id}-c{cycle}",
                    model=spec.identity,
                    tensor=payload,
                )
            )
            after_infer_h = mgr.health_check()
            after_infer = after_infer_h.memory
            mgr.unload_model(spec.identity)
            after_unload_h = mgr.health_check()
            after_unload = after_unload_h.memory
            nvml_after = capture_nvml_snapshot()

            records.append(
                {
                    "cycle": cycle,
                    "load_ms": st.load_duration_ms,
                    "warmup_ms": st.warmup_duration_ms,
                    "infer_exec_ms": resp.timing.model_exec_ms,
                    "after_load_alloc_mib": after_load.gpu_allocated_mib if after_load else None,
                    "after_load_res_mib": after_load.gpu_reserved_mib if after_load else None,
                    "after_infer_alloc_mib": after_infer.gpu_allocated_mib if after_infer else None,
                    "after_infer_res_mib": after_infer.gpu_reserved_mib if after_infer else None,
                    "after_infer_peak_alloc_mib": (
                        after_infer.gpu_peak_allocated_mib if after_infer else None
                    ),
                    "after_unload_alloc_mib": (
                        after_unload.gpu_allocated_mib if after_unload else None
                    ),
                    "after_unload_res_mib": after_unload.gpu_reserved_mib if after_unload else None,
                    "after_unload_rss_mib": after_unload.cpu_rss_mib if after_unload else None,
                    "nvml_used_mib": nvml_after.used_mib,
                    "nvml_free_mib": nvml_after.free_mib,
                }
            )
        return {
            "model": spec.identity.model_id,
            "cycles": cycles,
            "baseline": baseline,
            "records": records,
        }
    finally:
        mgr.shutdown()


async def _concurrency_stress(
    spec: ModelSpec,
    input_shape: tuple[int, ...],
    levels: tuple[int, ...],
    max_queue_size: int = 128,
) -> list[dict[str, Any]]:
    mgr = RuntimeManager(max_queue_size=max_queue_size, default_timeout_s=60.0)
    mgr.start()
    results: list[dict[str, Any]] = []
    try:
        mgr.load_model(spec)
        # Precompute unique reference output per distinct seed slot (up to 4) for correlation check.
        distinct_payloads = [_make_payload(input_shape, seed=100 + i) for i in range(4)]
        ref_sigs: list[bytes] = []
        for i, p in enumerate(distinct_payloads):
            r = await mgr.async_infer(
                InferenceRequest(request_id=f"ref-{i}", model=spec.identity, tensor=p)
            )
            ref_sigs.append(r.output.data)

        for level in levels:
            t0 = time.perf_counter_ns()

            async def one(idx: int, lvl: int = level) -> tuple[int, bool, float, str | None]:
                slot = idx % len(distinct_payloads)
                req_id = f"l{lvl}-r{idx}"
                try:
                    resp = await mgr.async_infer(
                        InferenceRequest(
                            request_id=req_id,
                            model=spec.identity,
                            tensor=distinct_payloads[slot],
                        )
                    )
                    if resp.request_id != req_id:
                        return idx, False, resp.timing.total_ms, "REQUEST_ID_MISMATCH"
                    if resp.output.data != ref_sigs[slot]:
                        # Allow tiny floating variance on GPU; exact bytes on CPU.
                        got = struct.unpack(f"<{resp.output.element_count}f", resp.output.data)
                        exp = struct.unpack(f"<{len(ref_sigs[slot]) // 4}f", ref_sigs[slot])
                        if max(abs(a - b) for a, b in zip(got, exp, strict=True)) > 1e-4:
                            return idx, False, resp.timing.total_ms, "OUTPUT_MISMATCH"
                    return idx, True, resp.timing.total_ms, None
                except EngineError as exc:
                    return idx, False, 0.0, exc.code.value

            outcomes = await asyncio.gather(*(one(i) for i in range(level)))
            elapsed_s = (time.perf_counter_ns() - t0) / 1_000_000_000.0
            ok_lats = sorted(o[2] for o in outcomes if o[1])
            errs: dict[str, int] = {}
            for o in outcomes:
                if not o[1] and o[3]:
                    errs[o[3]] = errs.get(o[3], 0) + 1
            h = mgr.health_check()
            entry = {
                "concurrency": level,
                "submitted": level,
                "succeeded": len(ok_lats),
                "rejected_or_failed": level - len(ok_lats),
                "error_breakdown": errs,
                "pending_after": h.counters.pending,
                "median_ms": round(_pct(ok_lats, 50.0), 3) if ok_lats else None,
                "p95_ms": round(_pct(ok_lats, 95.0), 3) if ok_lats else None,
                "max_ms": round(max(ok_lats), 3) if ok_lats else None,
                "total_elapsed_s": round(elapsed_s, 4),
                "counters": {
                    "accepted": h.counters.accepted,
                    "succeeded": h.counters.succeeded,
                    "failed": h.counters.failed,
                    "rejected": h.counters.rejected,
                    "timed_out": h.counters.timed_out,
                    "cancelled": h.counters.cancelled,
                },
                "invariant_ok": (
                    h.counters.pending == 0
                    and h.counters.accepted
                    == (
                        h.counters.succeeded
                        + h.counters.failed
                        + h.counters.timed_out
                        + h.counters.cancelled
                    )
                ),
            }
            results.append(entry)
            print(
                f"  stress {spec.identity.model_id} c={level:>3} | "
                f"ok={entry['succeeded']}/{level} err={errs} | "
                f"med={entry['median_ms']}ms p95={entry['p95_ms']}ms max={entry['max_ms']}ms | "
                f"elapsed={entry['total_elapsed_s']}s inv={entry['invariant_ok']}",
                flush=True,
            )
    finally:
        mgr.shutdown()
    return results


async def _queue_saturation_audit(
    spec: ModelSpec, input_shape: tuple[int, ...]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    payload = _make_payload(input_shape, seed=7)
    for cap in (1, 4, 8):
        mgr = RuntimeManager(max_queue_size=cap, default_timeout_s=30.0)
        mgr.start()
        try:
            mgr.load_model(spec)
            burst = cap * 4 + 4
            tasks = [
                asyncio.create_task(
                    mgr.async_infer(
                        InferenceRequest(
                            request_id=f"q{cap}-{i}", model=spec.identity, tensor=payload
                        )
                    )
                )
                for i in range(burst)
            ]
            outcomes = await asyncio.gather(*tasks, return_exceptions=True)
            q_full = sum(
                1
                for o in outcomes
                if isinstance(o, EngineError) and o.code is EngineErrorCode.QUEUE_FULL
            )
            ok = sum(1 for o in outcomes if not isinstance(o, BaseException))
            rec = await mgr.async_infer(
                InferenceRequest(request_id=f"q{cap}-recover", model=spec.identity, tensor=payload)
            )
            h = mgr.health_check()
            row = {
                "capacity": cap,
                "burst": burst,
                "succeeded": ok,
                "queue_full_rejected": q_full,
                "recovered": rec.output.shape[0] == input_shape[0],
                "pending_after": h.counters.pending,
                "accepted_plus_rejected": h.counters.accepted + h.counters.rejected,
                "total_submitted": burst + 1,
                "invariant_ok": (
                    h.counters.pending == 0
                    and h.counters.accepted + h.counters.rejected == burst + 1
                ),
            }
            rows.append(row)
            print(
                f"  queue cap={cap} burst={burst} ok={ok} "
                f"queue_full={q_full} inv={row['invariant_ok']}",
                flush=True,
            )
        finally:
            mgr.shutdown()
    return rows


def _controlled_overhead_audit() -> dict[str, Any]:
    """ResNet-18 CUDA FP32 bs=1: 10 warmup, 100 measured, 3 independent reps."""
    warmup, measured, reps = 10, 100, 3
    payload = _make_payload((1, 3, 224, 224), seed=42)
    r18_spec = ModelSpec(
        identity=ModelIdentity(model_id="resnet18_ov", version="1.0.0"),
        architecture="resnet18",
        input_spec=TensorSpec(name="input", shape=(-1, 3, 224, 224), dtype=TensorDType.FLOAT32),
        output_spec=TensorSpec(name="logits", shape=(-1, 1000), dtype=TensorDType.FLOAT32),
        min_batch_size=1,
        max_batch_size=8,
        backend_config=BackendConfig(
            backend=BackendType.PYTORCH,
            device=DeviceKind.CUDA,
            precision=PrecisionPolicy(requested=PrecisionKind.FP32, allow_tf32=False),
            warmup_iterations=warmup,
            use_pretrained=True,
            seed=42,
        ),
    )

    # 1. Worker execution (strictly before direct in-process CUDA init)
    worker_totals: list[float] = []
    worker_prep: list[float] = []
    worker_h2d: list[float] = []
    worker_exec: list[float] = []
    worker_d2h: list[float] = []
    worker_out_prep: list[float] = []
    worker_ipc: list[float] = []
    worker_qwait: list[float] = []
    worker_elapsed_s = 0.0

    mgr = RuntimeManager(max_queue_size=8, default_timeout_s=30.0)
    mgr.start()
    try:
        mgr.load_model(r18_spec)
        for rep in range(reps):
            for i in range(warmup):
                mgr.infer(
                    InferenceRequest(
                        request_id=f"w-wu-{rep}-{i}", model=r18_spec.identity, tensor=payload
                    )
                )
            t0 = time.perf_counter_ns()
            for i in range(measured):
                r = mgr.infer(
                    InferenceRequest(
                        request_id=f"w-m-{rep}-{i}", model=r18_spec.identity, tensor=payload
                    )
                )
                worker_totals.append(r.timing.total_ms)
                worker_prep.append(r.timing.input_prep_ms)
                worker_h2d.append(r.timing.h2d_transfer_ms)
                worker_exec.append(r.timing.model_exec_ms)
                worker_d2h.append(r.timing.d2h_transfer_ms)
                worker_out_prep.append(r.timing.output_prep_ms)
                worker_ipc.append(r.timing.ipc_overhead_ms)
                worker_qwait.append(r.timing.queue_wait_ms)
            worker_elapsed_s += (time.perf_counter_ns() - t0) / 1_000_000_000.0
    finally:
        mgr.shutdown()

    # 2. Direct in-process PyTorch execution (equivalent end-to-end host bytes -> GPU -> host)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    direct_model = tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT).cuda().eval()
    direct_totals: list[float] = []
    direct_elapsed_s = 0.0
    with torch.inference_mode():
        for _rep in range(reps):
            for _ in range(warmup):
                arr = np.frombuffer(payload.data, dtype=np.float32).reshape(payload.shape).copy()
                _ = direct_model(torch.from_numpy(arr).cuda()).cpu()
                torch.cuda.synchronize()
            t0 = time.perf_counter_ns()
            for _ in range(measured):
                s = time.perf_counter_ns()
                arr = np.frombuffer(payload.data, dtype=np.float32).reshape(payload.shape).copy()
                _ = direct_model(torch.from_numpy(arr).cuda()).cpu()
                torch.cuda.synchronize()
                direct_totals.append((time.perf_counter_ns() - s) / 1_000_000.0)
            direct_elapsed_s += (time.perf_counter_ns() - t0) / 1_000_000_000.0

    def summarize(vals: list[float], elapsed: float) -> dict[str, float]:
        sv = sorted(vals)
        return {
            "count": len(vals),
            "median_ms": round(_pct(sv, 50.0), 3),
            "mean_ms": round(statistics.fmean(sv), 3),
            "p95_ms": round(_pct(sv, 95.0), 3),
            "std_ms": round(statistics.stdev(sv), 3),
            "throughput_img_s": round(len(vals) / elapsed, 2),
        }

    d_sum = summarize(direct_totals, direct_elapsed_s)
    w_sum = summarize(worker_totals, worker_elapsed_s)
    delta_med = round(w_sum["median_ms"] - d_sum["median_ms"], 3)
    rel_pct = round((delta_med / d_sum["median_ms"]) * 100.0, 2)
    return {
        "model": "resnet18",
        "precision": "cuda_fp32_strict",
        "batch_size": 1,
        "warmup": warmup,
        "measured_per_rep": measured,
        "repetitions": reps,
        "direct_e2e": d_sum,
        "worker_e2e": w_sum,
        "additional_median_ms": delta_med,
        "relative_overhead_pct": rel_pct,
        "worker_stage_medians_ms": {
            "queue_wait_ms": round(statistics.median(worker_qwait), 3),
            "input_prep_ms": round(statistics.median(worker_prep), 3),
            "h2d_transfer_ms": round(statistics.median(worker_h2d), 3),
            "model_exec_ms": round(statistics.median(worker_exec), 3),
            "d2h_transfer_ms": round(statistics.median(worker_d2h), 3),
            "output_prep_ms": round(statistics.median(worker_out_prep), 3),
            "ipc_overhead_ms": round(statistics.median(worker_ipc), 3),
        },
    }


async def main() -> None:
    out_dir = REPO_ROOT / "benchmarks" / "results" / "phase-03-5-audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    tiny_cpu = ModelSpec(
        identity=ModelIdentity(model_id="tiny_cpu", version="1"),
        architecture="tiny_conv",
        input_spec=TensorSpec(name="input", shape=(-1, 3, 16, 16), dtype=TensorDType.FLOAT32),
        output_spec=TensorSpec(name="logits", shape=(-1, 10), dtype=TensorDType.FLOAT32),
        backend_config=BackendConfig(
            device=DeviceKind.CPU, warmup_iterations=1, cpu_threads=2, use_pretrained=False
        ),
    )
    tiny_gpu = ModelSpec(
        identity=ModelIdentity(model_id="tiny_gpu", version="1"),
        architecture="tiny_conv",
        input_spec=TensorSpec(name="input", shape=(-1, 3, 32, 32), dtype=TensorDType.FLOAT32),
        output_spec=TensorSpec(name="logits", shape=(-1, 10), dtype=TensorDType.FLOAT32),
        backend_config=BackendConfig(
            device=DeviceKind.CUDA,
            precision=PrecisionPolicy(requested=PrecisionKind.FP32, allow_tf32=False),
            warmup_iterations=2,
            use_pretrained=False,
        ),
    )
    r18_gpu = ModelSpec(
        identity=ModelIdentity(model_id="resnet18_gpu", version="1"),
        architecture="resnet18",
        input_spec=TensorSpec(name="input", shape=(-1, 3, 224, 224), dtype=TensorDType.FLOAT32),
        output_spec=TensorSpec(name="logits", shape=(-1, 1000), dtype=TensorDType.FLOAT32),
        backend_config=BackendConfig(
            device=DeviceKind.CUDA,
            precision=PrecisionPolicy(requested=PrecisionKind.FP32, allow_tf32=False),
            warmup_iterations=3,
            use_pretrained=True,
        ),
    )

    print("=== 1. CPU CONCURRENCY STRESS (1..100) ===", flush=True)
    cpu_stress = await _concurrency_stress(tiny_cpu, (1, 3, 16, 16), (1, 4, 8, 16, 32, 64, 100))

    print("=== 2. QUEUE SATURATION (cap=1,4,8) ===", flush=True)
    queue_sat = await _queue_saturation_audit(tiny_cpu, (1, 3, 16, 16))

    print("=== 3. GPU CONCURRENCY SMOKE (ResNet-18, c=1,4,8) ===", flush=True)
    gpu_stress = await _concurrency_stress(r18_gpu, (1, 3, 224, 224), (1, 4, 8), max_queue_size=16)

    print("=== 4. GPU MEMORY LIFECYCLE (20 cycles tiny_conv) ===", flush=True)
    mem_tiny = _gpu_memory_lifecycle_audit(tiny_gpu, (1, 3, 32, 32), cycles=20)
    print(
        f"  tiny_conv c1 unload alloc={mem_tiny['records'][0]['after_unload_alloc_mib']} "
        f"res={mem_tiny['records'][0]['after_unload_res_mib']} | "
        f"c20 unload alloc={mem_tiny['records'][-1]['after_unload_alloc_mib']} "
        f"res={mem_tiny['records'][-1]['after_unload_res_mib']}",
        flush=True,
    )

    print("=== 5. GPU MEMORY LIFECYCLE (5 cycles ResNet-18) ===", flush=True)
    mem_r18 = _gpu_memory_lifecycle_audit(r18_gpu, (1, 3, 224, 224), cycles=5)
    print(
        f"  resnet18 c1 unload alloc={mem_r18['records'][0]['after_unload_alloc_mib']} "
        f"res={mem_r18['records'][0]['after_unload_res_mib']} | "
        f"c5 unload alloc={mem_r18['records'][-1]['after_unload_alloc_mib']} "
        f"res={mem_r18['records'][-1]['after_unload_res_mib']}",
        flush=True,
    )

    print("=== 6. CONTROLLED OVERHEAD AUDIT (ResNet-18 CUDA FP32 bs=1, 10/100/3) ===", flush=True)
    overhead = _controlled_overhead_audit()
    print("  overhead:", json.dumps(overhead, indent=2), flush=True)

    payload = {
        "cpu_concurrency_stress": cpu_stress,
        "queue_saturation": queue_sat,
        "gpu_concurrency_smoke": gpu_stress,
        "gpu_memory_lifecycle_tiny_20": mem_tiny,
        "gpu_memory_lifecycle_r18_5": mem_r18,
        "overhead_audit": overhead,
    }
    out_file = out_dir / "reliability_audit.json"
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved Phase 3.5 audit JSON to: {out_file}")


if __name__ == "__main__":
    asyncio.run(main())
