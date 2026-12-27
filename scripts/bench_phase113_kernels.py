"""Phase 11.3 warm-clock P-state-monitored CUDA kernel benchmark suite.

Covers:
  1. FP32 Parallel Reductions (sum & max): Naive, SharedTree, WarpShuffle, Hierarchical
     vs CPU FP64, NumPy FP32, PyTorch CUDA; plus block-size sweep (64..1024).
  2. FP32 Row-Major GEMM (TF32 strictly OFF): Naive, SharedTiled (8/16/32),
     RegisterBlocked (64x64x16, 4x4/thread), cuBLAS (CUBLAS_PEDANTIC_MATH),
     vs NumPy CPU, PyTorch CPU, PyTorch CUDA (allow_tf32=False).
     Includes square shapes (128..4096) and rectangular inference-like shapes.
  3. Batched Softmax: MultiStage, SharedMem, WarpShuffle, FusedOnline vs FP64 ref & PyTorch CUDA.
  4. Top-K & Fused Softmax+Top-K: K=1,5,10 comparing PyTorch, Separate CUDA, Fused CUDA,
     and Top-K logits-only (resident kernel vs E2E transfers, launches, intermediate bytes).

Writes structured JSON results to gitignored benchmarks/results/phase-11-3/.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
from engine.native import gemm as gemm_mod
from engine.native import postprocess as post_mod
from engine.native import reduce as reduce_mod

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "benchmarks" / "results" / "phase-11-3"


def _smi() -> dict[str, Any]:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return {"temp_c": "?", "power": "?", "clock_sm": "?", "clock_mem": "?", "pstate": "?"}
    raw = subprocess.check_output(  # noqa: S603
        [
            exe,
            "--query-gpu=temperature.gpu,power.draw,clocks.sm,clocks.mem,pstate,memory.used,memory.total",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    parts = [p.strip() for p in raw.split(",")]
    return {
        "temp_c": parts[0],
        "power": parts[1],
        "clock_sm": parts[2],
        "clock_mem": parts[3],
        "pstate": parts[4],
        "mem_used": parts[5],
        "mem_total": parts[6],
    }


def _stats(vals: list[float]) -> dict[str, float]:
    s = sorted(vals)
    n = len(s)
    med = statistics.median(s)
    p95 = s[min(n - 1, max(0, math.ceil(0.95 * n) - 1))]
    mean = statistics.fmean(s)
    stdev = statistics.stdev(s) if n > 1 else 0.0
    return {
        "p50_ms": float(med),
        "p95_ms": float(p95),
        "mean_ms": float(mean),
        "stdev_ms": float(stdev),
        "cv": float(stdev / mean) if mean > 0.0 else 0.0,
        "min_ms": float(s[0]),
        "max_ms": float(s[-1]),
        "n": float(n),
    }


def _warmup_gpu_clock(torch: Any) -> dict[str, Any]:
    """Drive the RTX 4060 out of P8 idle before timing."""
    a = torch.randn((2048, 2048), dtype=torch.float32, device="cuda")
    b = torch.randn((2048, 2048), dtype=torch.float32, device="cuda")
    for _ in range(25):
        _ = a @ b
    torch.cuda.synchronize()
    return _smi()


def bench_reductions(torch: Any, *, trials: int, reps: int) -> dict[str, Any]:
    print("=== [1/4] Benchmarking Reductions ===")
    sizes = [1_024, 16_384, 262_144, 1_000_000, 4_194_304, 16_777_216, 25_000_000]
    variants: list[reduce_mod.ReduceVariantName] = [
        "naive",
        "shared_tree",
        "warp_shuffle",
        "hierarchical",
    ]
    ev_f: Any = torch.cuda.Event
    e0, e1 = ev_f(enable_timing=True), ev_f(enable_timing=True)
    rng = np.random.default_rng(1131)
    py_rng = random.Random(1131)  # noqa: S311

    size_rows: list[dict[str, Any]] = []
    for n in sizes:
        x_np = rng.uniform(-1.0, 1.0, size=(n,)).astype(np.float32)
        x_gpu = torch.from_numpy(x_np).cuda()
        ref_sum = reduce_mod.reduce_sum_cpu_f64(x_np)
        ref_max = reduce_mod.reduce_max_cpu_f64(x_np)

        # Correctness errors once per variant (sum & max)
        errors: dict[str, dict[str, float]] = {}
        for var in variants:
            rs = reduce_mod.reduce_cuda(x_np, is_max=False, variant=var, block_size=256)
            rm = reduce_mod.reduce_cuda(x_np, is_max=True, variant=var, block_size=256)
            errors[var] = {
                "sum_abs_err": abs(rs.value - ref_sum),
                "sum_rel_err": abs(rs.value - ref_sum) / max(1e-12, abs(ref_sum)),
                "max_abs_err": abs(rm.value - ref_max),
                "sum_e2e_ms": rs.total_ms,
                "sum_h2d_ms": rs.h2d_ms,
                "sum_d2h_ms": rs.d2h_ms,
            }

        # Resident kernel-only alternating trials (each runs `reps` launches inside CUDA events)
        # Note: for Naive at huge N, 10x slower -> still bounded reps
        impls = [*variants, "pytorch_cuda_sum", "pytorch_cuda_max", "numpy_sum", "cpu_f64_sum"]
        samples: dict[str, list[float]] = {k: [] for k in impls}
        for _ in range(trials):
            order = list(impls)
            py_rng.shuffle(order)
            for nm in order:
                if nm in variants:
                    use_reps = min(reps, 5) if (nm == "naive" and n >= 16_777_216) else reps
                    t = reduce_mod.reduce_benchmark_resident(
                        x_np,
                        is_max=False,
                        variant=nm,  # type: ignore[arg-type]
                        block_size=256,
                        warmup=5,
                        repeats=use_reps,
                    )
                    samples[nm].append(t.kernel_ms)
                elif nm == "pytorch_cuda_sum":
                    _ = torch.sum(x_gpu)
                    torch.cuda.synchronize()
                    e0.record()
                    for _ in range(reps):
                        _ = torch.sum(x_gpu)
                    e1.record()
                    e1.synchronize()
                    samples[nm].append(float(e0.elapsed_time(e1)) / float(reps))
                elif nm == "pytorch_cuda_max":
                    _ = torch.max(x_gpu)
                    torch.cuda.synchronize()
                    e0.record()
                    for _ in range(reps):
                        _ = torch.max(x_gpu)
                    e1.record()
                    e1.synchronize()
                    samples[nm].append(float(e0.elapsed_time(e1)) / float(reps))
                elif nm == "numpy_sum":
                    t0 = time.perf_counter()
                    _ = float(np.sum(x_np))
                    samples[nm].append((time.perf_counter() - t0) * 1000.0)
                else:
                    t0 = time.perf_counter()
                    _ = reduce_mod.reduce_sum_cpu_f64(x_np)
                    samples[nm].append((time.perf_counter() - t0) * 1000.0)

        row_stats = {nm: _stats(samples[nm]) for nm in impls}
        bw_gbps = {
            nm: (float(n * 4) / (row_stats[nm]["p50_ms"] * 1e-3) / 1e9)
            if row_stats[nm]["p50_ms"] > 0
            else 0.0
            for nm in (*variants, "pytorch_cuda_sum", "pytorch_cuda_max")
        }
        size_rows.append(
            {
                "n": n,
                "bytes": n * 4,
                "ref_sum_f64": ref_sum,
                "ref_max_f64": ref_max,
                "errors": errors,
                "stats_ms": row_stats,
                "effective_bw_gbps": bw_gbps,
                "smi": _smi(),
            }
        )
        print(
            f"  N={n:>10d} | naive={row_stats['naive']['p50_ms']:.4f}ms "
            f"shfl={row_stats['warp_shuffle']['p50_ms']:.4f}ms "
            f"hier={row_stats['hierarchical']['p50_ms']:.4f}ms "
            f"({bw_gbps['hierarchical']:.1f}GB/s) "
            f"pt={row_stats['pytorch_cuda_sum']['p50_ms']:.4f}ms "
            f"({bw_gbps['pytorch_cuda_sum']:.1f}GB/s)"
        )

    # Block-size sweep for hierarchical & warp_shuffle at N=1M and N=25M
    block_sizes = [64, 128, 256, 512, 1024]
    sweep_rows: list[dict[str, Any]] = []
    for n in (1_000_000, 25_000_000):
        x_np = rng.uniform(-1.0, 1.0, size=(n,)).astype(np.float32)
        for var in ("hierarchical", "warp_shuffle"):
            for bs in block_sizes:
                vals: list[float] = []
                for _ in range(trials):
                    t = reduce_mod.reduce_benchmark_resident(
                        x_np, is_max=False, variant=var, block_size=bs, warmup=5, repeats=reps
                    )
                    vals.append(t.kernel_ms)
                st = _stats(vals)
                sweep_rows.append(
                    {
                        "n": n,
                        "variant": var,
                        "block_size": bs,
                        "stats_ms": st,
                        "effective_bw_gbps": float(n * 4) / (st["p50_ms"] * 1e-3) / 1e9,
                    }
                )
    return {"sizes": size_rows, "block_sweep": sweep_rows, "smi_after": _smi()}


def bench_gemm(torch: Any, *, trials: int) -> dict[str, Any]:
    print("=== [2/4] Benchmarking GEMM (strict FP32, TF32 OFF) ===")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ev_f: Any = torch.cuda.Event
    e0, e1 = ev_f(enable_timing=True), ev_f(enable_timing=True)
    rng = np.random.default_rng(1132)
    py_rng = random.Random(1132)  # noqa: S311

    shapes: list[tuple[int, int, int, str]] = [
        (128, 128, 128, "square"),
        (256, 256, 256, "square"),
        (512, 512, 512, "square"),
        (1024, 1024, 1024, "square"),
        (2048, 2048, 2048, "square"),
        (4096, 4096, 4096, "square"),
        (32, 1000, 512, "resnet18_fc"),
        (32, 1000, 2048, "resnet50_fc"),
        (1, 1000, 2048, "bs1_resnet50_fc"),
        (128, 512, 1024, "rect_mlp"),
    ]
    gpu_cfgs: list[tuple[str, gemm_mod.GemmVariantName, int]] = [
        ("naive", "naive", 16),
        ("tiled_8", "shared_tiled", 8),
        ("tiled_16", "shared_tiled", 16),
        ("tiled_32", "shared_tiled", 32),
        ("reg_blocked", "register_blocked", 64),
        ("cublas_pedantic_fp32", "cublas_pedantic_fp32", 16),
    ]

    rows: list[dict[str, Any]] = []
    for m, n, k, label in shapes:
        flops = 2.0 * m * n * k
        traffic_bytes = float((m * k + k * n + m * n) * 4)
        ai = flops / traffic_bytes
        a_np = rng.uniform(-1.0, 1.0, size=(m, k)).astype(np.float32)
        b_np = rng.uniform(-1.0, 1.0, size=(k, n)).astype(np.float32)
        a_cpu = torch.from_numpy(a_np)
        b_cpu = torch.from_numpy(b_np)
        a_gpu = a_cpu.cuda()
        b_gpu = b_cpu.cuda()

        # Reference output (cuBLAS pedantic FP32)
        ref_out, _ = gemm_mod.gemm_f32_cuda(a_np, b_np, variant="cublas_pedantic_fp32")
        pt_ref = (a_gpu @ b_gpu).cpu().numpy()

        # Bounded reps for large shapes
        if max(m, n, k) >= 4096:
            base_reps, base_warm, use_trials = 3, 1, min(trials, 3)
        elif max(m, n, k) >= 2048:
            base_reps, base_warm, use_trials = 5, 2, min(trials, 4)
        else:
            base_reps, base_warm, use_trials = 20, 5, trials

        all_impls = [c[0] for c in gpu_cfgs] + ["pytorch_cuda_fp32"]
        if max(m, n, k) <= 2048:
            all_impls.extend(["numpy_cpu", "pytorch_cpu"])
        # Skip only naive@4096 if >10s? Let's probe 1 call with safe timing.
        skip_naive_4096 = False
        samples: dict[str, list[float]] = {nm: [] for nm in all_impls}
        max_abs_err: dict[str, float] = {
            "pytorch_cuda_fp32": float(np.max(np.abs(pt_ref - ref_out)))
        }
        e2e_ms: dict[str, float] = {}

        for nm, var, tile in gpu_cfgs:
            if max(m, n, k) == 4096 and nm == "naive":
                # Single bounded measurement so we have real data without wasting minutes.
                _, t_once = gemm_mod.gemm_f32_benchmark_resident(
                    a_np,
                    b_np,
                    variant=var,
                    tile_size=tile,
                    warmup=1,
                    repeats=1,
                    return_output=False,
                )
                samples[nm].append(t_once.kernel_ms)
                skip_naive_4096 = True
                max_abs_err[nm] = float("nan")
                continue
            out_v, t_once = gemm_mod.gemm_f32_cuda(a_np, b_np, variant=var, tile_size=tile)
            max_abs_err[nm] = float(np.max(np.abs(out_v - ref_out)))
            e2e_ms[nm] = t_once.total_ms

        for _ in range(use_trials):
            order = list(all_impls)
            py_rng.shuffle(order)
            for nm in order:
                if nm == "naive" and skip_naive_4096:
                    continue
                if nm == "pytorch_cuda_fp32":
                    for _ in range(base_warm):
                        _ = a_gpu @ b_gpu
                    torch.cuda.synchronize()
                    e0.record()
                    for _ in range(base_reps):
                        _ = a_gpu @ b_gpu
                    e1.record()
                    e1.synchronize()
                    samples[nm].append(float(e0.elapsed_time(e1)) / float(base_reps))
                elif nm == "numpy_cpu":
                    t0 = time.perf_counter()
                    _ = a_np @ b_np
                    samples[nm].append((time.perf_counter() - t0) * 1000.0)
                elif nm == "pytorch_cpu":
                    t0 = time.perf_counter()
                    _ = a_cpu @ b_cpu
                    samples[nm].append((time.perf_counter() - t0) * 1000.0)
                else:
                    _, var, tile = next(c for c in gpu_cfgs if c[0] == nm)
                    cur_reps = 1 if (nm == "naive" and max(m, n, k) == 2048) else base_reps
                    cur_warm = 1 if (nm == "naive" and max(m, n, k) == 2048) else base_warm
                    _, t = gemm_mod.gemm_f32_benchmark_resident(
                        a_np,
                        b_np,
                        variant=var,
                        tile_size=tile,
                        warmup=cur_warm,
                        repeats=cur_reps,
                        return_output=False,
                    )
                    samples[nm].append(t.kernel_ms)

        row_stats = {nm: _stats(v) for nm, v in samples.items() if v}
        gflops = {
            nm: (flops / (st["p50_ms"] * 1e-3) / 1e9) if st["p50_ms"] > 0 else 0.0
            for nm, st in row_stats.items()
        }
        rows.append(
            {
                "m": m,
                "n": n,
                "k": k,
                "label": label,
                "flops": flops,
                "arithmetic_intensity_min": ai,
                "stats_ms": row_stats,
                "gflops": gflops,
                "max_abs_err_vs_cublas": max_abs_err,
                "e2e_ms": e2e_ms,
                "smi": _smi(),
            }
        )
        print(
            f"  {m:4d}x{n:4d}x{k:4d} ({label:15s}) | "
            f"naive={gflops.get('naive', 0):7.1f} | t16={gflops['tiled_16']:7.1f} | "
            f"reg={gflops['reg_blocked']:7.1f} | cublas={gflops['cublas_pedantic_fp32']:8.1f} | "
            f"pt={gflops['pytorch_cuda_fp32']:8.1f} GFLOP/s"
        )
    return {"shapes": rows, "smi_after": _smi()}


def bench_softmax_and_topk(torch: Any, *, trials: int, reps: int) -> dict[str, Any]:
    print("=== [3/4] Benchmarking Softmax & [4/4] Top-K / Fused Postprocessing ===")
    ev_f: Any = torch.cuda.Event
    e0, e1 = ev_f(enable_timing=True), ev_f(enable_timing=True)
    rng = np.random.default_rng(1133)
    py_rng = random.Random(1133)  # noqa: S311

    sm_variants: list[post_mod.SoftmaxVariantName] = [
        "multi_stage",
        "shared_mem",
        "warp_shuffle",
        "fused_online",
    ]
    sm_rows: list[dict[str, Any]] = []
    # Sweep across classes at B in [1, 16, 32, 64] for all 4 variants + B in [2,4,8] for C=1000
    configs: list[tuple[int, int]] = []
    for c in (10, 100, 1000, 1024, 4096, 10000):
        for b in (1, 16, 32, 64):
            configs.append((b, c))
    for b in (2, 4, 8):
        configs.append((b, 1000))
    configs = sorted(set(configs))

    for b, c in configs:
        x_np = rng.standard_normal((b, c)).astype(np.float32) * 5.0
        x_gpu = torch.from_numpy(x_np).cuda()
        ref = post_mod.softmax_cpu_f64(x_np)
        errors: dict[str, dict[str, float]] = {}
        launches: dict[str, int] = {}
        inter_bytes: dict[str, int] = {}
        for var in sm_variants:
            got, t_e2e = post_mod.softmax_cuda(x_np, variant=var, block_size=256)
            errors[var] = {
                "max_abs_err": float(np.max(np.abs(got - ref))),
                "row_sum_max_err": float(np.max(np.abs(got.sum(axis=-1) - 1.0))),
                "e2e_ms": t_e2e.total_ms,
            }
            launches[var] = t_e2e.kernel_launches
            inter_bytes[var] = t_e2e.intermediate_bytes

        impls = [*sm_variants, "pytorch_cuda"]
        samples: dict[str, list[float]] = {k: [] for k in impls}
        for _ in range(trials):
            order = list(impls)
            py_rng.shuffle(order)
            for nm in order:
                if nm == "pytorch_cuda":
                    _ = torch.softmax(x_gpu, dim=-1)
                    torch.cuda.synchronize()
                    e0.record()
                    for _ in range(reps):
                        _ = torch.softmax(x_gpu, dim=-1)
                    e1.record()
                    e1.synchronize()
                    samples[nm].append(float(e0.elapsed_time(e1)) / float(reps))
                else:
                    t = post_mod.softmax_benchmark_resident(
                        x_np,
                        variant=nm,
                        block_size=256,
                        warmup=5,
                        repeats=reps,  # type: ignore[arg-type]
                    )
                    samples[nm].append(t.kernel_ms)

        row_stats = {nm: _stats(samples[nm]) for nm in impls}
        sm_rows.append(
            {
                "batch": b,
                "classes": c,
                "stats_ms": row_stats,
                "errors": errors,
                "kernel_launches": launches,
                "intermediate_bytes": inter_bytes,
            }
        )
        if b == 32 or (c == 1000 and b in (1, 16, 64)):
            print(
                f"  Softmax B={b:2d} C={c:5d} | "
                f"ms3={row_stats['multi_stage']['p50_ms']:.4f} "
                f"shfl={row_stats['warp_shuffle']['p50_ms']:.4f} "
                f"online={row_stats['fused_online']['p50_ms']:.4f} "
                f"pt={row_stats['pytorch_cuda']['p50_ms']:.4f}ms"
            )

    # Top-K & Fused Softmax+Top-K
    tk_configs = [(b, 1000, k) for b in (1, 8, 16, 32, 64) for k in (1, 5, 10)] + [
        (32, 4096, 5),
        (32, 10000, 5),
    ]
    tk_rows: list[dict[str, Any]] = []
    for b, c, k in tk_configs:
        x_np = rng.standard_normal((b, c)).astype(np.float32) * 5.0
        x_gpu = torch.from_numpy(x_np).cuda()
        ws = post_mod.PostprocessWorkspace(b, c, max_k=max(10, k))
        ws.upload_logits(x_np)

        # Capture standalone E2E + metadata
        _, _, t_fus_e2e = post_mod.softmax_topk_fused_cuda(x_np, k, block_size=256)
        _, _, t_sep_e2e = post_mod.softmax_topk_separate_cuda(x_np, k, block_size=256)
        _, _, t_log_e2e = post_mod.topk_cuda(x_np, k, block_size=256)

        impls = ["fused_cuda", "separate_cuda", "topk_logits_only", "pytorch_softmax_topk"]
        res_samples: dict[str, list[float]] = {nm: [] for nm in impls}
        for _ in range(trials):
            order = list(impls)
            py_rng.shuffle(order)
            for nm in order:
                if nm == "fused_cuda":
                    for _ in range(3):
                        ws.run_fused_resident(b, c, k, compute_probs=True, block_size=256)
                    vals = [
                        ws.run_fused_resident(b, c, k, compute_probs=True, block_size=256).kernel_ms
                        for _ in range(min(reps, 15))
                    ]
                    res_samples[nm].append(statistics.median(vals))
                elif nm == "separate_cuda":
                    for _ in range(3):
                        ws.run_separate_resident(b, c, k, block_size=256)
                    vals = [
                        ws.run_separate_resident(b, c, k, block_size=256).kernel_ms
                        for _ in range(min(reps, 15))
                    ]
                    res_samples[nm].append(statistics.median(vals))
                elif nm == "topk_logits_only":
                    for _ in range(3):
                        ws.run_fused_resident(b, c, k, compute_probs=False, block_size=256)
                    vals = [
                        ws.run_fused_resident(
                            b, c, k, compute_probs=False, block_size=256
                        ).kernel_ms
                        for _ in range(min(reps, 15))
                    ]
                    res_samples[nm].append(statistics.median(vals))
                else:
                    _ = torch.topk(torch.softmax(x_gpu, dim=-1), k, dim=-1)
                    torch.cuda.synchronize()
                    e0.record()
                    for _ in range(min(reps, 15)):
                        _ = torch.topk(torch.softmax(x_gpu, dim=-1), k, dim=-1)
                    e1.record()
                    e1.synchronize()
                    res_samples[nm].append(float(e0.elapsed_time(e1)) / float(min(reps, 15)))

        row_stats = {nm: _stats(res_samples[nm]) for nm in impls}
        tk_rows.append(
            {
                "batch": b,
                "classes": c,
                "k": k,
                "resident_stats_ms": row_stats,
                "e2e_ms": {
                    "fused_cuda": t_fus_e2e.total_ms,
                    "separate_cuda": t_sep_e2e.total_ms,
                    "topk_logits_only": t_log_e2e.total_ms,
                },
                "launches": {
                    "fused_cuda": 1,
                    "separate_cuda": 2,
                    "topk_logits_only": 1,
                    "pytorch_softmax_topk": 2,
                },
                "intermediate_bytes": {
                    "fused_cuda": 0,
                    "separate_cuda": b * c * 4,
                    "topk_logits_only": 0,
                    "pytorch_softmax_topk": b * c * 4,
                },
                "host_output_bytes": {
                    "full_softmax_fp32": b * c * 4,
                    "topk_probs_idx": b * k * (4 + 8),
                },
            }
        )
        if b == 32 or (c == 1000 and k == 5 and b in (1, 16, 64)):
            print(
                f"  TopK B={b:2d} C={c:5d} K={k:2d} | "
                f"sep={row_stats['separate_cuda']['p50_ms']:.4f} "
                f"fus={row_stats['fused_cuda']['p50_ms']:.4f} "
                f"logits={row_stats['topk_logits_only']['p50_ms']:.4f} "
                f"pt={row_stats['pytorch_softmax_topk']['p50_ms']:.4f}ms"
            )

    return {"softmax": sm_rows, "topk_fused": tk_rows, "smi_after": _smi()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--reps", type=int, default=30)
    args = parser.parse_args()

    import torch

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    smi_pre = _smi()
    smi_warm = _warmup_gpu_clock(torch)
    print(f"Pre-warmup SMI:  {smi_pre}")
    print(f"Post-warmup SMI: {smi_warm}")

    t_start = time.perf_counter()
    payload: dict[str, Any] = {
        "phase": "11.3",
        "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "tf32_enabled": False,
        "trials": args.trials,
        "reps": args.reps,
        "smi_pre": smi_pre,
        "smi_warm": smi_warm,
        "reductions": bench_reductions(torch, trials=args.trials, reps=args.reps),
        "gemm": bench_gemm(torch, trials=args.trials),
        "postprocess": bench_softmax_and_topk(torch, trials=args.trials, reps=args.reps),
        "total_wall_s": time.perf_counter() - t_start,
        "smi_post": _smi(),
    }
    out_path = OUT_DIR / "kernels_bench.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out_path} in {payload['total_wall_s']:.1f}s | post SMI: {payload['smi_post']}")


if __name__ == "__main__":
    main()
