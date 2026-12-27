"""Phase 11.1 vector_add benchmark and PNG/SVG chart generator.

Measures actual hardware execution across NumPy, native C++17 CPU, custom CUDA
(one-shot alloc+H2D+kernel+D2H+free, reusable-buffer H2D+kernel+D2H, and
kernel-only via CUDA events), and PyTorch CUDA (kernel-only and H2D+kernel+D2H).

Never fabricates numbers or compares GPU kernel-only times directly to complete
CPU pipelines without explicit labels.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from engine.native.availability import get_native_extension_status
from engine.native.vector_add import (
    VectorAddWorkspace,
    vector_add_cpu,
    vector_add_cuda,
    vector_add_numpy,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_JSON = REPO_ROOT / "benchmarks" / "results" / "phase-11" / "vector_add_bench.json"
DEFAULT_CHART_DIR = REPO_ROOT / "docs" / "benchmarks" / "charts" / "phase-11"

DEFAULT_LENGTHS = [1_000, 10_000, 100_000, 1_000_000, 5_000_000, 10_000_000, 25_000_000]
DEFAULT_BLOCK_SIZES = [64, 128, 256, 512, 1024]


def _stats(values: list[float]) -> dict[str, float]:
    s = sorted(values)
    n = len(s)
    med = statistics.median(s)
    p95_idx = min(n - 1, max(0, math.ceil(0.95 * n) - 1))
    mean = statistics.fmean(s)
    stdev = statistics.stdev(s) if n > 1 else 0.0
    cv = (stdev / mean) if mean > 0 else 0.0
    return {
        "median_ms": med,
        "p95_ms": s[p95_idx],
        "mean_ms": mean,
        "min_ms": s[0],
        "max_ms": s[-1],
        "stdev_ms": stdev,
        "cv": cv,
        "samples": float(n),
    }


def _bw_gbps(n: int, kernel_ms: float) -> float:
    return (3.0 * float(n) * 4.0) / (kernel_ms * 1e-3) / 1e9 if kernel_ms > 0 else 0.0


def _bw_gibps(n: int, kernel_ms: float) -> float:
    return (3.0 * float(n) * 4.0) / (kernel_ms * 1e-3) / float(1024**3) if kernel_ms > 0 else 0.0


def _label_n(n: int) -> str:
    if n >= 1_000_000:
        val = n / 1_000_000
        return f"{int(val)}M" if val.is_integer() else f"{val:.1f}M"
    if n >= 1_000:
        val = n / 1_000
        return f"{int(val)}K" if val.is_integer() else f"{val:.1f}K"
    return str(n)


def _repeats_for(n: int, base_repeats: int) -> int:
    if n >= 25_000_000:
        return max(7, base_repeats // 2)
    return base_repeats


def _bench_pytorch_cuda(
    a_np: np.ndarray[Any, Any],
    b_np: np.ndarray[Any, Any],
    *,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    import torch

    dev = torch.device("cuda:0")
    a_dev = torch.from_numpy(a_np).to(dev)
    b_dev = torch.from_numpy(b_np).to(dev)
    out_dev = torch.empty_like(a_dev)
    ev_factory: Any = torch.cuda.Event
    ev_start = ev_factory(enable_timing=True)
    ev_stop = ev_factory(enable_timing=True)

    for _ in range(warmup):
        torch.add(a_dev, b_dev, out=out_dev)
    torch.cuda.synchronize(dev)

    kernel_ms_list: list[float] = []
    for _ in range(repeats):
        ev_start.record()
        torch.add(a_dev, b_dev, out=out_dev)
        ev_stop.record()
        ev_stop.synchronize()
        kernel_ms_list.append(float(ev_start.elapsed_time(ev_stop)))

    # Apples-to-apples reusable PyTorch E2E: pre-allocated GPU + CPU buffers
    # (no fresh 100 MB CPU tensor allocation / OS page-faulting inside the timed loop).
    out_np = np.empty_like(a_np)
    a_cpu_t = torch.from_numpy(a_np)
    b_cpu_t = torch.from_numpy(b_np)
    c_cpu_t = torch.from_numpy(out_np)
    for _ in range(warmup):
        a_dev.copy_(a_cpu_t)
        b_dev.copy_(b_cpu_t)
        torch.add(a_dev, b_dev, out=out_dev)
        c_cpu_t.copy_(out_dev)
    torch.cuda.synchronize(dev)
    e2e_ws_ms_list: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        a_dev.copy_(a_cpu_t)
        b_dev.copy_(b_cpu_t)
        torch.add(a_dev, b_dev, out=out_dev)
        c_cpu_t.copy_(out_dev)
        torch.cuda.synchronize(dev)
        e2e_ws_ms_list.append((time.perf_counter() - t0) * 1000.0)

    # Allocating E2E (explicitly includes fresh CPU+GPU tensor allocation each call)
    e2e_alloc_ms_list: list[float] = []
    for _ in range(warmup):
        ag = torch.from_numpy(a_np).to(dev)
        bg = torch.from_numpy(b_np).to(dev)
        _ = (ag + bg).cpu().numpy()
    torch.cuda.synchronize(dev)
    for _ in range(repeats):
        t0 = time.perf_counter()
        ag = torch.from_numpy(a_np).to(dev)
        bg = torch.from_numpy(b_np).to(dev)
        _ = (ag + bg).cpu().numpy()
        torch.cuda.synchronize(dev)
        e2e_alloc_ms_list.append((time.perf_counter() - t0) * 1000.0)

    k_stats = _stats(kernel_ms_list)
    return {
        "kernel_only": k_stats,
        "e2e_workspace_prealloc": _stats(e2e_ws_ms_list),
        "e2e_alloc_fresh_out": _stats(e2e_alloc_ms_list),
        "effective_bw_gbps": _bw_gbps(len(a_np), k_stats["median_ms"]),
        "effective_bw_gibps": _bw_gibps(len(a_np), k_stats["median_ms"]),
    }


def run_benchmark(
    *,
    lengths: list[int],
    block_sizes: list[int],
    warmup: int,
    repeats: int,
    default_block_size: int = 256,
) -> dict[str, Any]:
    status = get_native_extension_status()
    if not status.available:
        raise SystemExit(f"Native extension unavailable: {status.reason}")

    import torch

    rng = np.random.default_rng(1101)
    max_n = max(lengths)
    ws = VectorAddWorkspace(max_n, device_index=0)
    props = torch.cuda.get_device_properties(0)

    results_by_length: list[dict[str, Any]] = []
    for n in lengths:
        reps = _repeats_for(n, repeats)
        a = rng.standard_normal(n, dtype=np.float32)
        b = rng.standard_normal(n, dtype=np.float32)

        # 1. NumPy CPU reference
        for _ in range(warmup):
            vector_add_numpy(a, b)
        np_ms = [vector_add_numpy(a, b)[1] for _ in range(reps)]

        # 2. Native C++17 CPU
        for _ in range(warmup):
            vector_add_cpu(a, b)
        cpp_ms = [vector_add_cpu(a, b)[1] for _ in range(reps)]

        # 3. Custom CUDA one-shot (alloc + H2D + kernel + D2H + free)
        for _ in range(min(3, warmup)):
            vector_add_cuda(a, b, block_size=default_block_size)
        oneshot_alloc: list[float] = []
        oneshot_h2d: list[float] = []
        oneshot_k: list[float] = []
        oneshot_d2h: list[float] = []
        oneshot_free: list[float] = []
        oneshot_tot: list[float] = []
        oneshot_py: list[float] = []
        for _ in range(reps):
            _, t = vector_add_cuda(a, b, block_size=default_block_size)
            oneshot_alloc.append(t.alloc_ms)
            oneshot_h2d.append(t.h2d_ms)
            oneshot_k.append(t.kernel_ms)
            oneshot_d2h.append(t.d2h_ms)
            oneshot_free.append(t.free_ms)
            oneshot_tot.append(t.total_ms)
            oneshot_py.append(t.python_total_ms)

        # 4. Custom CUDA reusable workspace (H2D + kernel + D2H, no alloc/free)
        for _ in range(warmup):
            ws.run_from_host(a, b, block_size=default_block_size)
        ws_h2d: list[float] = []
        ws_k: list[float] = []
        ws_d2h: list[float] = []
        ws_tot: list[float] = []
        ws_py: list[float] = []
        for _ in range(reps):
            _, t = ws.run_from_host(a, b, block_size=default_block_size)
            ws_h2d.append(t.h2d_ms)
            ws_k.append(t.kernel_ms)
            ws_d2h.append(t.d2h_ms)
            ws_tot.append(t.total_ms)
            ws_py.append(t.python_total_ms)

        # 5. Custom CUDA kernel-only (resident buffers, CUDA event timing)
        ws.upload_inputs(a, b)
        for _ in range(warmup):
            ws.run_kernel_only(n, block_size=default_block_size)
        ko_k: list[float] = []
        ko_py: list[float] = []
        for _ in range(reps):
            t = ws.run_kernel_only(n, block_size=default_block_size)
            ko_k.append(t.kernel_ms)
            ko_py.append(t.python_total_ms)

        # Correctness sanity check
        np_ref, _ = vector_add_numpy(a, b)
        gpu_out = ws.download_output(n)
        max_abs_err = float(np.max(np.abs(gpu_out - np_ref)))

        # 6. PyTorch CUDA comparison
        pt_data = _bench_pytorch_cuda(a, b, warmup=warmup, repeats=reps)

        ko_stats = _stats(ko_k)
        os_tot_stats = _stats(oneshot_tot)
        os_py_stats = _stats(oneshot_py)
        ws_tot_stats = _stats(ws_tot)
        ws_py_stats = _stats(ws_py)

        np_stats = _stats(np_ms)
        cpp_stats = _stats(cpp_ms)
        bw_gbps = _bw_gbps(n, ko_stats["median_ms"])
        entry = {
            "n": n,
            "label": _label_n(n),
            "bytes_useful_3n4": 12 * n,
            "repeats": reps,
            "block_size": default_block_size,
            "max_abs_err_vs_numpy": max_abs_err,
            "numpy_cpu": np_stats,
            "cpp_cpu": cpp_stats,
            "cuda_oneshot": {
                "alloc": _stats(oneshot_alloc),
                "h2d": _stats(oneshot_h2d),
                "kernel": _stats(oneshot_k),
                "d2h": _stats(oneshot_d2h),
                "free": _stats(oneshot_free),
                "total_cpp": os_tot_stats,
                "total_python": os_py_stats,
                "binding_overhead_ms": max(
                    0.0, os_py_stats["median_ms"] - os_tot_stats["median_ms"]
                ),
            },
            "cuda_workspace": {
                "h2d": _stats(ws_h2d),
                "kernel": _stats(ws_k),
                "d2h": _stats(ws_d2h),
                "total_cpp": ws_tot_stats,
                "total_python": ws_py_stats,
                "binding_overhead_ms": max(
                    0.0, ws_py_stats["median_ms"] - ws_tot_stats["median_ms"]
                ),
            },
            "cuda_kernel_only": {
                "kernel": ko_stats,
                "python_total": _stats(ko_py),
                "effective_bw_gbps": bw_gbps,
                "effective_bw_gibps": _bw_gibps(n, ko_stats["median_ms"]),
            },
            "pytorch_cuda": pt_data,
        }
        results_by_length.append(entry)
        print(
            f"n={entry['label']:>4} | np={np_stats['median_ms']:.4f}ms | "
            f"cpp={cpp_stats['median_ms']:.4f}ms | "
            f"oneshot={os_tot_stats['median_ms']:.4f}ms | "
            f"ws={ws_tot_stats['median_ms']:.4f}ms | "
            f"k={ko_stats['median_ms']:.4f}ms ({bw_gbps:.1f} GB/s) | "
            f"pt_k={pt_data['kernel_only']['median_ms']:.4f}ms | err={max_abs_err:.2e}"
        )

    # Block-size sweep on 1M, 10M, and 25M (where available)
    sweep_lengths = [n for n in (1_000_000, 10_000_000, 25_000_000) if n in lengths]
    if not sweep_lengths:
        sweep_lengths = [lengths[-1]]
    block_sweep: list[dict[str, Any]] = []
    for n in sweep_lengths:
        reps = _repeats_for(n, repeats)
        a = rng.standard_normal(n, dtype=np.float32)
        b = rng.standard_normal(n, dtype=np.float32)
        ws.upload_inputs(a, b)
        row_items: list[dict[str, Any]] = []
        for bs in block_sizes:
            for _ in range(warmup):
                ws.run_kernel_only(n, block_size=bs)
            ms_list = [ws.run_kernel_only(n, block_size=bs).kernel_ms for _ in range(reps)]
            st = _stats(ms_list)
            row_items.append(
                {
                    "block_size": bs,
                    "kernel": st,
                    "effective_bw_gbps": _bw_gbps(n, st["median_ms"]),
                    "effective_bw_gibps": _bw_gibps(n, st["median_ms"]),
                }
            )
        block_sweep.append({"n": n, "label": _label_n(n), "items": row_items})

    # Determine approximate CPU/GPU crossover sizes
    crossover_ws_vs_cpp = next(
        (
            r["label"]
            for r in results_by_length
            if r["cuda_workspace"]["total_cpp"]["median_ms"] < r["cpp_cpu"]["median_ms"]
        ),
        None,
    )
    crossover_oneshot_vs_cpp = next(
        (
            r["label"]
            for r in results_by_length
            if r["cuda_oneshot"]["total_cpp"]["median_ms"] < r["cpp_cpu"]["median_ms"]
        ),
        None,
    )
    crossover_ws_vs_np = next(
        (
            r["label"]
            for r in results_by_length
            if r["cuda_workspace"]["total_cpp"]["median_ms"] < r["numpy_cpu"]["median_ms"]
        ),
        None,
    )

    return {
        "metadata": {
            "gpu_name": props.name,
            "compute_capability": f"{props.major}.{props.minor}",
            "vram_mib": round(props.total_memory / (1024.0 * 1024.0), 1),
            "torch_version": torch.__version__,
            "native_build_info": status.build_info,
            "warmup": warmup,
            "repeats": repeats,
            "default_block_size": default_block_size,
            "crossover_workspace_vs_cpp": crossover_ws_vs_cpp,
            "crossover_oneshot_vs_cpp": crossover_oneshot_vs_cpp,
            "crossover_workspace_vs_numpy": crossover_ws_vs_np,
        },
        "lengths": results_by_length,
        "block_sweep": block_sweep,
    }


def _save_fig(fig: Any, chart_dir: Path, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(chart_dir / f"{stem}.png", dpi=150)
    fig.savefig(chart_dir / f"{stem}.svg")
    plt.close(fig)


def generate_charts(data: dict[str, Any], chart_dir: Path) -> list[str]:
    chart_dir.mkdir(parents=True, exist_ok=True)
    rows = data["lengths"]
    labels = [r["label"] for r in rows]
    xs = np.arange(len(rows))
    saved: list[str] = []

    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

    # 1. Vector length vs execution latency (log-log scale)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ns = [r["n"] for r in rows]
    ax.loglog(ns, [r["numpy_cpu"]["median_ms"] for r in rows], "-o", label="NumPy CPU")
    ax.loglog(ns, [r["cpp_cpu"]["median_ms"] for r in rows], "-s", label="C++17 CPU")
    ax.loglog(
        ns,
        [r["cuda_oneshot"]["total_cpp"]["median_ms"] for r in rows],
        "-^",
        label="CUDA One-Shot (alloc+H2D+k+D2H+free)",
    )
    ax.loglog(
        ns,
        [r["cuda_workspace"]["total_cpp"]["median_ms"] for r in rows],
        "-v",
        label="CUDA Workspace (H2D+k+D2H)",
    )
    ax.loglog(
        ns,
        [r["cuda_kernel_only"]["kernel"]["median_ms"] for r in rows],
        "--o",
        label="CUDA Kernel Only (resident)",
    )
    ax.loglog(
        ns,
        [r["pytorch_cuda"]["kernel_only"]["median_ms"] for r in rows],
        ":d",
        label="PyTorch CUDA Kernel Only",
    )
    ax.loglog(
        ns,
        [r["pytorch_cuda"]["e2e_workspace_prealloc"]["median_ms"] for r in rows],
        ":s",
        label="PyTorch CUDA Workspace (prealloc CPU+GPU)",
    )
    ax.set_xlabel("Vector length N (FP32 elements)")
    ax.set_ylabel("Median latency (ms)")
    ax.set_title("Vector Length vs Execution Latency (RTX 4060 Laptop, sm_89)")
    ax.legend(fontsize=8)
    _save_fig(fig, chart_dir, "01_vector_length_vs_latency")
    saved.append("01_vector_length_vs_latency")

    # 2. CPU vs CUDA speedup (apples-to-apples E2E + clearly labeled kernel-only)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    sp_ws_cpp = [
        r["cpp_cpu"]["median_ms"] / r["cuda_workspace"]["total_cpp"]["median_ms"] for r in rows
    ]
    sp_os_cpp = [
        r["cpp_cpu"]["median_ms"] / r["cuda_oneshot"]["total_cpp"]["median_ms"] for r in rows
    ]
    sp_ws_np = [
        r["numpy_cpu"]["median_ms"] / r["cuda_workspace"]["total_cpp"]["median_ms"] for r in rows
    ]
    w = 0.27
    ax.bar(xs - w, sp_os_cpp, w, label="C++ CPU / CUDA One-Shot (E2E)")
    ax.bar(xs, sp_ws_cpp, w, label="C++ CPU / CUDA Workspace (H2D+k+D2H)")
    ax.bar(xs + w, sp_ws_np, w, label="NumPy / CUDA Workspace (H2D+k+D2H)")
    ax.axhline(1.0, color="crimson", linestyle="--", linewidth=1.2, label="1.0x Parity")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Vector length N")
    ax.set_ylabel("Speedup (>1x = GPU faster)")
    ax.set_title("Host-to-Host CPU vs CUDA Speedup (Includes PCIe Transfers)")
    ax.legend(fontsize=8)
    _save_fig(fig, chart_dir, "02_cpu_vs_cuda_speedup")
    saved.append("02_cpu_vs_cuda_speedup")

    # 3. Block size vs kernel execution time
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for grp in data["block_sweep"]:
        bs_vals = [str(it["block_size"]) for it in grp["items"]]
        k_vals = [it["kernel"]["median_ms"] for it in grp["items"]]
        ax.plot(bs_vals, k_vals, "-o", label=f"N={grp['label']}")
    ax.set_xlabel("CUDA threads per block (blockDim.x)")
    ax.set_ylabel("Median kernel time (ms)")
    ax.set_title("Block Size Sweep — Kernel-Only Latency (CUDA Events)")
    ax.legend()
    _save_fig(fig, chart_dir, "03_block_size_vs_kernel_time")
    saved.append("03_block_size_vs_kernel_time")

    # 4. Effective memory bandwidth (GB/s decimal & GiB/s reference)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    bw_custom = [r["cuda_kernel_only"]["effective_bw_gbps"] for r in rows]
    bw_pt = [r["pytorch_cuda"]["effective_bw_gbps"] for r in rows]
    bw_custom_gi = [r["cuda_kernel_only"]["effective_bw_gibps"] for r in rows]
    w = 0.28
    ax.bar(xs - w, bw_custom, w, label="Custom CUDA (GB/s, 10⁹ B/s)")
    ax.bar(xs, bw_pt, w, label="PyTorch CUDA (GB/s, 10⁹ B/s)")
    ax.bar(xs + w, bw_custom_gi, w, label="Custom CUDA (GiB/s, 2³⁰ B/s)")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Vector length N")
    ax.set_ylabel("Effective Bandwidth")
    ax.set_title("Effective Kernel BW (L2-Cache Regime <=1M vs DRAM >=10M)")
    ax.legend(fontsize=8)
    _save_fig(fig, chart_dir, "04_effective_memory_bandwidth")
    saved.append("04_effective_memory_bandwidth")

    # 5. H2D / Kernel / D2H breakdown (workspace reusable buffer)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    h2d = np.array([r["cuda_workspace"]["h2d"]["median_ms"] for r in rows])
    kern = np.array([r["cuda_workspace"]["kernel"]["median_ms"] for r in rows])
    d2h = np.array([r["cuda_workspace"]["d2h"]["median_ms"] for r in rows])
    ax.bar(xs, h2d, label="H2D Transfer")
    ax.bar(xs, kern, bottom=h2d, label="Kernel Execution")
    ax.bar(xs, d2h, bottom=h2d + kern, label="D2H Transfer")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Vector length N")
    ax.set_ylabel("Median stage time (ms)")
    ax.set_title("CUDA Event Stage Breakdown (Reusable Workspace)")
    ax.legend()
    _save_fig(fig, chart_dir, "05_h2d_kernel_d2h_breakdown")
    saved.append("05_h2d_kernel_d2h_breakdown")

    # 6. Allocation vs reusable buffers
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    os_tot = [r["cuda_oneshot"]["total_cpp"]["median_ms"] for r in rows]
    ws_tot = [r["cuda_workspace"]["total_cpp"]["median_ms"] for r in rows]
    alloc_t = [r["cuda_oneshot"]["alloc"]["median_ms"] for r in rows]
    free_t = [r["cuda_oneshot"]["free"]["median_ms"] for r in rows]
    w = 0.22
    ax.bar(xs - 1.5 * w, os_tot, w, label="One-Shot Total")
    ax.bar(xs - 0.5 * w, ws_tot, w, label="Workspace Total")
    ax.bar(xs + 0.5 * w, alloc_t, w, label="cudaMalloc + Setup")
    ax.bar(xs + 1.5 * w, free_t, w, label="cudaFree")
    ax.set_yscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Vector length N")
    ax.set_ylabel("Median time (ms, log scale)")
    ax.set_title("One-Shot Allocation Overhead vs Reusable CUDA Buffers")
    ax.legend(fontsize=8)
    _save_fig(fig, chart_dir, "06_alloc_vs_reusable_buffers")
    saved.append("06_alloc_vs_reusable_buffers")

    # 7. Kernel-only vs end-to-end latency (including PyTorch apples-to-apples workspace)
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    ko_ms = [r["cuda_kernel_only"]["kernel"]["median_ms"] for r in rows]
    ws_cpp_ms = [r["cuda_workspace"]["total_cpp"]["median_ms"] for r in rows]
    pt_ws_ms = [r["pytorch_cuda"]["e2e_workspace_prealloc"]["median_ms"] for r in rows]
    pt_alloc_ms = [r["pytorch_cuda"]["e2e_alloc_fresh_out"]["median_ms"] for r in rows]
    w = 0.2
    ax.bar(xs - 1.5 * w, ko_ms, w, label="Custom Kernel-Only (CUDA Event)")
    ax.bar(xs - 0.5 * w, ws_cpp_ms, w, label="Custom Workspace E2E (H2D+k+D2H)")
    ax.bar(xs + 0.5 * w, pt_ws_ms, w, label="PyTorch Workspace E2E (prealloc)")
    ax.bar(xs + 1.5 * w, pt_alloc_ms, w, label="PyTorch E2E (fresh CPU+GPU alloc)")
    ax.set_yscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Vector length N")
    ax.set_ylabel("Median latency (ms, log scale)")
    ax.set_title("Kernel-Only vs E2E Latency (Apples-to-Apples Workspace vs Fresh Alloc)")
    ax.legend(fontsize=8)
    _save_fig(fig, chart_dir, "07_kernel_vs_e2e_latency")
    saved.append("07_kernel_vs_e2e_latency")

    return saved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark Phase 11.1 vector_add CUDA kernel")
    parser.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    parser.add_argument("--chart-dir", default=str(DEFAULT_CHART_DIR))
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--block-size", type=int, default=256)
    args = parser.parse_args(argv)

    data = run_benchmark(
        lengths=DEFAULT_LENGTHS,
        block_sizes=DEFAULT_BLOCK_SIZES,
        warmup=args.warmup,
        repeats=args.repeats,
        default_block_size=args.block_size,
    )
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    charts = generate_charts(data, Path(args.chart_dir))
    print(f"Wrote {out_path} and {len(charts)} chart pairs (PNG+SVG) in {args.chart_dir}")
    print("Crossovers:", {k: v for k, v in data["metadata"].items() if "crossover" in k})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
