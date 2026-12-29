"""Phase 11.2 benchmark: 7 preprocessing implementations, transfer modes & 8 charts.

Compares:
  A. Existing InferGrid CPU preprocessing (PIL -> torchvision ToTensor+Normalize)
  B. Vectorized NumPy (uint8 NHWC -> fp32 NCHW normalized)
  C. PyTorch CPU (uint8 NHWC -> fp32 NCHW normalized)
  D. PyTorch CUDA (separate resident ops + H2D/D2H)
  E. Separate custom CUDA kernels (3 launches, 2 intermediate FP32 buffers)
  F. Fused custom CUDA kernel (1 launch, zero intermediate buffers)
  G. Fused CUDA with reusable pinned staging buffers (sync & async, GPU-resident & H2H)

Generates PNG + SVG charts directly from measured JSON data.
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
from engine.native.preprocess import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    PreprocessWorkspace,
    preprocess_cpp_ref,
    preprocess_numpy_ref,
)
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_JSON = REPO_ROOT / "benchmarks" / "results" / "phase-11-2" / "preprocess_bench.json"
DEFAULT_CHART_DIR = REPO_ROOT / "docs" / "benchmarks" / "charts" / "phase-11-2"
BATCH_SIZES = [1, 2, 4, 8, 16, 32]
IMG_H, IMG_W = 224, 224


def _stats(vals: list[float]) -> dict[str, float]:
    s = sorted(vals)
    n = len(s)
    med = statistics.median(s)
    p95 = s[min(n - 1, max(0, math.ceil(0.95 * n) - 1))]
    mean = statistics.fmean(s)
    stdev = statistics.stdev(s) if n > 1 else 0.0
    cv = (stdev / mean) if mean > 0 else 0.0
    return {
        "p50_ms": med,
        "p95_ms": p95,
        "mean_ms": mean,
        "stdev_ms": stdev,
        "cv": cv,
        "min_ms": s[0],
        "max_ms": s[-1],
    }


def _ips(batch: int, ms: float) -> float:
    return (float(batch) / (ms * 1e-3)) if ms > 0 else 0.0


def _bw_gbps(useful_bytes: int, kernel_ms: float) -> float:
    return (float(useful_bytes) / (kernel_ms * 1e-3) / 1e9) if kernel_ms > 0 else 0.0


def _bw_gibps(useful_bytes: int, kernel_ms: float) -> float:
    return (float(useful_bytes) / (kernel_ms * 1e-3) / float(1024**3)) if kernel_ms > 0 else 0.0


def _run_trial(
    *,
    batch_sizes: list[int],
    warmup: int,
    repeats: int,
    ws: PreprocessWorkspace,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    import torch
    from torchvision.transforms import v2 as tv2

    dev = torch.device("cuda:0")
    m_cpu = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    s_cpu = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
    m_gpu = m_cpu.to(dev)
    s_gpu = s_cpu.to(dev)
    tv_norm = tv2.Compose(
        [
            tv2.ToImage(),
            tv2.ToDtype(torch.float32, scale=True),
            tv2.Normalize(list(IMAGENET_MEAN), list(IMAGENET_STD)),
        ]
    )

    ev0_f: Any = torch.cuda.Event
    ev_start = ev0_f(enable_timing=True)
    ev_stop = ev0_f(enable_timing=True)

    rows: list[dict[str, Any]] = []
    for bs in batch_sizes:
        imgs = rng.integers(0, 256, size=(bs, IMG_H, IMG_W, 3), dtype=np.uint8)
        pil_imgs = [Image.fromarray(imgs[i], mode="RGB") for i in range(bs)]
        fused_bytes = bs * IMG_H * IMG_W * 3 * 5  # 1B read + 4B write
        sep_bytes = bs * IMG_H * IMG_W * 3 * 21  # u8(1)->f32(4) + f32(4)->f32(4) + f32(4)->f32(4)

        # A. Existing InferGrid torchvision CPU (PIL RGB -> ToTensor + Normalize)
        for _ in range(min(3, warmup)):
            _ = torch.stack([tv_norm(im) for im in pil_imgs])
        tv_ms: list[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            _ = torch.stack([tv_norm(im) for im in pil_imgs])
            tv_ms.append((time.perf_counter() - t0) * 1000.0)

        # B. Vectorized NumPy
        for _ in range(warmup):
            preprocess_numpy_ref(imgs)
        np_ms = [preprocess_numpy_ref(imgs)[1] for _ in range(repeats)]

        # C. Native C++17 CPU reference
        for _ in range(warmup):
            preprocess_cpp_ref(imgs)
        cpp_ms = [preprocess_cpp_ref(imgs)[1] for _ in range(repeats)]

        # D. PyTorch CPU
        t_u8_cpu = torch.from_numpy(imgs)
        for _ in range(warmup):
            _ = ((t_u8_cpu.float() / 255.0).permute(0, 3, 1, 2) - m_cpu) / s_cpu
        pt_cpu_ms: list[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            _ = ((t_u8_cpu.float() / 255.0).permute(0, 3, 1, 2) - m_cpu) / s_cpu
            pt_cpu_ms.append((time.perf_counter() - t0) * 1000.0)

        # E. PyTorch CUDA (resident kernel-only & H2D+op GPU-resident with prealloc GPU)
        t_u8_gpu = t_u8_cpu.to(dev)
        for _ in range(warmup):
            _ = ((t_u8_gpu.float() / 255.0).permute(0, 3, 1, 2) - m_gpu) / s_gpu
        torch.cuda.synchronize(dev)
        pt_k_ms: list[float] = []
        for _ in range(repeats):
            ev_start.record()
            _ = ((t_u8_gpu.float() / 255.0).permute(0, 3, 1, 2) - m_gpu) / s_gpu
            ev_stop.record()
            ev_stop.synchronize()
            pt_k_ms.append(float(ev_start.elapsed_time(ev_stop)))

        pt_h2d_ms: list[float] = []
        for _ in range(warmup):
            x = t_u8_cpu.to(dev)
            _ = ((x.float() / 255.0).permute(0, 3, 1, 2) - m_gpu) / s_gpu
        torch.cuda.synchronize(dev)
        for _ in range(repeats):
            t0 = time.perf_counter()
            x = t_u8_cpu.to(dev)
            _ = ((x.float() / 255.0).permute(0, 3, 1, 2) - m_gpu) / s_gpu
            torch.cuda.synchronize(dev)
            pt_h2d_ms.append((time.perf_counter() - t0) * 1000.0)

        # F. Separate 3-kernel custom CUDA (resident kernel-only + workspace H2H + GPU-res)
        ws.upload_uint8(imgs)
        for _ in range(warmup):
            ws.run_separate_resident(bs, IMG_H, IMG_W)
        sep_k_ms = [ws.run_separate_resident(bs, IMG_H, IMG_W).kernel_ms for _ in range(repeats)]
        for _ in range(warmup):
            ws.run_fused_resident(bs, IMG_H, IMG_W)
        fus_k_ms = [ws.run_fused_resident(bs, IMG_H, IMG_W).kernel_ms for _ in range(repeats)]

        def _measure_ws(
            *,
            fused: bool,
            pinned: bool,
            sync: bool,
            copy_to_host: bool,
            _imgs: np.ndarray[Any, Any] = imgs,
            _bs: int = bs,
        ) -> dict[str, Any]:
            fn = ws.run_fused if fused else ws.run_separate
            for _ in range(warmup):
                fn(
                    _imgs,
                    use_pinned_staging=pinned,
                    sync_transfers=sync,
                    copy_to_host=copy_to_host,
                )
            tot_list: list[float] = []
            h2d_list: list[float] = []
            k_list: list[float] = []
            d2h_list: list[float] = []
            stage_list: list[float] = []
            for _ in range(repeats):
                _, t = fn(
                    _imgs,
                    use_pinned_staging=pinned,
                    sync_transfers=sync,
                    copy_to_host=copy_to_host,
                )
                tot_list.append(t.total_ms)
                h2d_list.append(t.h2d_ms)
                k_list.append(t.kernel_ms)
                d2h_list.append(t.d2h_ms)
                stage_list.append(t.stage_ms)
            st = _stats(tot_list)
            return {
                "total": st,
                "stage": _stats(stage_list),
                "h2d": _stats(h2d_list),
                "kernel": _stats(k_list),
                "d2h": _stats(d2h_list),
                "img_per_s": _ips(_bs, st["p50_ms"]),
            }

        sep_page_res = _measure_ws(fused=False, pinned=False, sync=False, copy_to_host=False)
        fus_page_res = _measure_ws(fused=True, pinned=False, sync=False, copy_to_host=False)
        fus_pin_res = _measure_ws(fused=True, pinned=True, sync=False, copy_to_host=False)
        fus_pin_sync_res = _measure_ws(fused=True, pinned=True, sync=True, copy_to_host=False)
        fus_page_h2h = _measure_ws(fused=True, pinned=False, sync=False, copy_to_host=True)
        fus_pin_h2h = _measure_ws(fused=True, pinned=True, sync=False, copy_to_host=True)

        # Numerical parity check vs NumPy reference
        np_ref, _ = preprocess_numpy_ref(imgs)
        got_fus, _ = ws.run_fused(imgs, use_pinned_staging=True, copy_to_host=True)
        max_err = float(np.max(np.abs(got_fus - np_ref)))
        mean_err = float(np.mean(np.abs(got_fus - np_ref)))

        sep_k_st = _stats(sep_k_ms)
        fus_k_st = _stats(fus_k_ms)
        tv_st = _stats(tv_ms)
        np_st = _stats(np_ms)
        pt_cpu_st = _stats(pt_cpu_ms)
        pt_k_st = _stats(pt_k_ms)
        pt_h2d_st = _stats(pt_h2d_ms)

        rows.append(
            {
                "batch_size": bs,
                "max_abs_err": max_err,
                "mean_abs_err": mean_err,
                "fused_useful_bytes": fused_bytes,
                "sep_useful_bytes": sep_bytes,
                "torchvision_cpu": {"total": tv_st, "img_per_s": _ips(bs, tv_st["p50_ms"])},
                "numpy_cpu": {"total": np_st, "img_per_s": _ips(bs, np_st["p50_ms"])},
                "cpp_cpu": {"total": _stats(cpp_ms)},
                "pytorch_cpu": {"total": pt_cpu_st, "img_per_s": _ips(bs, pt_cpu_st["p50_ms"])},
                "pytorch_cuda_resident_k": pt_k_st,
                "pytorch_cuda_h2d_gpu": {
                    "total": pt_h2d_st,
                    "img_per_s": _ips(bs, pt_h2d_st["p50_ms"]),
                },
                "separate_resident_k": {
                    "kernel": sep_k_st,
                    "effective_bw_gbps": _bw_gbps(sep_bytes, sep_k_st["p50_ms"]),
                    "effective_bw_gibps": _bw_gibps(sep_bytes, sep_k_st["p50_ms"]),
                },
                "fused_resident_k": {
                    "kernel": fus_k_st,
                    "effective_bw_gbps": _bw_gbps(fused_bytes, fus_k_st["p50_ms"]),
                    "effective_bw_gibps": _bw_gibps(fused_bytes, fus_k_st["p50_ms"]),
                },
                "separate_page_gpu": sep_page_res,
                "fused_page_gpu": fus_page_res,
                "fused_pin_async_gpu": fus_pin_res,
                "fused_pin_sync_gpu": fus_pin_sync_res,
                "fused_page_h2h": fus_page_h2h,
                "fused_pin_h2h": fus_pin_h2h,
            }
        )
    return rows


def _save_fig(fig: Any, chart_dir: Path, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(chart_dir / f"{stem}.png", dpi=150)
    fig.savefig(chart_dir / f"{stem}.svg")
    plt.close(fig)


def generate_charts(summary: dict[str, Any], chart_dir: Path) -> list[str]:
    chart_dir.mkdir(parents=True, exist_ok=True)
    rows = summary["batches"]
    bs_labels = [str(r["batch_size"]) for r in rows]
    xs = np.arange(len(rows))
    saved: list[str] = []
    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.3})

    # 1. Batch scaling latency (all CPU + GPU-resident implementations)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(
        bs_labels,
        [r["torchvision_cpu"]["total"]["p50_ms"] for r in rows],
        "-o",
        label="Torchvision CPU (A)",
    )
    ax.plot(
        bs_labels, [r["numpy_cpu"]["total"]["p50_ms"] for r in rows], "-s", label="NumPy CPU (B)"
    )
    ax.plot(
        bs_labels,
        [r["pytorch_cpu"]["total"]["p50_ms"] for r in rows],
        "-^",
        label="PyTorch CPU (C)",
    )
    ax.plot(
        bs_labels,
        [r["pytorch_cuda_h2d_gpu"]["total"]["p50_ms"] for r in rows],
        "-d",
        label="PyTorch CUDA H2D->GPU (D)",
    )
    ax.plot(
        bs_labels,
        [r["separate_page_gpu"]["total"]["p50_ms"] for r in rows],
        "--v",
        label="Separate CUDA H2D->GPU (E)",
    )
    ax.plot(
        bs_labels,
        [r["fused_pin_async_gpu"]["total"]["p50_ms"] for r in rows],
        "-*",
        linewidth=2.2,
        markersize=8,
        label="Fused CUDA Pinned Async (G)",
    )
    ax.set_yscale("log")
    ax.set_xlabel("Batch Size (224x224 RGB)")
    ax.set_ylabel("Median Latency (ms, log scale)")
    ax.set_title("Preprocessing Latency vs Batch Size (RTX 4060 sm_89)")
    ax.legend(fontsize=8)
    _save_fig(fig, chart_dir, "01_preprocess_latency_vs_batch")
    saved.append("01_preprocess_latency_vs_batch")

    # 2. Throughput (images/sec)
    fig, ax = plt.subplots(figsize=(9, 5))
    w = 0.19
    ax.bar(
        xs - 1.5 * w, [r["torchvision_cpu"]["img_per_s"] for r in rows], w, label="Torchvision CPU"
    )
    ax.bar(xs - 0.5 * w, [r["numpy_cpu"]["img_per_s"] for r in rows], w, label="NumPy CPU")
    ax.bar(
        xs + 0.5 * w,
        [r["pytorch_cuda_h2d_gpu"]["img_per_s"] for r in rows],
        w,
        label="PyTorch CUDA H2D->GPU",
    )
    ax.bar(
        xs + 1.5 * w,
        [r["fused_pin_async_gpu"]["img_per_s"] for r in rows],
        w,
        label="Fused CUDA Pinned->GPU",
    )
    ax.set_yscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels(bs_labels)
    ax.set_xlabel("Batch Size")
    ax.set_ylabel("Throughput (images/s, log scale)")
    ax.set_title("Preprocessing Throughput Comparison (Images/sec)")
    ax.legend(fontsize=8)
    _save_fig(fig, chart_dir, "02_preprocess_throughput")
    saved.append("02_preprocess_throughput")

    # 3. Speedup vs Torchvision CPU and vs NumPy
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    w = 0.26
    ax.bar(
        xs - w,
        [
            r["torchvision_cpu"]["total"]["p50_ms"] / r["fused_pin_async_gpu"]["total"]["p50_ms"]
            for r in rows
        ],
        w,
        label="vs Torchvision CPU (GPU-res)",
    )
    ax.bar(
        xs,
        [
            r["numpy_cpu"]["total"]["p50_ms"] / r["fused_pin_async_gpu"]["total"]["p50_ms"]
            for r in rows
        ],
        w,
        label="vs NumPy CPU (GPU-res)",
    )
    ax.bar(
        xs + w,
        [r["numpy_cpu"]["total"]["p50_ms"] / r["fused_pin_h2h"]["total"]["p50_ms"] for r in rows],
        w,
        label="vs NumPy CPU (Host-to-Host)",
    )
    ax.axhline(1.0, color="crimson", linestyle="--", linewidth=1.2, label="1.0x Parity")
    ax.set_xticks(xs)
    ax.set_xticklabels(bs_labels)
    ax.set_xlabel("Batch Size")
    ax.set_ylabel("Speedup (>1x = Fused CUDA faster)")
    ax.set_title("Fused CUDA Preprocessing Speedup (GPU-Resident vs Host-to-Host)")
    ax.legend(fontsize=8)
    _save_fig(fig, chart_dir, "03_fused_speedup")
    saved.append("03_fused_speedup")

    # 4. Kernel fusion: Separate 3-kernel vs Fused 1-kernel vs PyTorch CUDA resident
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    w = 0.26
    ax.bar(
        xs - w,
        [r["pytorch_cuda_resident_k"]["p50_ms"] for r in rows],
        w,
        label="PyTorch CUDA (resident ops)",
    )
    ax.bar(
        xs,
        [r["separate_resident_k"]["kernel"]["p50_ms"] for r in rows],
        w,
        label="Separate 3 CUDA Kernels",
    )
    ax.bar(
        xs + w,
        [r["fused_resident_k"]["kernel"]["p50_ms"] for r in rows],
        w,
        label="Fused 1 CUDA Kernel",
    )
    ax.set_xticks(xs)
    ax.set_xticklabels(bs_labels)
    ax.set_xlabel("Batch Size")
    ax.set_ylabel("Resident Kernel Time (ms, CUDA Events)")
    ax.set_title("Kernel Fusion Impact (Zero Intermediate FP32 Buffers)")
    ax.legend(fontsize=8)
    _save_fig(fig, chart_dir, "04_kernel_fusion_impact")
    saved.append("04_kernel_fusion_impact")

    # 5. Transfer mode breakdown (Pageable vs Pinned Async vs Pinned Sync, GPU-res)
    fig, ax = plt.subplots(figsize=(9, 5))
    w = 0.25
    ax.bar(
        xs - w,
        [r["fused_page_gpu"]["total"]["p50_ms"] for r in rows],
        w,
        label="Pageable Async (GPU-res)",
    )
    ax.bar(
        xs,
        [r["fused_pin_async_gpu"]["total"]["p50_ms"] for r in rows],
        w,
        label="Pinned Staging Async (GPU-res)",
    )
    ax.bar(
        xs + w,
        [r["fused_pin_sync_gpu"]["total"]["p50_ms"] for r in rows],
        w,
        label="Pinned Staging Sync (GPU-res)",
    )
    ax.set_xticks(xs)
    ax.set_xticklabels(bs_labels)
    ax.set_xlabel("Batch Size")
    ax.set_ylabel("Total Latency (ms, incl. staging)")
    ax.set_title("Host Memory Transfer Modes (Pageable vs Pinned Sync/Async)")
    ax.legend(fontsize=8)
    _save_fig(fig, chart_dir, "05_transfer_overhead_modes")
    saved.append("05_transfer_overhead_modes")

    # 6. Stage breakdown for Fused Pinned Async GPU-Resident (stage + H2D + kernel)
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    st = np.array([r["fused_pin_async_gpu"]["stage"]["p50_ms"] for r in rows])
    h2d = np.array([r["fused_pin_async_gpu"]["h2d"]["p50_ms"] for r in rows])
    kern = np.array([r["fused_pin_async_gpu"]["kernel"]["p50_ms"] for r in rows])
    ax.bar(xs, st, label="Host Staging (memcpy -> pinned)")
    ax.bar(xs, h2d, bottom=st, label="H2D Transfer (UINT8 4x smaller)")
    ax.bar(xs, kern, bottom=st + h2d, label="Fused CUDA Kernel")
    ax.set_xticks(xs)
    ax.set_xticklabels(bs_labels)
    ax.set_xlabel("Batch Size")
    ax.set_ylabel("Median Stage Time (ms)")
    ax.set_title("Fused CUDA Pinned Async Stage Breakdown (GPU-Resident)")
    ax.legend(fontsize=8)
    _save_fig(fig, chart_dir, "06_stage_breakdown")
    saved.append("06_stage_breakdown")

    return saved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark Phase 11.2 CUDA image preprocessing")
    parser.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    parser.add_argument("--chart-dir", default=str(DEFAULT_CHART_DIR))
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--trials", type=int, default=5)
    args = parser.parse_args(argv)

    status = get_native_extension_status()
    if not status.available:
        raise SystemExit(f"Native extension unavailable: {status.reason}")

    import torch

    max_elems = max(BATCH_SIZES) * IMG_H * IMG_W * 3
    ws = PreprocessWorkspace(max_elems, device_index=0, allocate_pinned_host=True)
    rng = np.random.default_rng(1120)

    # Run independent trials and aggregate headline median-of-medians + trial spread.
    all_trials: list[list[dict[str, Any]]] = []
    for t_idx in range(args.trials):
        print(f"--- Trial {t_idx + 1}/{args.trials} ---")
        all_trials.append(
            _run_trial(
                batch_sizes=BATCH_SIZES,
                warmup=args.warmup,
                repeats=args.repeats,
                ws=ws,
                rng=rng,
            )
        )

    # Aggregate representative trial (median trial per batch based on fused_pin_async_gpu p50)
    merged: list[dict[str, Any]] = []
    for bi, bs in enumerate(BATCH_SIZES):
        candidates = [tr[bi] for tr in all_trials]
        candidates.sort(key=lambda r: float(r["fused_pin_async_gpu"]["total"]["p50_ms"]))
        rep = dict(candidates[len(candidates) // 2])
        rep["trial_p50_spread_ms"] = {
            "fused_pin_async_gpu": _stats(
                [float(c["fused_pin_async_gpu"]["total"]["p50_ms"]) for c in candidates]
            ),
            "fused_resident_k": _stats(
                [float(c["fused_resident_k"]["kernel"]["p50_ms"]) for c in candidates]
            ),
            "torchvision_cpu": _stats(
                [float(c["torchvision_cpu"]["total"]["p50_ms"]) for c in candidates]
            ),
        }
        merged.append(rep)
        fus_k_p50 = rep["fused_resident_k"]["kernel"]["p50_ms"]
        fus_bw = rep["fused_resident_k"]["effective_bw_gbps"]
        print(
            f"BS={bs:2d} | tv_cpu={rep['torchvision_cpu']['total']['p50_ms']:.3f}ms | "
            f"np={rep['numpy_cpu']['total']['p50_ms']:.3f}ms | "
            f"pt_k={rep['pytorch_cuda_resident_k']['p50_ms']:.3f}ms | "
            f"sep_k={rep['separate_resident_k']['kernel']['p50_ms']:.3f}ms | "
            f"fus_k={fus_k_p50:.3f}ms ({fus_bw:.1f}GB/s) | "
            f"fus_pin={rep['fused_pin_async_gpu']['total']['p50_ms']:.3f}ms | "
            f"err={rep['max_abs_err']:.2e}"
        )

    props = torch.cuda.get_device_properties(0)
    summary = {
        "metadata": {
            "gpu_name": props.name,
            "compute_capability": f"{props.major}.{props.minor}",
            "vram_mib": round(props.total_memory / (1024.0 * 1024.0), 1),
            "torch_version": torch.__version__,
            "native_build_info": status.build_info,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "trials": args.trials,
            "peak_torch_alloc_mib": round(torch.cuda.max_memory_allocated() / (1024.0**2), 2),
        },
        "batches": merged,
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    charts = generate_charts(summary, Path(args.chart_dir))
    print(f"Wrote {out_path} and {len(charts)} chart pairs in {args.chart_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
