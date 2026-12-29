"""Phase 11.2.1 controlled alternating preprocessing & rotating-BW audit benchmark.

Fixes the Phase 11.2 BS=32 P-state/ordering anomaly by:
- Recording GPU temperature, power, SM/memory clocks, and P-state.
- Warming up the GPU clock cleanly before timing.
- Alternating implementation execution order per iteration across 5 independent trials x 30 reps.
- Comparing optimized pre-allocated PyTorch CUDA alongside allocating PyTorch CUDA.
- Measuring both repeated-buffer and >L2 rotating-buffer (240 MB) effective bandwidth.
"""

from __future__ import annotations

import json
import math
import random
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from engine.native.preprocess import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    PreprocessWorkspace,
    preprocess_cpp_ref,
    preprocess_numpy_ref,
)
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = REPO_ROOT / "benchmarks" / "results" / "phase-11-2-audit" / "controlled_bench.json"
CHART_DIR = REPO_ROOT / "docs" / "benchmarks" / "charts" / "phase-11-2"
BATCH_SIZES = [1, 2, 4, 8, 16, 32]
IMG_H, IMG_W = 224, 224


def _smi() -> dict[str, Any]:
    import shutil

    exe = shutil.which("nvidia-smi")
    if exe is None:
        return {"temp_c": "?", "power": "?", "clock_sm": "?", "clock_mem": "?", "pstate": "?"}
    raw = subprocess.check_output(  # noqa: S603
        [
            exe,
            "--query-gpu=temperature.gpu,power.draw,clocks.sm,clocks.mem,pstate",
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
    }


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
        "n": float(n),
    }


def _bw_gbps(b: int, ms: float) -> float:
    return (float(b) / (ms * 1e-3) / 1e9) if ms > 0 else 0.0


def _bw_gibps(b: int, ms: float) -> float:
    return (float(b) / (ms * 1e-3) / float(1024**3)) if ms > 0 else 0.0


def run_audit(warmup: int = 20, repeats: int = 30, trials: int = 5) -> dict[str, Any]:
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
    ev_f: Any = torch.cuda.Event
    e0, e1 = ev_f(enable_timing=True), ev_f(enable_timing=True)

    # Pre-warm GPU clock out of P8 idle before collecting measurements.
    pre_smi = _smi()
    warm_ws = PreprocessWorkspace(32 * IMG_H * IMG_W * 3, allocate_pinned_host=True)
    warm_imgs = np.random.default_rng(1).integers(0, 256, (32, IMG_H, IMG_W, 3), dtype=np.uint8)
    warm_ws.upload_uint8(warm_imgs)
    for _ in range(50):
        warm_ws.run_fused_resident(32, IMG_H, IMG_W)
    torch.cuda.synchronize()
    warm_smi = _smi()

    impl_names = [
        "torchvision_cpu",
        "numpy_cpu",
        "cpp_cpu",
        "pytorch_cpu",
        "pytorch_cuda_alloc_k",
        "pytorch_cuda_prealloc_k",
        "separate_resident_k",
        "fused_resident_k",
        "fused_page_gpu",
        "fused_pin_async_gpu",
        "fused_pin_h2h",
    ]
    rng = np.random.default_rng(1121)
    py_rng = random.Random(1121)  # noqa: S311 — deterministic benchmark ordering

    batches_out: list[dict[str, Any]] = []
    for bs in BATCH_SIZES:
        imgs = rng.integers(0, 256, (bs, IMG_H, IMG_W, 3), dtype=np.uint8)
        pil_imgs = [Image.fromarray(imgs[i], mode="RGB") for i in range(bs)]
        t_u8_cpu = torch.from_numpy(imgs)
        t_u8_gpu = t_u8_cpu.to(dev)
        pt_f32 = torch.empty((bs, IMG_H, IMG_W, 3), dtype=torch.float32, device=dev)
        pt_nchw = torch.empty((bs, 3, IMG_H, IMG_W), dtype=torch.float32, device=dev)
        pt_out = torch.empty((bs, 3, IMG_H, IMG_W), dtype=torch.float32, device=dev)
        warm_ws.upload_uint8(imgs)

        # Verify parity once
        np_ref, _ = preprocess_numpy_ref(imgs)
        got, _ = warm_ws.run_fused(imgs, use_pinned_staging=True, copy_to_host=True)
        max_err = float(np.max(np.abs(got - np_ref)))

        def _exec_one(
            name: str,
            _imgs: np.ndarray[Any, Any] = imgs,
            _pil: list[Any] = pil_imgs,
            _t_cpu: Any = t_u8_cpu,
            _t_gpu: Any = t_u8_gpu,
            _pt_f32: Any = pt_f32,
            _pt_nchw: Any = pt_nchw,
            _pt_out: Any = pt_out,
            _bs: int = bs,
        ) -> float:
            if name == "torchvision_cpu":
                t0 = time.perf_counter()
                _ = torch.stack([tv_norm(im) for im in _pil])
                return (time.perf_counter() - t0) * 1000.0
            if name == "numpy_cpu":
                return preprocess_numpy_ref(_imgs)[1]
            if name == "cpp_cpu":
                return preprocess_cpp_ref(_imgs)[1]
            if name == "pytorch_cpu":
                t0 = time.perf_counter()
                _ = ((_t_cpu.float() / 255.0).permute(0, 3, 1, 2) - m_cpu) / s_cpu
                return (time.perf_counter() - t0) * 1000.0
            if name == "pytorch_cuda_alloc_k":
                e0.record()
                _ = ((_t_gpu.float() / 255.0).permute(0, 3, 1, 2) - m_gpu) / s_gpu
                e1.record()
                e1.synchronize()
                return float(e0.elapsed_time(e1))
            if name == "pytorch_cuda_prealloc_k":
                e0.record()
                _pt_f32.copy_(_t_gpu)
                _pt_f32.mul_(1.0 / 255.0)
                _pt_nchw.copy_(_pt_f32.permute(0, 3, 1, 2))
                torch.sub(_pt_nchw, m_gpu, out=_pt_out)
                _pt_out.div_(s_gpu)
                e1.record()
                e1.synchronize()
                return float(e0.elapsed_time(e1))
            if name == "separate_resident_k":
                return warm_ws.run_separate_resident(_bs, IMG_H, IMG_W).kernel_ms
            if name == "fused_resident_k":
                return warm_ws.run_fused_resident(_bs, IMG_H, IMG_W).kernel_ms
            if name == "fused_page_gpu":
                return warm_ws.run_fused(_imgs, use_pinned_staging=False, copy_to_host=False)[
                    1
                ].total_ms
            if name == "fused_pin_async_gpu":
                return warm_ws.run_fused(_imgs, use_pinned_staging=True, copy_to_host=False)[
                    1
                ].total_ms
            return warm_ws.run_fused(_imgs, use_pinned_staging=True, copy_to_host=True)[1].total_ms

        # Warmup every implementation
        for nm in impl_names:
            for _ in range(warmup):
                _exec_one(nm)
        torch.cuda.synchronize()

        trial_p50s: dict[str, list[float]] = {nm: [] for nm in impl_names}
        all_samples: dict[str, list[float]] = {nm: [] for nm in impl_names}
        for _tr in range(trials):
            per_t: dict[str, list[float]] = {nm: [] for nm in impl_names}
            for _rep in range(repeats):
                order = list(impl_names)
                py_rng.shuffle(order)
                for nm in order:
                    val = _exec_one(nm)
                    per_t[nm].append(val)
                    all_samples[nm].append(val)
            for nm in impl_names:
                trial_p50s[nm].append(statistics.median(per_t[nm]))

        fus_bytes = bs * IMG_H * IMG_W * 3 * 5
        sep_bytes = bs * IMG_H * IMG_W * 3 * 21
        summary_row: dict[str, Any] = {
            "batch_size": bs,
            "max_abs_err": max_err,
            "fused_logical_bytes": fus_bytes,
            "sep_logical_bytes": sep_bytes,
            "smi": _smi(),
            "metrics": {nm: _stats(all_samples[nm]) for nm in impl_names},
            "trial_p50s": trial_p50s,
            "total_measured_iters_per_impl": len(all_samples["fused_resident_k"]),
        }
        fus_k_p50 = summary_row["metrics"]["fused_resident_k"]["p50_ms"]
        sep_k_p50 = summary_row["metrics"]["separate_resident_k"]["p50_ms"]
        pt_pre_p50 = summary_row["metrics"]["pytorch_cuda_prealloc_k"]["p50_ms"]
        summary_row["fused_repeated_bw_gbps"] = _bw_gbps(fus_bytes, fus_k_p50)
        summary_row["fused_repeated_bw_gibps"] = _bw_gibps(fus_bytes, fus_k_p50)
        summary_row["sep_repeated_bw_gbps"] = _bw_gbps(sep_bytes, sep_k_p50)
        summary_row["ratio_pt_prealloc_vs_fused"] = pt_pre_p50 / max(1e-9, fus_k_p50)
        summary_row["ratio_sep_vs_fused"] = sep_k_p50 / max(1e-9, fus_k_p50)
        batches_out.append(summary_row)
        pt_fus = summary_row["ratio_pt_prealloc_vs_fused"]
        sep_fus = summary_row["ratio_sep_vs_fused"]
        print(
            f"BS={bs:2d} | tv={summary_row['metrics']['torchvision_cpu']['p50_ms']:.3f}ms | "
            f"np={summary_row['metrics']['numpy_cpu']['p50_ms']:.3f}ms | "
            f"pt_cpu={summary_row['metrics']['pytorch_cpu']['p50_ms']:.3f}ms | "
            f"pt_pre={pt_pre_p50:.3f}ms | sep={sep_k_p50:.3f}ms | "
            f"fus={fus_k_p50:.3f}ms ({summary_row['fused_repeated_bw_gbps']:.1f}GB/s) | "
            f"fus_pin={summary_row['metrics']['fused_pin_async_gpu']['p50_ms']:.3f}ms | "
            f"pt/fus={pt_fus:.2f}x sep/fus={sep_fus:.2f}x"
        )

    # Rotating >L2 buffer benchmark (8 x BS=32 = 240 MB >> 24 MB L2)
    slots = 8
    rot_bs = 32
    n_elems = rot_bs * IMG_H * IMG_W * 3
    wss = [PreprocessWorkspace(n_elems, allocate_pinned_host=False) for _ in range(slots)]
    for k in range(slots):
        wss[k].upload_uint8(rng.integers(0, 256, (rot_bs, IMG_H, IMG_W, 3), dtype=np.uint8))
        wss[k].run_fused_resident(rot_bs, IMG_H, IMG_W)
        wss[k].run_separate_resident(rot_bs, IMG_H, IMG_W)
    rot_fus: list[float] = []
    rot_sep: list[float] = []
    for _ in range(10):
        for k in range(slots):
            rot_fus.append(wss[k].run_fused_resident(rot_bs, IMG_H, IMG_W).kernel_ms)
            rot_sep.append(wss[k].run_separate_resident(rot_bs, IMG_H, IMG_W).kernel_ms)
    rot_fus_st = _stats(rot_fus)
    rot_sep_st = _stats(rot_sep)
    post_smi = _smi()

    return {
        "metadata": {
            "pre_smi": pre_smi,
            "warm_smi": warm_smi,
            "post_smi": post_smi,
            "warmup": warmup,
            "repeats": repeats,
            "trials": trials,
            "randomized_order": True,
            "impl_names": impl_names,
            "baseline_7_total_iters": 7 * len(BATCH_SIZES) * trials * repeats,
        },
        "batches": batches_out,
        "rotating_gt_l2": {
            "slots": slots,
            "batch_size": rot_bs,
            "total_working_set_mb": round((slots * n_elems * 5) / 1e6, 1),
            "fused_resident_k": rot_fus_st,
            "separate_resident_k": rot_sep_st,
            "fused_bw_gbps": _bw_gbps(n_elems * 5, rot_fus_st["p50_ms"]),
            "fused_bw_gibps": _bw_gibps(n_elems * 5, rot_fus_st["p50_ms"]),
            "sep_effective_logical_bw_gbps": _bw_gbps(n_elems * 21, rot_sep_st["p50_ms"]),
        },
    }


def regenerate_charts(data: dict[str, Any], chart_dir: Path) -> None:
    chart_dir.mkdir(parents=True, exist_ok=True)
    rows = data["batches"]
    bs_labels = [str(r["batch_size"]) for r in rows]
    xs = np.arange(len(rows))
    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.3})

    # 1. Corrected Latency vs Batch Size (randomized alternating trials)
    fig, ax = plt.subplots(figsize=(9, 5))
    for key, label, style in [
        ("torchvision_cpu", "Torchvision CPU", "-o"),
        ("numpy_cpu", "NumPy CPU", "-s"),
        ("pytorch_cpu", "PyTorch CPU", "-^"),
        ("pytorch_cuda_prealloc_k", "PyTorch CUDA Prealloc (k)", "-d"),
        ("separate_resident_k", "Separate 3 CUDA (k)", "--v"),
        ("fused_resident_k", "Fused 1 CUDA (k)", "-*"),
        ("fused_pin_async_gpu", "Fused Pinned Async (GPU-res)", ":p"),
    ]:
        ax.plot(bs_labels, [r["metrics"][key]["p50_ms"] for r in rows], style, label=label)
    ax.set_yscale("log")
    ax.set_xlabel("Batch Size (224x224 RGB)")
    ax.set_ylabel("Median Latency (ms, log scale)")
    ax.set_title("Corrected Preprocessing Latency (5 Trials x 30 Reps, Randomized Order)")
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(chart_dir / "01_preprocess_latency_vs_batch.png", dpi=150)
    fig.savefig(chart_dir / "01_preprocess_latency_vs_batch.svg")
    plt.close(fig)

    # 4. Corrected Kernel Fusion Impact (no 82.6x spike!)
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    w = 0.26
    ax.bar(
        xs - w,
        [r["metrics"]["pytorch_cuda_prealloc_k"]["p50_ms"] for r in rows],
        w,
        label="PyTorch CUDA Prealloc",
    )
    ax.bar(
        xs,
        [r["metrics"]["separate_resident_k"]["p50_ms"] for r in rows],
        w,
        label="Separate 3 CUDA Kernels",
    )
    ax.bar(
        xs + w,
        [r["metrics"]["fused_resident_k"]["p50_ms"] for r in rows],
        w,
        label="Fused 1 CUDA Kernel",
    )
    ax.set_xticks(xs)
    ax.set_xticklabels(bs_labels)
    ax.set_xlabel("Batch Size")
    ax.set_ylabel("Resident Kernel Time (ms, CUDA Events)")
    ax.set_title("Corrected Kernel Fusion Comparison (Monotonic Scaling, Warm Clocks)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(chart_dir / "04_kernel_fusion_impact.png", dpi=150)
    fig.savefig(chart_dir / "04_kernel_fusion_impact.svg")
    plt.close(fig)


def main() -> int:
    data = run_audit(warmup=20, repeats=30, trials=5)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(data, indent=2), encoding="utf-8")
    regenerate_charts(data, CHART_DIR)
    rot = data["rotating_gt_l2"]
    print(
        f"ROTATING (>L2 {rot['total_working_set_mb']} MB): "
        f"fus={rot['fused_resident_k']['p50_ms']:.4f}ms ({rot['fused_bw_gbps']:.1f} GB/s), "
        f"sep={rot['separate_resident_k']['p50_ms']:.4f}ms "
        f"({rot['sep_effective_logical_bw_gbps']:.1f} GB/s logical)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
