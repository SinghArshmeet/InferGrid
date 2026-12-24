"""Generate 12 publication-quality PNG + SVG charts for Phase 9 ONNX Runtime validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BENCH_PATH = Path("benchmarks/results/phase-09/phase9_onnx.json")
EVAL_PATH = Path("benchmarks/results/phase-09/phase9_imagenetv2_summary.json")
HIST_EVAL_DIR = Path("evaluation/results")
OUT_DIR = Path("docs/benchmarks/charts/phase-09")

COLORS = {
    "pytorch_cpu": "#64748b",
    "ort_cpu": "#0284c7",
    "pytorch_cuda": "#16a34a",
    "ort_cuda": "#7c3aed",
    "ort_cuda_iobind": "#db2777",
}
LABELS = {
    "pytorch_cpu": "PyTorch CPU FP32",
    "ort_cpu": "ORT CPU FP32",
    "pytorch_cuda": "PyTorch CUDA FP32",
    "ort_cuda": "ORT CUDA FP32",
    "ort_cuda_iobind": "ORT CUDA I/O Bind",
}


def _save(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=150)
    fig.savefig(OUT_DIR / f"{stem}.svg")
    plt.close(fig)


def _series(
    rows: list[dict[str, Any]], arch: str, backend: str, field: str
) -> tuple[list[int], list[float]]:
    sub = sorted(
        [r for r in rows if r["arch"] == arch and r["backend"] == backend],
        key=lambda r: r["batch_size"],
    )
    return [int(r["batch_size"]) for r in sub], [float(r[field]) for r in sub]


def main() -> None:
    bench = json.loads(BENCH_PATH.read_text(encoding="utf-8"))
    perf = bench["performance_matrix"]
    num = bench["numerical_matrix"]
    opt = bench["graph_opt_ablation"]
    wb = bench["worker_and_batching"]
    gpu_name = bench["environment"].get("gpu", {}).get("gpu_name", "RTX 4060 Laptop GPU")
    hw_note = (
        f"{gpu_name} | ORT {bench['environment']['onnxruntime']} "
        f"| PyTorch {bench['environment']['torch']} | FP32 strict (TF32=off)"
    )

    # 1. PyTorch vs ORT CPU latency
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, arch in zip(axes, ("resnet18", "resnet50"), strict=True):
        for be in ("pytorch_cpu", "ort_cpu"):
            xs, ys = _series(perf, arch, be, "exec_p50_ms")
            ax.plot(xs, ys, marker="o", label=LABELS[be], color=COLORS[be], lw=2)
        ax.set_title(f"{arch.upper()} — CPU FP32 P50 Latency")
        ax.set_xlabel("Batch Size")
        ax.set_ylabel("Model-Only P50 (ms)")
        ax.set_xticks([1, 2, 4, 8, 16, 32])
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.suptitle(f"PyTorch vs ONNX Runtime CPU Latency\n{hw_note}", fontsize=10)
    _save(fig, "01_cpu_latency_comparison")

    # 2. PyTorch vs ORT CUDA latency
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, arch in zip(axes, ("resnet18", "resnet50"), strict=True):
        for be in ("pytorch_cuda", "ort_cuda", "ort_cuda_iobind"):
            xs, ys = _series(perf, arch, be, "exec_p50_ms")
            ax.plot(xs, ys, marker="o", label=LABELS[be], color=COLORS[be], lw=2)
        ax.set_title(f"{arch.upper()} — CUDA FP32 P50 Latency")
        ax.set_xlabel("Batch Size")
        ax.set_ylabel("Model-Only P50 (ms)")
        ax.set_xticks([1, 2, 4, 8, 16, 32])
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.suptitle(f"PyTorch vs ONNX Runtime CUDA Latency\n{hw_note}", fontsize=10)
    _save(fig, "02_cuda_latency_comparison")

    # 3. Throughput vs batch size (all backends)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    for ax, arch in zip(axes, ("resnet18", "resnet50"), strict=True):
        for be in ("pytorch_cpu", "ort_cpu", "pytorch_cuda", "ort_cuda", "ort_cuda_iobind"):
            xs, ys = _series(perf, arch, be, "e2e_images_per_sec")
            ax.plot(xs, ys, marker="o", label=LABELS[be], color=COLORS[be], lw=2)
        ax.set_title(f"{arch.upper()} — E2E Throughput")
        ax.set_xlabel("Batch Size")
        ax.set_ylabel("Images / sec")
        ax.set_xticks([1, 2, 4, 8, 16, 32])
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"Throughput vs Batch Size (5 Alternating Paired Reps)\n{hw_note}", fontsize=10)
    _save(fig, "03_throughput_vs_batch_size")

    # 4. Speedup vs batch size (ORT relative to matched PyTorch)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, arch in zip(axes, ("resnet18", "resnet50"), strict=True):
        for label, num_be, den_be, col in (
            ("ORT CPU / PyTorch CPU", "ort_cpu", "pytorch_cpu", COLORS["ort_cpu"]),
            ("ORT CUDA / PyTorch CUDA", "ort_cuda", "pytorch_cuda", COLORS["ort_cuda"]),
            (
                "ORT CUDA IOBind / PyTorch CUDA",
                "ort_cuda_iobind",
                "pytorch_cuda",
                COLORS["ort_cuda_iobind"],
            ),
        ):
            xs, ys_n = _series(perf, arch, num_be, "exec_images_per_sec")
            _, ys_d = _series(perf, arch, den_be, "exec_images_per_sec")
            ratios = [n / max(1e-6, d) for n, d in zip(ys_n, ys_d, strict=True)]
            ax.plot(xs, ratios, marker="o", label=label, color=col, lw=2)
        ax.axhline(1.0, color="#334155", ls="--", lw=1)
        ax.set_title(f"{arch.upper()} — Model-Only Speedup (>1x = ORT faster)")
        ax.set_xlabel("Batch Size")
        ax.set_ylabel("Speedup Ratio (x)")
        ax.set_xticks([1, 2, 4, 8, 16, 32])
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"ONNX Runtime Speedup vs PyTorch\n{hw_note}", fontsize=10)
    _save(fig, "04_speedup_vs_batch_size")

    # 5. GPU memory comparison (device-wide peak VRAM observed via NVML)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, arch in zip(axes, ("resnet18", "resnet50"), strict=True):
        for be in ("pytorch_cuda", "ort_cuda", "ort_cuda_iobind"):
            xs, ys = _series(perf, arch, be, "device_vram_used_mib_max")
            ax.plot(xs, ys, marker="s", label=LABELS[be], color=COLORS[be], lw=2)
        ax.set_title(f"{arch.upper()} — Device-Wide VRAM Used (NVML)")
        ax.set_xlabel("Batch Size")
        ax.set_ylabel("VRAM Used (MiB)")
        ax.set_xticks([1, 2, 4, 8, 16, 32])
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(
        f"Device-Wide GPU Memory Footprint (Includes Desktop/Context)\n{hw_note}", fontsize=10
    )
    _save(fig, "05_gpu_memory_comparison")

    # 6. Cold-start / initialization + warmup comparison (bs=1)
    fig, ax = plt.subplots(figsize=(10, 4.6))
    combos = [
        (a, b)
        for a in ("resnet18", "resnet50")
        for b in ("pytorch_cpu", "ort_cpu", "pytorch_cuda", "ort_cuda")
    ]
    loads = [
        next(
            r["load_ms_median"]
            for r in perf
            if r["arch"] == a and r["backend"] == b and r["batch_size"] == 1
        )
        for a, b in combos
    ]
    warms = [
        next(
            r["warmup_ms_median"]
            for r in perf
            if r["arch"] == a and r["backend"] == b and r["batch_size"] == 1
        )
        for a, b in combos
    ]
    x = np.arange(len(combos))
    ax.bar(x, loads, label="Load / Session Init (ms)", color="#0284c7")
    ax.bar(x, warms, bottom=loads, label="Warmup 2 iters (ms)", color="#f59e0b")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{a}\n{b}" for a, b in combos], fontsize=8)
    ax.set_ylabel("Time (ms)")
    ax.set_title(
        f"Cold-Start Initialization & Warmup (bs=1, Median of 5 Reps)\n{hw_note}", fontsize=10
    )
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    _save(fig, "06_cold_start_init_comparison")

    # 7. Graph optimization ablation (bs=8)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    levels = ["disabled", "basic", "extended", "all"]
    for ax, dev in zip(axes, ("cpu", "cuda"), strict=True):
        w = 0.35
        xi = np.arange(len(levels))
        for offset, arch, col in ((-w / 2, "resnet18", "#0284c7"), (w / 2, "resnet50", "#7c3aed")):
            ys = [
                next(
                    r["images_per_sec"]
                    for r in opt
                    if r["arch"] == arch and r["device"] == dev and r["opt_level"] == lv
                )
                for lv in levels
            ]
            ax.bar(xi + offset, ys, width=w, label=arch.upper(), color=col)
        ax.set_xticks(xi)
        ax.set_xticklabels(levels)
        ax.set_ylabel("Images / sec (bs=8)")
        ax.set_title(f"ORT {dev.upper()} Graph Optimization Levels")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend()
    fig.suptitle(f"ONNX Graph Optimization Ablation (bs=8)\n{hw_note}", fontsize=10)
    _save(fig, "07_graph_optimization_comparison")

    # 8. Standard ORT CUDA vs I/O binding breakdown (H2D, exec, D2H)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, arch in zip(axes, ("resnet18", "resnet50"), strict=True):
        xs, ys_std = _series(perf, arch, "ort_cuda", "e2e_p50_ms")
        _, ys_iob_e2e = _series(perf, arch, "ort_cuda_iobind", "e2e_p50_ms")
        _, ys_iob_ex = _series(perf, arch, "ort_cuda_iobind", "exec_p50_ms")
        _, ys_h2d = _series(perf, arch, "ort_cuda_iobind", "h2d_p50_ms")
        _, ys_d2h = _series(perf, arch, "ort_cuda_iobind", "d2h_p50_ms")
        ax.plot(xs, ys_std, marker="o", label="ORT Standard E2E", color=COLORS["ort_cuda"], lw=2)
        ax.plot(
            xs, ys_iob_e2e, marker="s", label="I/O Bind E2E", color=COLORS["ort_cuda_iobind"], lw=2
        )
        ax.plot(
            xs,
            ys_iob_ex,
            marker="^",
            ls="--",
            label="I/O Bind Device Exec",
            color="#16a34a",
            lw=1.5,
        )
        ax.plot(
            xs,
            [h + d for h, d in zip(ys_h2d, ys_d2h, strict=True)],
            marker="x",
            ls=":",
            label="I/O Bind H2D+D2H",
            color="#f59e0b",
            lw=1.5,
        )
        ax.set_title(f"{arch.upper()} — Standard vs I/O Binding")
        ax.set_xlabel("Batch Size")
        ax.set_ylabel("Latency P50 (ms)")
        ax.set_xticks([1, 2, 4, 8, 16, 32])
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"ORT CUDA Standard session.run vs I/O Binding\n{hw_note}", fontsize=10)
    _save(fig, "08_io_binding_comparison")

    # 9. Numerical error comparison (max abs error vs PyTorch CPU FP32)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, arch in zip(axes, ("resnet18", "resnet50"), strict=True):
        for be in ("pytorch_cuda", "ort_cpu", "ort_cuda"):
            sub = sorted(
                [r for r in num if r["arch"] == arch and r["backend"] == be],
                key=lambda r: r["batch_size"],
            )
            ax.plot(
                [r["batch_size"] for r in sub],
                [r["max_abs_err"] for r in sub],
                marker="o",
                label=LABELS[be],
                color=COLORS[be],
                lw=2,
            )
        ax.axhline(1e-5, color="#dc2626", ls="--", lw=1, label="combined_v1 atol=1e-5")
        ax.set_yscale("log")
        ax.set_title(f"{arch.upper()} — Max |Err| vs PyTorch CPU FP32")
        ax.set_xlabel("Batch Size")
        ax.set_ylabel("Max Absolute Error (log)")
        ax.set_xticks([1, 2, 4, 8, 16, 32])
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"Numerical Parity vs PyTorch CPU FP32 (allow_tf32=False)\n{hw_note}", fontsize=10)
    _save(fig, "09_numerical_error_comparison")

    # 10. Dynamic batching comparison (PyTorch CUDA vs ORT CUDA, c=16)
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    cfgs = ["pytorch_cuda_single", "ort_cuda_single", "pytorch_cuda_batched", "ort_cuda_batched"]
    w = 0.35
    xi = np.arange(len(cfgs))
    for offset, arch, col in ((-w / 2, "resnet18", "#0284c7"), (w / 2, "resnet50", "#7c3aed")):
        ys = [next(r["rps"] for r in wb if r["arch"] == arch and r["config"] == c) for c in cfgs]
        ax.bar(xi + offset, ys, width=w, label=arch.upper(), color=col)
    ax.set_xticks(xi)
    ax.set_xticklabels(["PyTorch\nSingle", "ORT\nSingle", "PyTorch\nBatched", "ORT\nBatched"])
    ax.set_ylabel("Requests / sec (c=16, N=256)")
    ax.set_title(f"Worker IPC & Dynamic Batching Throughput (CUDA FP32)\n{hw_note}", fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    _save(fig, "11_dynamic_batching_comparison")

    # 11 & 12. Accuracy charts (when ImageNetV2 summary exists)
    if EVAL_PATH.is_file():
        ev = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
        entries: list[tuple[str, float, float, float]] = []
        for label, path in (
            ("R18 PT CPU", HIST_EVAL_DIR / "r18_cpu_fp32_full" / "metrics.json"),
            ("R18 PT CUDA", HIST_EVAL_DIR / "r18_cuda_fp32_full" / "metrics.json"),
            ("R50 PT CPU", HIST_EVAL_DIR / "r50_cpu_fp32_full" / "metrics.json"),
            ("R50 PT CUDA", HIST_EVAL_DIR / "r50_cuda_fp32_full" / "metrics.json"),
        ):
            if path.is_file():
                d = json.loads(path.read_text(encoding="utf-8"))
                cl = d.get("classification", d)
                ca = d.get("calibration", d)
                entries.append(
                    (
                        label,
                        100.0 * float(cl["top1_accuracy"]),
                        100.0 * float(cl["top5_accuracy"]),
                        float(ca.get("expected_calibration_error", 0.0)),
                    )
                )
        for key, label in (
            ("r18_ort_cpu_fp32_full", "R18 ORT CPU"),
            ("r18_ort_cuda_fp32_full", "R18 ORT CUDA"),
            ("r50_ort_cpu_fp32_full", "R50 ORT CPU"),
            ("r50_ort_cuda_fp32_full", "R50 ORT CUDA"),
        ):
            if key in ev:
                m = ev[key]["metrics"]
                cl = m.get("classification", m)
                ca = m.get("calibration", m)
                entries.append(
                    (
                        label,
                        100.0 * float(cl["top1_accuracy"]),
                        100.0 * float(cl["top5_accuracy"]),
                        float(ca.get("expected_calibration_error", 0.0)),
                    )
                )

        fig, ax = plt.subplots(figsize=(11, 4.5))
        xi = np.arange(len(entries))
        w = 0.38
        ax.bar(xi - w / 2, [e[1] for e in entries], width=w, label="Top-1 (%)", color="#0284c7")
        ax.bar(xi + w / 2, [e[2] for e in entries], width=w, label="Top-5 (%)", color="#16a34a")
        ax.set_xticks(xi)
        ax.set_xticklabels([e[0] for e in entries], rotation=20, fontsize=8)
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(0, 100)
        ax.set_title(
            "ImageNetV2 MatchedFrequency (10,000 Images) — Top-1 & Top-5 FP32", fontsize=10
        )
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend()
        _save(fig, "10_accuracy_top1_top5_comparison")

        # 12. Accuracy vs Latency vs Throughput scatter
        fig, ax = plt.subplots(figsize=(8.8, 5.0))
        map_key = {
            "R18 PT CPU": ("resnet18", "pytorch_cpu"),
            "R18 PT CUDA": ("resnet18", "pytorch_cuda"),
            "R50 PT CPU": ("resnet50", "pytorch_cpu"),
            "R50 PT CUDA": ("resnet50", "pytorch_cuda"),
            "R18 ORT CPU": ("resnet18", "ort_cpu"),
            "R18 ORT CUDA": ("resnet18", "ort_cuda"),
            "R50 ORT CPU": ("resnet50", "ort_cpu"),
            "R50 ORT CUDA": ("resnet50", "ort_cuda"),
        }
        for label, t1, _t5, _ece in entries:
            arch, be = map_key[label]
            row = next(
                r
                for r in perf
                if r["arch"] == arch and r["backend"] == be and r["batch_size"] == 32
            )
            ax.scatter(
                row["e2e_p50_ms"],
                t1,
                s=max(40, row["e2e_images_per_sec"] * 0.6),
                color=COLORS[be],
                alpha=0.85,
                edgecolors="#1e293b",
            )
            ax.annotate(
                label,
                (row["e2e_p50_ms"], t1),
                xytext=(6, 4),
                textcoords="offset points",
                fontsize=8,
            )
        ax.set_xscale("log")
        ax.set_xlabel("E2E P50 Latency at BS=32 (ms, log scale)")
        ax.set_ylabel("ImageNetV2 Top-1 Accuracy (%)")
        ax.set_title(
            "Accuracy vs Latency vs Throughput Trade-off (Marker Size = img/s at BS=32)",
            fontsize=10,
        )
        ax.grid(True, alpha=0.3)
        _save(fig, "12_accuracy_latency_throughput_tradeoff")

    print(f"Generated charts in {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
