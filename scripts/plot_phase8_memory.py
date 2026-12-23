"""Generate 9 reproducible PNG + SVG charts for Phase 8 GPU memory benchmarks."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RAW_PATH = Path("benchmarks/results/phase-08/phase8_memory.json")
OUT_DIR = Path("docs/benchmarks/charts/phase-08")


def _save(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{name}.png", dpi=140)
    fig.savefig(OUT_DIR / f"{name}.svg")
    plt.close(fig)


def main() -> None:
    data = json.loads(RAW_PATH.read_text(encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    exp_a = [r for r in data["experiment_a_scaling"] if r.get("status") == "measured"]
    exp_b = data["experiment_b_residency"]
    exp_c = data["experiment_c_estimation"]
    exp_d = data["experiment_d_synthetic_budget_batching"]
    exp_e = data["experiment_e_cycles"]
    exp_g = data["experiment_g_overhead"]

    # 1. VRAM vs batch size
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for arch, prec, col, mk in (
        ("resnet18", "fp32", "#2563eb", "o"),
        ("resnet18", "fp16", "#60a5fa", "s"),
        ("resnet50", "fp32", "#dc2626", "o"),
        ("resnet50", "fp16", "#f87171", "s"),
    ):
        pts = [r for r in exp_a if r["architecture"] == arch and r["precision"] == prec]
        ax.plot(
            [p["batch_size"] for p in pts],
            [p["peak_infer_alloc_mib"] for p in pts],
            marker=mk,
            color=col,
            label=f"{arch} {prec.upper()}",
        )
    ax.set_title("Peak Allocated VRAM vs Batch Size (RTX 4060 Laptop GPU)")
    ax.set_xlabel("Batch size")
    ax.set_ylabel("Peak allocated (MiB)")
    ax.grid(alpha=0.3)
    ax.legend()
    _save(fig, "01_vram_vs_batch_size")

    # 2. FP32 vs FP16 memory usage (BS=16)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    labels = ["ResNet-18 (bs=16)", "ResNet-50 (bs=16)"]
    fp32_v = [
        next(
            r["peak_infer_alloc_mib"]
            for r in exp_a
            if r["architecture"] == a and r["precision"] == "fp32" and r["batch_size"] == 16
        )
        for a in ("resnet18", "resnet50")
    ]
    fp16_v = [
        next(
            r["peak_infer_alloc_mib"]
            for r in exp_a
            if r["architecture"] == a and r["precision"] == "fp16" and r["batch_size"] == 16
        )
        for a in ("resnet18", "resnet50")
    ]
    x = np.arange(len(labels))
    w = 0.34
    ax.bar(x - w / 2, fp32_v, w, label="FP32", color="#1d4ed8")
    ax.bar(x + w / 2, fp16_v, w, label="FP16", color="#10b981")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Peak allocated (MiB)")
    ax.set_title("FP32 vs FP16 Peak Inference VRAM (Batch Size 16)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    _save(fig, "02_fp32_vs_fp16_memory")

    # 3. Allocated vs reserved memory (ResNet-50 FP32)
    pts50 = [r for r in exp_a if r["architecture"] == "resnet50" and r["precision"] == "fp32"]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    bs_x = [p["batch_size"] for p in pts50]
    ax.plot(bs_x, [p["peak_infer_alloc_mib"] for p in pts50], marker="o", label="Peak allocated")
    ax.plot(bs_x, [p["peak_infer_reserved_mib"] for p in pts50], marker="^", label="Peak reserved")
    ax.fill_between(
        bs_x,
        [p["peak_infer_alloc_mib"] for p in pts50],
        [p["peak_infer_reserved_mib"] for p in pts50],
        alpha=0.18,
        label="Caching allocator reserve gap",
    )
    ax.set_title("Allocated vs Reserved VRAM (ResNet-50 CUDA FP32)")
    ax.set_xlabel("Batch size")
    ax.set_ylabel("Memory (MiB)")
    ax.grid(alpha=0.3)
    ax.legend()
    _save(fig, "03_allocated_vs_reserved")

    # 4. Model residency scaling
    fig, ax = plt.subplots(figsize=(8, 4.5))
    steps = [r["step"] for r in exp_b]
    ax.bar(steps, [r["alloc_mib"] for r in exp_b], label="Allocated", color="#2563eb")
    ax.plot(
        steps, [r["reserved_mib"] for r in exp_b], marker="o", color="#ea580c", label="Reserved"
    )
    ax.set_title("Multiple Resident Models: Cumulative VRAM Scaling")
    ax.set_ylabel("Memory (MiB)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    _save(fig, "04_model_residency_scaling")

    # 5. Estimated vs measured memory (FP32 bs=1,8,16,32)
    c_sub = [r for r in exp_c if r["precision"] == "fp32" and r["batch_size"] in (1, 16)]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    clabels = [f"{r['architecture']}\nbs={r['batch_size']}" for r in c_sub]
    cx = np.arange(len(c_sub))
    cw = 0.26
    ax.bar(
        cx - cw, [r["measured_peak_mib"] for r in c_sub], cw, label="Measured peak", color="#059669"
    )
    ax.bar(
        cx,
        [r["profile_estimate_mib"] for r in c_sub],
        cw,
        label="Profile est (1.25x)",
        color="#2563eb",
    )
    ax.bar(
        cx + cw,
        [r["static_estimate_mib"] for r in c_sub],
        cw,
        label="Static fallback",
        color="#d97706",
    )
    ax.set_xticks(cx)
    ax.set_xticklabels(clabels)
    ax.set_ylabel("Memory (MiB)")
    ax.set_title("Static Fallback vs Measured Profile Estimates (CUDA FP32)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    _save(fig, "05_estimated_vs_measured_memory")

    # 6. Memory stability across 20 cycles
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for arch, col in (("tiny_conv", "#10b981"), ("resnet18", "#2563eb")):
        cy = exp_e[arch]
        ax.plot(
            [r["cycle"] for r in cy],
            [r["post_unload_alloc_mib"] for r in cy],
            marker="o",
            color=col,
            label=f"{arch} post-unload alloc",
        )
        ax.plot(
            [r["cycle"] for r in cy],
            [r["post_unload_reserved_mib"] for r in cy],
            linestyle="--",
            color=col,
            alpha=0.7,
            label=f"{arch} post-unload reserved",
        )
    ax.set_title("Memory Stability Across 20 Load/Infer/Unload Cycles")
    ax.set_xlabel("Cycle")
    ax.set_ylabel("Memory (MiB)")
    ax.grid(alpha=0.3)
    ax.legend()
    _save(fig, "06_cycle_memory_stability")

    # 7. Memory pressure & admission threshold bands (8 GB RTX 4060 view)
    total_mib = float(exp_a[0]["device_total_mib"] or 8188.0)
    used_vals = [
        float(r["device_total_mib"] - r["device_free_mib"])
        for r in exp_a
        if r["precision"] == "fp32" and r["architecture"] == "resnet50"
    ]
    bs_vals = [
        r["batch_size"]
        for r in exp_a
        if r["precision"] == "fp32" and r["architecture"] == "resnet50"
    ]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(
        bs_vals,
        [100.0 * u / total_mib for u in used_vals],
        marker="o",
        color="#111827",
        label="Device used %",
    )
    ax.axhline(70.0, color="#eab308", linestyle="--", label="Elevated (70%)")
    ax.axhline(85.0, color="#f97316", linestyle="--", label="High (85%)")
    ax.axhline(93.0, color="#dc2626", linestyle="--", label="Critical (93%)")
    ax.set_ylim(0, 100)
    ax.set_title("Device Memory Pressure vs Batch Size (ResNet-50 CUDA FP32)")
    ax.set_xlabel("Batch size")
    ax.set_ylabel("Device memory utilization (%)")
    ax.grid(alpha=0.3)
    ax.legend()
    _save(fig, "07_memory_pressure_admission")

    # 8. Throughput vs synthetic memory budget (explicitly labeled simulated)
    fig, ax1 = plt.subplots(figsize=(8, 4.8))
    ax2 = ax1.twinx()
    bx = [str(r["simulated_budget_mib"]) for r in exp_d]
    ax1.bar(
        bx,
        [r["throughput_rps"] for r in exp_d],
        color="#3b82f6",
        alpha=0.8,
        label="Throughput (rps)",
    )
    ax2.plot(
        bx,
        [r["mean_effective_batch"] for r in exp_d],
        color="#dc2626",
        marker="o",
        label="Mean batch size",
    )
    ax1.set_title("Throughput & Batch Size vs Simulated Synthetic Memory Budget")
    ax1.set_xlabel("Simulated workspace budget (MiB)")
    ax1.set_ylabel("Throughput (rps)")
    ax2.set_ylabel("Mean effective batch size")
    ax1.grid(axis="y", alpha=0.3)
    fig.legend(loc="upper left", bbox_to_anchor=(0.12, 0.88))
    _save(fig, "08_throughput_vs_memory_budget")

    # 9. Memory management overhead (enabled vs disabled)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    concs = sorted({int(r["concurrency"]) for r in exp_g})
    off_rps = [
        next(
            r["throughput_rps"]
            for r in exp_g
            if not r["memory_management_enabled"] and r["concurrency"] == c
        )
        for c in concs
    ]
    on_rps = [
        next(
            r["throughput_rps"]
            for r in exp_g
            if r["memory_management_enabled"] and r["concurrency"] == c
        )
        for c in concs
    ]
    gx = np.arange(len(concs))
    gw = 0.34
    ax.bar(gx - gw / 2, off_rps, gw, label="Memory mgmt OFF", color="#64748b")
    ax.bar(gx + gw / 2, on_rps, gw, label="Memory mgmt ON", color="#2563eb")
    ax.set_xticks(gx)
    ax.set_xticklabels([f"c={c}" for c in concs])
    ax.set_ylabel("Throughput (rps)")
    ax.set_title("Memory Management Overhead: ResNet-18 CUDA FP32")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    _save(fig, "09_memory_management_overhead")

    print(f"Generated 9 PNG + SVG chart pairs in {OUT_DIR}")


if __name__ == "__main__":
    main()
