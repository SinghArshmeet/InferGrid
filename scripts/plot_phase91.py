"""Generate Phase 9.1 validation charts (PNG + SVG) under docs/benchmarks/charts/phase-09/."""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

CHART_DIR = Path("docs/benchmarks/charts/phase-09")
HTTP_BATCH_JSON = Path("benchmarks/results/phase-09/phase91_http_and_batching.json")
MEM_JSON = Path("benchmarks/results/phase-09/phase91_memory_crash.json")

# Isolated subprocess ResNet-50 BS=32 VRAM ablation (baseline NVML = 1717.68 MiB)
VRAM_ABLATION: list[tuple[str, float, float]] = [
    ("PyTorch CUDA FP32", 648.62, 0.0),
    ("ORT EXHAUSTIVE\nmem_pat=1, maxws=1", 934.62, 96.62),
    ("ORT EXHAUSTIVE\nmem_pat=1, maxws=0", 934.62, 96.62),
    ("ORT HEURISTIC\nmem_pat=1, maxws=1", 934.62, 96.62),
    ("ORT DEFAULT\nmem_pat=1, maxws=1", 934.62, 96.62),
    ("ORT EXHAUSTIVE\nmem_pat=0, maxws=0", 590.62, 96.62),
    ("ORT EXHAUSTIVE\nkNextPowerOfTwo", 1136.62, 96.62),
]


def _save(fig: plt.Figure, stem: str) -> None:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHART_DIR / f"{stem}.png", dpi=150, bbox_inches="tight")
    fig.savefig(CHART_DIR / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def _plot_http_binary(data: dict[str, Any]) -> None:
    rows = data["http_trials"]
    concs = [1, 2, 4, 8, 16, 32, 64]
    x = np.arange(len(concs))
    models = [
        ("resnet18_pytorch", "ResNet-18 PyTorch CUDA", "#2563eb", "o"),
        ("resnet18_onnxruntime", "ResNet-18 ORT CUDA", "#16a34a", "s"),
        ("resnet50_pytorch", "ResNet-50 PyTorch CUDA", "#ea580c", "^"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for key, label, color, mk in models:
        rps_m = [
            statistics.mean(r["rps"] for r in rows if r["c"] == c and r["model"] == key)
            for c in concs
        ]
        rps_sd = [
            statistics.stdev(r["rps"] for r in rows if r["c"] == c and r["model"] == key)
            for c in concs
        ]
        ax1.errorbar(
            x, rps_m, yerr=rps_sd, label=label, color=color, marker=mk, linewidth=2, capsize=3
        )
    ax1.set_xticks(x, [str(c) for c in concs])
    ax1.set_xlabel("HTTP Concurrency")
    ax1.set_ylabel("Throughput (req/s = img/s)")
    ax1.set_title("Authenticated Binary HTTP Throughput\n(PG16 + Redis7, 3 alternating trials)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)
    ax1.annotate(
        "DB pool plateau\n(~50-55 rps across\nall 3 models)",
        xy=(4, 48),
        xytext=(3.2, 22),
        arrowprops={"arrowstyle": "->", "color": "#475569"},
        fontsize=8,
        color="#334155",
    )

    for key, label, color, mk in models:
        db_max = [
            max(r["db_p95_ms"] for r in rows if r["c"] == c and r["model"] == key) for c in concs
        ]
        ax2.plot(x, db_max, label=label, color=color, marker=mk, linewidth=2)
    ax2.set_yscale("log")
    ax2.set_xticks(x, [str(c) for c in concs])
    ax2.set_xlabel("HTTP Concurrency")
    ax2.set_ylabel("Max Trial DB Pool Acquire P95 (ms, log)")
    ax2.set_title("SQLAlchemy Pool Acquire P95 Latency\n(Default pool_size=5, max_overflow=10)")
    ax2.grid(True, alpha=0.3, which="both")
    ax2.legend(fontsize=8)

    fig.suptitle(
        "Phase 9.1 — End-to-End Authenticated Binary HTTP\n"
        "(R50 ORT EXHAUSTIVE BS=1 excluded: HTTP 409)",
        fontsize=10,
        y=1.02,
    )
    _save(fig, "13_http_binary_throughput_latency")


def _plot_dynamic_batching_5x(data: dict[str, Any]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    modes = [
        ("pytorch_cuda", "PyTorch\nCUDA", "#2563eb"),
        ("ort_cuda_std", "ORT CUDA\nStd", "#16a34a"),
        ("ort_cuda_iobind", "ORT CUDA\nI/O Bind", "#9333ea"),
    ]
    arches = [("batching_resnet50", "ResNet-50"), ("batching_resnet18", "ResNet-18 (control)")]
    x = np.arange(len(arches))
    w = 0.25
    for idx, (mk, mlabel, color) in enumerate(modes):
        means = []
        sds = []
        for ak, _ in arches:
            vals = [r["rps"] for r in data[ak] if r["mode"] == mk]
            means.append(statistics.mean(vals))
            sds.append(statistics.stdev(vals))
        bars = ax1.bar(
            x + (idx - 1) * w,
            means,
            w,
            yerr=sds,
            capsize=3,
            label=mlabel.replace("\n", " "),
            color=color,
        )
        for b, m in zip(bars, means, strict=True):
            ax1.text(
                b.get_x() + b.get_width() / 2,
                m + 12,
                f"{m:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    ax1.set_xticks(x, [a[1] for a in arches])
    ax1.set_ylabel("Throughput (req/s = img/s)")
    ax1.set_title("5x Alternating Paired Dynamic Batching\n(c=16, N=256, mean BS=16.00)")
    ax1.set_ylim(0, 680)
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(fontsize=8)

    # Stacked stage latency breakdown for ResNet-50 (ms per batch)
    labels_s = [m[1] for m in modes]
    r50 = data["batching_resnet50"]
    in_p = [statistics.mean(r["in_prep_ms"] for r in r50 if r["mode"] == m[0]) for m in modes]
    h2d = [statistics.mean(r["h2d_ms"] for r in r50 if r["mode"] == m[0]) for m in modes]
    exe = [statistics.mean(r["exec_ms"] for r in r50 if r["mode"] == m[0]) for m in modes]
    d2h = [statistics.mean(r["d2h_ms"] for r in r50 if r["mode"] == m[0]) for m in modes]
    ipc = [statistics.mean(r["ipc_host_ms"] for r in r50 if r["mode"] == m[0]) for m in modes]
    xs = np.arange(len(modes))
    b1 = np.array(in_p)
    b2 = b1 + np.array(h2d)
    b3 = b2 + np.array(exe)
    b4 = b3 + np.array(d2h)
    ax2.bar(xs, in_p, label="Input prep", color="#64748b")
    ax2.bar(xs, h2d, bottom=b1, label="H2D transfer*", color="#f59e0b")
    ax2.bar(xs, exe, bottom=b2, label="Model exec*", color="#0ea5e9")
    ax2.bar(xs, d2h, bottom=b3, label="D2H transfer*", color="#f97316")
    ax2.bar(xs, ipc, bottom=b4, label="IPC + host", color="#ef4444")
    ax2.set_xticks(xs, labels_s)
    ax2.set_ylabel("Latency Breakdown (ms)")
    ax2.set_title("ResNet-50 Per-Batch Stage Breakdown\n(*ORT std includes H2D/D2H inside exec)")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(fontsize=7.5, loc="upper right")

    _save(fig, "14_dynamic_batching_5x_breakdown")


def _plot_memory_20cycles(mem: dict[str, Any]) -> None:
    r18 = mem["resnet18_20_cycles"]
    cycs = [x["cycle"] for x in r18]
    load_m = [x["after_load_vram_mib"] for x in r18]
    unload_m = [x["after_unload_vram_mib"] for x in r18]
    rss_m = [x["worker_rss_mib"] for x in r18]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))
    ax1.plot(cycs, load_m, marker="o", color="#dc2626", linewidth=1.8, label="After load/warmup")
    ax1.plot(cycs, unload_m, marker="s", color="#16a34a", linewidth=1.8, label="After unload")
    ax1.axhline(
        mem["baseline_vram_mib"],
        color="#64748b",
        linestyle="--",
        linewidth=1.2,
        label="Initial NVML base",
    )
    ax1.set_xlabel("Cycle #")
    ax1.set_ylabel("Device-Wide NVML VRAM Used (MiB)")
    ax1.set_title(
        "ResNet-18 ORT CUDA — 20 Load/Infer/Unload Cycles\n"
        "(Device-wide NVML; host desktop adds ±15-30 MiB noise)"
    )
    ax1.set_xticks([1, 5, 10, 15, 20])
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.plot(cycs, rss_m, marker="^", color="#2563eb", linewidth=1.8, label="Worker CPU RSS")
    ax2.set_xlabel("Cycle #")
    ax2.set_ylabel("Worker Process RSS (MiB)")
    ax2.set_title(
        "Worker Host RSS Across 20 Cycles\n(Bounded session destruction; no sustained leak)"
    )
    ax2.set_xticks([1, 5, 10, 15, 20])
    ax2.set_ylim(min(rss_m) - 80, max(rss_m) + 80)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)

    _save(fig, "15_ort_memory_20cycles")


def _plot_vram_ablation() -> None:
    labels = [x[0] for x in VRAM_ABLATION]
    deltas = [x[1] for x in VRAM_ABLATION]
    colors = ["#2563eb", "#ea580c", "#ea580c", "#ea580c", "#ea580c", "#16a34a", "#dc2626"]
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    xs = np.arange(len(labels))
    bars = ax.bar(xs, deltas, color=colors)
    for b, d in zip(bars, deltas, strict=True):
        ax.text(
            b.get_x() + b.get_width() / 2,
            d + 18,
            f"+{d:.0f} MiB",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_xticks(xs, labels, fontsize=8)
    ax.set_ylabel("Delta NVML VRAM Above Baseline (MiB)")
    ax.set_title(
        "ResNet-50 BS=32 Isolated Subprocess VRAM Ablation\n"
        "(enable_mem_pattern=1 adds +344 MiB; algo search & max_workspace add 0 MiB)"
    )
    ax.set_ylim(0, 1300)
    ax.grid(True, axis="y", alpha=0.3)
    _save(fig, "16_r50_vram_mem_pattern_ablation")


def main() -> None:
    hb = json.loads(HTTP_BATCH_JSON.read_text(encoding="utf-8"))
    mem = json.loads(MEM_JSON.read_text(encoding="utf-8"))
    _plot_http_binary(hb)
    _plot_dynamic_batching_5x(hb)
    _plot_memory_20cycles(mem)
    _plot_vram_ablation()
    print("Generated Phase 9.1 charts 13-16 (PNG + SVG).")


if __name__ == "__main__":
    main()
