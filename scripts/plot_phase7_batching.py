"""Generate reproducible Phase 7 PNG and SVG charts exclusively from measured results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_PATH = Path("benchmarks/results/phase-07/results.json")
CHARTS_DIR = Path("docs/benchmarks/charts/phase-07")

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 10,
    }
)


def _save(fig: Any, name: str) -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHARTS_DIR / f"{name}.png")
    fig.savefig(CHARTS_DIR / f"{name}.svg")
    plt.close(fig)


def main() -> None:
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    exp = data["experiments"]
    r18_seq = exp["resnet18_fp32_sequential"]
    r18_dyn = exp["resnet18_fp32_dynamic"]
    r18_delay = exp["resnet18_fp32_delay_sweep"]
    r18_pb = exp["resnet18_fp32_prebatched"]
    r50_seq = exp["resnet50_fp32_sequential"]
    r50_dyn = exp["resnet50_fp32_dynamic"]
    r50_pb = exp["resnet50_fp32_prebatched"]

    # 1. Throughput vs Concurrency
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(
        [r["concurrency"] for r in r18_seq],
        [r["samples_per_sec"] for r in r18_seq],
        "o--",
        label="R18 FP32 Sequential",
    )
    ax.plot(
        [r["concurrency"] for r in r18_dyn],
        [r["samples_per_sec"] for r in r18_dyn],
        "o-",
        label="R18 FP32 Dynamic (max=32, d=2ms)",
    )
    ax.plot(
        [r["concurrency"] for r in r50_seq],
        [r["samples_per_sec"] for r in r50_seq],
        "s--",
        label="R50 FP32 Sequential",
    )
    ax.plot(
        [r["concurrency"] for r in r50_dyn],
        [r["samples_per_sec"] for r in r50_dyn],
        "s-",
        label="R50 FP32 Dynamic (max=16, d=2ms)",
    )
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Concurrency (in-flight clients)")
    ax.set_ylabel("Throughput (samples/sec)")
    ax.set_title("Throughput vs Concurrency (RTX 4060 Laptop GPU, CUDA FP32)")
    ax.legend()
    _save(fig, "01_throughput_vs_concurrency")

    # 2. P50/P95/P99 Latency vs Concurrency (ResNet-18)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    c_dyn = [r["concurrency"] for r in r18_dyn]
    ax.plot(c_dyn, [r["latency_p50_ms"] for r in r18_dyn], "o-", label="Dynamic P50")
    ax.plot(c_dyn, [r["latency_p95_ms"] for r in r18_dyn], "s-", label="Dynamic P95")
    ax.plot(c_dyn, [r["latency_p99_ms"] for r in r18_dyn], "^-", label="Dynamic P99")
    ax.plot(
        [r["concurrency"] for r in r18_seq],
        [r["latency_p50_ms"] for r in r18_seq],
        "o--",
        alpha=0.65,
        label="Sequential P50",
    )
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Concurrency")
    ax.set_ylabel("Request Latency (ms)")
    ax.set_title("ResNet-18 FP32 Request Latency Percentiles vs Concurrency")
    ax.legend()
    _save(fig, "02_latency_percentiles_vs_concurrency")

    # 3. Dynamic vs Sequential Throughput Speedup
    fig, ax = plt.subplots(figsize=(8, 4.6))
    r18_spd = [
        d["samples_per_sec"] / max(1e-6, s["samples_per_sec"])
        for s, d in zip(r18_seq, r18_dyn, strict=True)
    ]
    r50_spd = [
        d["samples_per_sec"] / max(1e-6, s["samples_per_sec"])
        for s, d in zip(r50_seq, r50_dyn, strict=True)
    ]
    ax.plot([r["concurrency"] for r in r18_seq], r18_spd, "o-", label="ResNet-18 FP32")
    ax.plot([r["concurrency"] for r in r50_seq], r50_spd, "s-", label="ResNet-50 FP32")
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1, label="Parity (1.0x)")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Concurrency")
    ax.set_ylabel("Dynamic / Sequential Throughput Speedup (x)")
    ax.set_title("Dynamic Batching Throughput Speedup vs Sequential Baseline")
    ax.legend()
    _save(fig, "03_dynamic_vs_sequential_speedup")

    # 4. Effective Batch Size Distribution (ResNet-18 Dynamic, c=32 vs c=64)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    target_rows = [r for r in r18_dyn if r["concurrency"] in {8, 16, 32, 64}]
    all_bs = sorted({int(k) for r in target_rows for k in r["batch_size_distribution"]})
    width = 0.8 / max(1, len(target_rows))
    for idx, r in enumerate(target_rows):
        total = max(1, sum(r["batch_size_distribution"].values()))
        pcts = [
            100.0
            * r["batch_size_distribution"].get(str(b), r["batch_size_distribution"].get(b, 0))
            / total
            for b in all_bs
        ]
        xs = [i + (idx - (len(target_rows) - 1) / 2.0) * width for i in range(len(all_bs))]
        ax.bar(
            xs,
            pcts,
            width=width,
            label=f"c={r['concurrency']} (avg={r['mean_effective_batch_size']})",
        )
    ax.set_xticks(list(range(len(all_bs))))
    ax.set_xticklabels([str(b) for b in all_bs])
    ax.set_xlabel("Effective Batch Size Serving Request")
    ax.set_ylabel("Share of Requests (%)")
    ax.set_title("ResNet-18 FP32 Effective Batch Size Distribution (Dynamic)")
    ax.legend()
    _save(fig, "04_effective_batch_size_distribution")

    # 5. GPU Utilization vs Concurrency
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for label, rows, style in (
        ("R18 Sequential", r18_seq, "o--"),
        ("R18 Dynamic", r18_dyn, "o-"),
        ("R50 Sequential", r50_seq, "s--"),
        ("R50 Dynamic", r50_dyn, "s-"),
    ):
        pts = [
            (r["concurrency"], r["gpu_util_mean_pct"])
            for r in rows
            if r["gpu_util_mean_pct"] is not None
        ]
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], style, label=label)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_ylim(0, 105)
    ax.set_xlabel("Concurrency")
    ax.set_ylabel("Mean NVML GPU Utilization (%)")
    ax.set_title("GPU Utilization vs Concurrency (RTX 4060 Laptop GPU)")
    ax.legend()
    _save(fig, "05_gpu_utilization_vs_concurrency")

    # 6. Queue Delay vs Throughput
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(
        [r["samples_per_sec"] for r in r18_dyn],
        [r["queue_wait_p50_ms"] for r in r18_dyn],
        "o-",
        label="R18 Queue Wait P50",
    )
    ax.plot(
        [r["samples_per_sec"] for r in r18_dyn],
        [r["queue_wait_p95_ms"] for r in r18_dyn],
        "s--",
        label="R18 Queue Wait P95",
    )
    ax.set_xlabel("Throughput (samples/sec)")
    ax.set_ylabel("Queue Wait Time (ms)")
    ax.set_title("Queue Delay vs Throughput (ResNet-18 FP32 Dynamic)")
    ax.legend()
    _save(fig, "06_queue_delay_vs_throughput")

    # 7. Batch Delay Trade-off (0, 1, 2, 5 ms)
    fig, ax1 = plt.subplots(figsize=(8, 4.6))
    delays = [r["delay_ms"] for r in r18_delay]
    l1 = ax1.plot(
        delays,
        [r["samples_per_sec"] for r in r18_delay],
        "o-",
        color="#1f77b4",
        label="Throughput (samples/sec)",
    )
    ax1.set_xlabel("max_queue_delay_ms")
    ax1.set_ylabel("Throughput (samples/sec)", color="#1f77b4")
    ax2 = ax1.twinx()
    l2 = ax2.plot(
        delays,
        [r["latency_p99_ms"] for r in r18_delay],
        "s--",
        color="#d62728",
        label="Latency P99 (ms)",
    )
    ax2.set_ylabel("Latency P99 (ms)", color="#d62728")
    lines = l1 + l2
    ax1.legend(lines, [line.get_label() for line in lines], loc="best")
    ax1.set_title("Batch Delay Trade-off (ResNet-18 FP32, c=16, max_bs=16)")
    _save(fig, "07_batch_delay_tradeoff")

    # 8. Throughput vs Tail Latency (P99)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(
        [r["latency_p99_ms"] for r in r18_seq],
        [r["samples_per_sec"] for r in r18_seq],
        "o--",
        label="R18 Sequential",
    )
    ax.plot(
        [r["latency_p99_ms"] for r in r18_dyn],
        [r["samples_per_sec"] for r in r18_dyn],
        "o-",
        label="R18 Dynamic",
    )
    ax.plot(
        [r["latency_p99_ms"] for r in r50_seq],
        [r["samples_per_sec"] for r in r50_seq],
        "s--",
        label="R50 Sequential",
    )
    ax.plot(
        [r["latency_p99_ms"] for r in r50_dyn],
        [r["samples_per_sec"] for r in r50_dyn],
        "s-",
        label="R50 Dynamic",
    )
    ax.set_xlabel("Request Latency P99 (ms)")
    ax.set_ylabel("Throughput (samples/sec)")
    ax.set_title("Throughput vs P99 Tail Latency Frontier (CUDA FP32)")
    ax.legend()
    _save(fig, "08_throughput_vs_tail_latency")

    # 9. Peak GPU Memory vs Static Batch Size
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(
        [r["static_batch_size"] for r in r18_pb],
        [r["gpu_peak_allocated_mib"] for r in r18_pb],
        "o-",
        label="R18 Peak Allocated",
    )
    ax.plot(
        [r["static_batch_size"] for r in r18_pb],
        [r["gpu_peak_reserved_mib"] for r in r18_pb],
        "o--",
        alpha=0.65,
        label="R18 Peak Reserved",
    )
    ax.plot(
        [r["static_batch_size"] for r in r50_pb],
        [r["gpu_peak_allocated_mib"] for r in r50_pb],
        "s-",
        label="R50 Peak Allocated",
    )
    ax.plot(
        [r["static_batch_size"] for r in r50_pb],
        [r["gpu_peak_reserved_mib"] for r in r50_pb],
        "s--",
        alpha=0.65,
        label="R50 Peak Reserved",
    )
    ax.set_xlabel("Batch Size")
    ax.set_ylabel("PyTorch GPU Memory (MiB)")
    ax.set_title("Peak Worker GPU Memory vs Batch Size (RTX 4060, CUDA FP32)")
    ax.legend()
    _save(fig, "09_gpu_memory_vs_batch_size")

    print(f"Generated 9 PNG+SVG charts in {CHARTS_DIR}")


if __name__ == "__main__":
    main()
