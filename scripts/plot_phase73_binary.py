"""Generate reproducible Phase 7.3 PNG and SVG charts from measured benchmark JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_PATH = Path("benchmarks/results/phase-07/phase73_binary.json")
CHARTS_DIR = Path("docs/benchmarks/charts/phase-07-3")

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 10,
    }
)

MODE_LABELS = {
    "A": "A: JSON/JSON Seq",
    "B": "B: JSON/JSON Dyn",
    "C": "C: Bin/JSON Seq",
    "D": "D: Bin/JSON Dyn",
    "E": "E: Bin/Bin Dyn",
}


def _save(fig: Any, name: str) -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHARTS_DIR / f"{name}.png")
    fig.savefig(CHARTS_DIR / f"{name}.svg")
    plt.close(fig)


def main() -> None:
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    codec = data["codec_profile"]
    rows = data["rows"]

    def _get(arch: str, mode: str) -> list[dict[str, Any]]:
        return sorted(
            [r for r in rows if r["architecture"] == arch and r["mode"] == mode],
            key=lambda r: int(r["concurrency"]),
        )

    # 1. JSON vs Binary Payload Size
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    cats = ["Input (1x3x224x224 FP32)", "Output (1x1000 FP32)"]
    j_kb = [codec["json_input_bytes"] / 1024.0, codec["server_json_output_bytes_1000"] / 1024.0]
    b_kb = [codec["binary_input_bytes"] / 1024.0, codec["server_binary_output_bytes_1000"] / 1024.0]
    xs = [0, 1]
    w = 0.34
    ax.bar([x - w / 2 for x in xs], j_kb, w, label="JSON float array")
    ax.bar([x + w / 2 for x in xs], b_kb, w, label="Binary little-endian")
    ax.set_xticks(xs)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Payload Size (KiB)")
    ax.set_yscale("log")
    ax.set_title("JSON vs Binary Tensor Payload Size (log scale)")
    ax.legend()
    _save(fig, "01_payload_size_comparison")

    # 2. Encoding and Decoding Overhead
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    scats = ["Client Encode", "Server Decode / Validate"]
    j_ms = [codec["client_json_encode_mean_ms"], codec["server_json_decode_validate_mean_ms"]]
    b_ms = [codec["client_binary_encode_mean_ms"], codec["server_binary_validate_mean_ms"]]
    ax.bar([x - w / 2 for x in xs], j_ms, w, label="JSON")
    ax.bar([x + w / 2 for x in xs], b_ms, w, label="Binary")
    ax.set_xticks(xs)
    ax.set_xticklabels(scats)
    ax.set_ylabel("Mean CPU Time (ms)")
    ax.set_yscale("log")
    ax.set_title("Client Encoding & Server Decoding Overhead (log scale)")
    ax.legend()
    _save(fig, "02_codec_overhead")

    # 3. HTTP Throughput vs Concurrency (ResNet-18 & ResNet-50)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=False)
    for ax, arch in zip(axes, ("resnet18", "resnet50"), strict=True):
        for mode in ("A", "B", "C", "D", "E"):
            mr = _get(arch, mode)
            ax.plot(
                [r["concurrency"] for r in mr],
                [r["requests_per_sec"] for r in mr],
                "o-" if mode in {"D", "E"} else "s--",
                label=MODE_LABELS[mode],
            )
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 4, 8, 16, 32])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel("Concurrency")
        ax.set_ylabel("Successful HTTP Requests/sec")
        ax.set_title(f"{arch.upper()} CUDA FP32 — HTTP Throughput")
        ax.legend(fontsize=8)
    _save(fig, "03_http_throughput_vs_concurrency")

    # 4. P50 / P95 / P99 Latency (ResNet-18 Mode E vs Mode A)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    a_r18 = _get("resnet18", "A")
    e_r18 = _get("resnet18", "E")
    ax.plot(
        [r["concurrency"] for r in a_r18],
        [r["latency_p50_ms"] for r in a_r18],
        "o--",
        label="Mode A (JSON Seq) P50",
    )
    ax.plot(
        [r["concurrency"] for r in e_r18],
        [r["latency_p50_ms"] for r in e_r18],
        "o-",
        label="Mode E (Bin/Bin Dyn) P50",
    )
    ax.plot(
        [r["concurrency"] for r in e_r18],
        [r["latency_p95_ms"] for r in e_r18],
        "s-",
        label="Mode E P95",
    )
    ax.plot(
        [r["concurrency"] for r in e_r18],
        [r["latency_p99_ms"] for r in e_r18],
        "^-",
        label="Mode E P99",
    )
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 4, 8, 16, 32])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_yscale("log")
    ax.set_xlabel("Concurrency")
    ax.set_ylabel("HTTP Latency (ms, log scale)")
    ax.set_title("ResNet-18 HTTP Latency Percentiles: Mode E vs Mode A")
    ax.legend()
    _save(fig, "04_http_latency_percentiles")

    # 5. Effective Batch Size
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for arch, style in (("resnet18", "o-"), ("resnet50", "s-")):
        for mode in ("B", "D", "E"):
            mr = _get(arch, mode)
            ax.plot(
                [r["concurrency"] for r in mr],
                [r["mean_effective_batch_size"] for r in mr],
                style if mode != "B" else "--",
                label=f"{arch} {MODE_LABELS[mode]}",
            )
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 4, 8, 16, 32])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Concurrency")
    ax.set_ylabel("Mean Effective Batch Size")
    ax.set_title("Effective Dynamic Batch Size Under Authenticated HTTP")
    ax.legend(fontsize=8)
    _save(fig, "05_effective_batch_size")

    # 6. GPU Utilization
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for arch in ("resnet18", "resnet50"):
        for mode in ("A", "C", "E"):
            mr = [r for r in _get(arch, mode) if r["gpu_util_mean_pct"] is not None]
            if mr:
                ax.plot(
                    [r["concurrency"] for r in mr],
                    [r["gpu_util_mean_pct"] for r in mr],
                    "o-" if mode == "E" else "s--",
                    label=f"{arch} {MODE_LABELS[mode]}",
                )
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 4, 8, 16, 32])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_ylim(0, 105)
    ax.set_xlabel("Concurrency")
    ax.set_ylabel("Mean NVML GPU Utilization (%)")
    ax.set_title("GPU Utilization vs Concurrency (HTTP Modes A, C, E)")
    ax.legend(fontsize=8)
    _save(fig, "06_gpu_utilization")

    # 7. End-to-End Speedup (Mode E / Mode A)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for arch in ("resnet18", "resnet50"):
        ar = _get(arch, "A")
        er = _get(arch, "E")
        spd = [
            e["requests_per_sec"] / max(1e-6, a["requests_per_sec"])
            for a, e in zip(ar, er, strict=True)
        ]
        ax.plot([r["concurrency"] for r in ar], spd, "o-", label=f"{arch.upper()} Mode E / Mode A")
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 4, 8, 16, 32])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Concurrency")
    ax.set_ylabel("HTTP Throughput Speedup (x)")
    ax.set_title("End-to-End HTTP Speedup: Binary + Dynamic vs JSON + Sequential")
    ax.legend()
    _save(fig, "07_end_to_end_speedup")

    print(f"Generated 7 PNG+SVG charts in {CHARTS_DIR}")


if __name__ == "__main__":
    main()
