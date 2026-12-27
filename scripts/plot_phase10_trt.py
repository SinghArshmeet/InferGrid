"""Generate publication-quality PNG + SVG charts for Phase 10 TensorRT evaluation."""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path("benchmarks/results/phase-10")
EVAL_DIR = Path("evaluation/results")
CHART_DIR = Path("docs/benchmarks/charts/phase-10")

COLORS = {
    "pt_fp32": "#4C72B0",
    "pt_fp16": "#64B5CD",
    "ort_fp32": "#DD8452",
    "trt_fp32_strict": "#55A868",
    "trt_fp32_tf32": "#2ca02c",
    "trt_fp16_mixed": "#C44E52",
    "trt_fp16_pure": "#8172B3",
}


def _save(fig: plt.Figure, stem: str) -> None:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(CHART_DIR / f"{stem}.png", dpi=150)
    fig.savefig(CHART_DIR / f"{stem}.svg")
    plt.close(fig)


def _median_by_key(rows: list[dict[str, Any]], label: str, bs: int, field: str) -> float:
    vals = [float(r[field]) for r in rows if r["label"] == label and int(r["batch_size"]) == bs]
    return float(statistics.median(vals)) if vals else 0.0


def main() -> int:
    builds = json.loads((RESULTS_DIR / "engine_builds.json").read_text(encoding="utf-8"))
    num = json.loads((RESULTS_DIR / "numerical_matrix.json").read_text(encoding="utf-8"))
    bench = json.loads((RESULTS_DIR / "three_backend_bench.json").read_text(encoding="utf-8"))
    eval_sum = json.loads((RESULTS_DIR / "imagenetv2_trt_summary.json").read_text(encoding="utf-8"))

    rows1 = bench["experiment_1_model_only"]["rows"]
    load_times = bench["experiment_1_model_only"]["load_times"]
    bss = [1, 2, 4, 8, 16, 32]

    # 1. Three-backend latency comparison (BS=1 & BS=32, R18 & R50)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    keys = [
        ("pt_fp32", "PT FP32"),
        ("ort_fp32", "ORT FP32"),
        ("trt_fp32_strict", "TRT FP32\nstrict"),
        ("trt_fp32_tf32", "TRT TF32"),
        ("trt_fp16_mixed", "TRT FP16\nmixed"),
        ("trt_fp16_pure", "TRT FP16\npure"),
    ]
    for ax, arch in zip(axes, ("resnet18", "resnet50"), strict=True):
        vals = [_median_by_key(rows1, f"{arch}_{k}", 1, "total_p50_ms") for k, _ in keys]
        bars = ax.bar([lbl for _, lbl in keys], vals, color=[COLORS[k] for k, _ in keys])
        ax.set_title(f"{arch.upper()} — BS=1 End-to-End Backend Latency (ms)")
        ax.set_ylabel("Median Total Latency (ms)")
        ax.grid(axis="y", alpha=0.3)
        for bar, v in zip(bars, vals, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    _save(fig, "01_latency_bs1_three_backend")

    # 2. Throughput vs Batch Size
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, arch in zip(axes, ("resnet18", "resnet50"), strict=True):
        for k, lbl in keys:
            ys = [_median_by_key(rows1, f"{arch}_{k}", bs, "total_sps") for bs in bss]
            ax.plot(bss, ys, marker="o", label=lbl.replace("\n", " "), color=COLORS[k])
        ax.set_title(f"{arch.upper()} — Throughput vs Batch Size")
        ax.set_xlabel("Batch Size")
        ax.set_ylabel("Samples / sec")
        ax.set_xticks(bss)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    _save(fig, "02_throughput_vs_batch_size")

    # 3. TRT Speedup vs PyTorch FP32 & ORT FP32
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, arch in zip(axes, ("resnet18", "resnet50"), strict=True):
        pt_base = [_median_by_key(rows1, f"{arch}_pt_fp32", bs, "total_sps") for bs in bss]
        ort_base = [_median_by_key(rows1, f"{arch}_ort_fp32", bs, "total_sps") for bs in bss]
        for tk, tlbl, base, _bname, ls in (
            ("trt_fp32_strict", "TRT FP32 strict vs PT", pt_base, "PT", "-"),
            ("trt_fp16_mixed", "TRT FP16 mixed vs PT", pt_base, "PT", "--"),
            ("trt_fp32_strict", "TRT FP32 strict vs ORT", ort_base, "ORT", ":"),
        ):
            ys = [
                _median_by_key(rows1, f"{arch}_{tk}", bs, "total_sps") / max(b, 1e-6)
                for bs, b in zip(bss, base, strict=True)
            ]
            ax.plot(bss, ys, marker="s", linestyle=ls, label=tlbl)
        ax.axhline(1.0, color="gray", linestyle="-.", linewidth=0.9)
        ax.set_title(f"{arch.upper()} — TensorRT Speedup Ratio")
        ax.set_xlabel("Batch Size")
        ax.set_ylabel("Speedup (x)")
        ax.set_xticks(bss)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    _save(fig, "03_trt_speedup_ratios")

    # 4. FP32 vs FP16 Breakdown (H2D / Exec / D2H) at BS=16
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, arch in zip(axes, ("resnet18", "resnet50"), strict=True):
        sub_keys = [
            ("pt_fp32", "PT FP32"),
            ("ort_fp32", "ORT FP32"),
            ("trt_fp32_strict", "TRT FP32"),
            ("trt_fp16_mixed", "TRT FP16m"),
            ("trt_fp16_pure", "TRT FP16p"),
        ]
        labels = [lbl for _, lbl in sub_keys]
        h2d = np.array(
            [_median_by_key(rows1, f"{arch}_{k}", 16, "h2d_p50_ms") for k, _ in sub_keys]
        )
        exe = np.array(
            [_median_by_key(rows1, f"{arch}_{k}", 16, "exec_p50_ms") for k, _ in sub_keys]
        )
        d2h = np.array(
            [_median_by_key(rows1, f"{arch}_{k}", 16, "d2h_p50_ms") for k, _ in sub_keys]
        )
        ax.bar(labels, h2d, label="H2D")
        ax.bar(labels, exe, bottom=h2d, label="GPU Exec")
        ax.bar(labels, d2h, bottom=h2d + exe, label="D2H")
        ax.set_title(f"{arch.upper()} — BS=16 Latency Stage Breakdown (ms)")
        ax.set_ylabel("Median Stage Latency (ms)")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    _save(fig, "04_stage_breakdown_bs16")

    # 5. Compile time vs Cached Load time
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    bnames = [
        "resnet18_fp32_strict",
        "resnet18_fp32_tf32",
        "resnet18_fp16_mixed",
        "resnet18_fp16_pure",
        "resnet50_fp32_strict",
        "resnet50_fp32_tf32",
        "resnet50_fp16_mixed",
        "resnet50_fp16_pure",
    ]
    short = [
        b.replace("resnet", "R").replace("_strict", "").replace("_mixed", "m").replace("_pure", "p")
        for b in bnames
    ]
    axes[0].bar(short, [float(builds[b]["build_duration_s"]) for b in bnames], color="#4C72B0")
    axes[0].set_title("Offline TensorRT Engine Build Time (s)")
    axes[0].set_ylabel("Seconds")
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].grid(axis="y", alpha=0.3)

    lkeys = [
        "resnet18_pt_fp32",
        "resnet18_ort_fp32",
        "resnet18_trt_fp32_strict",
        "resnet18_trt_fp16_mixed",
        "resnet50_pt_fp32",
        "resnet50_ort_fp32",
        "resnet50_trt_fp32_strict",
        "resnet50_trt_fp16_mixed",
    ]
    lshort = [k.replace("resnet", "R").replace("_strict", "").replace("_mixed", "m") for k in lkeys]
    axes[1].bar(lshort, [float(load_times[k]["load_ms"]) for k in lkeys], color="#55A868")
    axes[1].set_title("Cached Model / Engine Load Time (ms)")
    axes[1].set_ylabel("Milliseconds")
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].grid(axis="y", alpha=0.3)
    _save(fig, "05_compile_vs_load_time")

    # 6. Dynamic vs Fixed Profile Comparison (ResNet-18 FP32 strict)
    profs = bench["experiment_2_profiles"]
    fig, ax = plt.subplots(figsize=(9, 5))
    for plabel in (
        "resnet18_fp32_strict",
        "resnet18_fp32_opt4",
        "resnet18_fp32_opt8",
        "resnet18_fp32_fixed1",
        "resnet18_fp32_fixed16",
    ):
        sub = [p for p in profs if p["profile_label"] == plabel]
        ax.plot(
            [p["batch_size"] for p in sub],
            [p["total_sps"] for p in sub],
            marker="o",
            label=plabel.replace("resnet18_fp32_", ""),
        )
    ax.set_title("ResNet-18 FP32 Strict — Dynamic vs Fixed Optimization Profiles")
    ax.set_xlabel("Batch Size")
    ax.set_ylabel("Throughput (samples/sec)")
    ax.set_xticks(bss)
    ax.grid(alpha=0.3)
    ax.legend()
    _save(fig, "06_dynamic_vs_fixed_profiles")

    # 7. Worker IPC & Dynamic Batching vs Authenticated HTTP Throughput
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    wrows = bench["experiment_3_worker_batching"]["rows"]
    for lb, mk in (
        ("resnet18_pt_fp32", "o"),
        ("resnet18_ort_fp32", "s"),
        ("resnet18_trt_fp32_strict", "^"),
        ("resnet18_trt_fp16_mixed", "D"),
    ):
        sub = [r for r in wrows if r["label"] == lb and r["batching"]]
        axes[0].plot(
            [r["concurrency"] for r in sub],
            [r["rps"] for r in sub],
            marker=mk,
            label=lb.replace("resnet18_", ""),
        )
    axes[0].set_title("Worker IPC + Dynamic Batching RPS (ResNet-18)")
    axes[0].set_xlabel("Concurrency")
    axes[0].set_ylabel("Requests / sec")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    hrows = bench["experiment_4_http_binary"]["rows"]
    for lb in sorted({r["label"] for r in hrows}):
        sub = sorted([r for r in hrows if r["label"] == lb], key=lambda x: x["concurrency"])
        axes[1].plot([r["concurrency"] for r in sub], [r["rps"] for r in sub], marker="o", label=lb)
    axes[1].set_title("Authenticated Binary HTTP RPS (Live PG16 + Redis 7)")
    axes[1].set_xlabel("Concurrency")
    axes[1].set_ylabel("Requests / sec")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=7)
    _save(fig, "07_worker_vs_http_rps")

    # 8. Tail Latency (P50 / P95 / P99) at c=32 HTTP
    fig, ax = plt.subplots(figsize=(10, 5))
    h32 = [r for r in hrows if r["concurrency"] == 32]
    if h32:
        x = np.arange(len(h32))
        w = 0.25
        ax.bar(x - w, [r["p50_ms"] for r in h32], width=w, label="P50")
        ax.bar(x, [r["p95_ms"] for r in h32], width=w, label="P95")
        ax.bar(x + w, [r["p99_ms"] for r in h32], width=w, label="P99")
        ax.set_xticks(x)
        ax.set_xticklabels([r["label"] for r in h32], rotation=20, ha="right", fontsize=8)
        ax.set_title("Authenticated Binary HTTP Tail Latency at c=32 (ms)")
        ax.set_ylabel("Latency (ms)")
        ax.grid(axis="y", alpha=0.3)
        ax.legend()
    _save(fig, "08_http_tail_latency_c32")

    # 9. Numerical Max Abs Error across Backends (ResNet-18 & ResNet-50)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, arch in zip(axes, ("resnet18", "resnet50"), strict=True):
        cfgs = [
            "pytorch_cuda_fp32",
            "ort_cuda_fp32",
            "trt_cuda_fp32_strict",
            "trt_cuda_fp32_tf32",
            "trt_cuda_fp16_mixed",
            "trt_cuda_fp16_pure",
        ]
        for c in cfgs:
            sub = sorted(
                [r for r in num if r["arch"] == arch and r["config"] == c],
                key=lambda x: x["batch_size"],
            )
            if sub:
                ax.plot(
                    [r["batch_size"] for r in sub],
                    [max(r["max_abs"], 1e-9) for r in sub],
                    marker="o",
                    label=c,
                )
        ax.axhline(1e-5, color="green", linestyle="--", linewidth=0.9, label="FP32 atol=1e-5")
        ax.axhline(1e-2, color="red", linestyle=":", linewidth=0.9, label="FP16 atol=1e-2")
        ax.set_yscale("log")
        ax.set_title(f"{arch.upper()} — Max Abs Error vs PyTorch CPU FP32")
        ax.set_xlabel("Batch Size")
        ax.set_ylabel("Max Absolute Error (log)")
        ax.set_xticks(bss)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    _save(fig, "09_numerical_error_vs_bs")

    # 10. GPU Engine/Context/IO Memory Accounting vs File Size
    fig, ax = plt.subplots(figsize=(10, 5))
    tkeys = [k for k in lkeys if "trt" in k]
    x = np.arange(len(tkeys))
    eng_mib = [float(load_times[k]["engine_device_mib"] or 0.0) for k in tkeys]
    ctx_mib = [float(load_times[k]["context_device_mib"] or 0.0) for k in tkeys]
    io_mib = [float(load_times[k]["io_buffer_mib"] or 0.0) for k in tkeys]
    ax.bar(x, eng_mib, label="Engine Device Mem")
    ax.bar(x, ctx_mib, bottom=eng_mib, label="Context Device Mem")
    ax.bar(x, io_mib, bottom=np.array(eng_mib) + np.array(ctx_mib), label="I/O Buffers (PT-owned)")
    ax.set_xticks(x)
    ax.set_xticklabels([k.replace("resnet", "R").replace("_trt_", " ") for k in tkeys])
    ax.set_title("TensorRT 11.5 Explicit GPU Memory Accounting (MiB)")
    ax.set_ylabel("MiB")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    _save(fig, "10_trt_memory_accounting")

    # 11. ImageNetV2 Top-1 Accuracy vs BS=32 Throughput
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, arch, base_runs in (
        (
            axes[0],
            "resnet18",
            [
                ("r18_cuda_fp32_full", "resnet18_pt_fp32", "PT FP32"),
                ("r18_ort_cuda_fp32_full", "resnet18_ort_fp32", "ORT FP32"),
                ("r18_trt_cuda_fp32_full", "resnet18_trt_fp32_strict", "TRT FP32"),
                ("r18_trt_cuda_fp16_mixed_full", "resnet18_trt_fp16_mixed", "TRT FP16m"),
                ("r18_trt_cuda_fp16_pure_full", "resnet18_trt_fp16_pure", "TRT FP16p"),
            ],
        ),
        (
            axes[1],
            "resnet50",
            [
                ("r50_cuda_fp32_full", "resnet50_pt_fp32", "PT FP32"),
                ("r50_ort_cuda_fp32_full", "resnet50_ort_fp32", "ORT FP32"),
                ("r50_trt_cuda_fp32_full", "resnet50_trt_fp32_strict", "TRT FP32"),
                ("r50_trt_cuda_fp16_mixed_full", "resnet50_trt_fp16_mixed", "TRT FP16m"),
                ("r50_trt_cuda_fp16_pure_full", "resnet50_trt_fp16_pure", "TRT FP16p"),
            ],
        ),
    ):
        for rdir, bkey, lbl in base_runs:
            if rdir in eval_sum:
                acc = float(eval_sum[rdir]["metrics"]["classification"]["top1_accuracy"]) * 100.0
            else:
                mf = EVAL_DIR / rdir / "metrics.json"
                if not mf.is_file():
                    continue
                acc = float(json.loads(mf.read_text())["classification"]["top1_accuracy"]) * 100.0
            sps = _median_by_key(rows1, bkey, 32, "total_sps")
            ax.scatter([sps], [acc], s=100, label=f"{lbl} ({acc:.2f}%)")
            ax.annotate(lbl, (sps, acc), xytext=(5, 5), textcoords="offset points", fontsize=8)
        ax.set_title(f"{arch.upper()} — ImageNetV2 Top-1 Accuracy vs BS=32 Throughput")
        ax.set_xlabel("Model Throughput at BS=32 (samples/sec)")
        ax.set_ylabel("ImageNetV2 Top-1 Accuracy (%)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    _save(fig, "11_accuracy_vs_throughput")

    # 12. Energy Efficiency (samples/sec per Watt) from NVML rep 0
    fig, ax = plt.subplots(figsize=(10, 5))
    ekeys = [
        "resnet18_pt_fp32",
        "resnet18_ort_fp32",
        "resnet18_trt_fp32_strict",
        "resnet18_trt_fp16_mixed",
        "resnet50_pt_fp32",
        "resnet50_ort_fp32",
        "resnet50_trt_fp32_strict",
        "resnet50_trt_fp16_mixed",
    ]
    effs = []
    for k in ekeys:
        sub = [r for r in rows1 if r["label"] == k and r["batch_size"] == 32 and r["rep"] == 0]
        pw = sub[0]["nvml"].get("power_mean_w") if sub else None
        sps = sub[0]["total_sps"] if sub else 0.0
        effs.append((sps / pw) if (pw and pw > 0) else 0.0)
    ax.bar(
        [k.replace("resnet", "R").replace("_strict", "").replace("_mixed", "m") for k in ekeys],
        effs,
        color="#2ca02c",
    )
    ax.set_title("BS=32 Measured Energy Efficiency (samples/sec per Watt, NVML)")
    ax.set_ylabel("Samples / Joule")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.3)
    _save(fig, "12_energy_efficiency_bs32")

    print(f"Generated 12 PNG+SVG chart pairs in {CHART_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
