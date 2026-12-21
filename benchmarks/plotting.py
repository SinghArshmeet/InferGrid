"""Publication-quality matplotlib visualizations for measured benchmark data."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from benchmarks.config import ExperimentStatus
from benchmarks.runner import ExperimentRecord, SuiteResult

_SERIES_COLORS: dict[str, str] = {
    "cpu_fp32": "#4C78A8",
    "cuda_fp32": "#F58518",
    "cuda_fp16": "#54A24B",
}


def _completed(experiments: list[ExperimentRecord]) -> list[ExperimentRecord]:
    return [
        e
        for e in experiments
        if e.status == ExperimentStatus.COMPLETED.value and e.latency_stats is not None
    ]


def _save_fig(fig: Any, out_dir: Path, name: str) -> list[Path]:
    import matplotlib.pyplot as plt

    paths: list[Path] = []
    for ext in ("png", "svg"):
        p = out_dir / f"{name}.{ext}"
        fig.savefig(p, dpi=180, bbox_inches="tight")
        paths.append(p)
    plt.close(fig)
    return paths


def generate_charts(result: SuiteResult, charts_dir: Path) -> list[Path]:
    """Generate PNG and SVG benchmark charts strictly from measured data points."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    charts_dir.mkdir(parents=True, exist_ok=True)
    completed = _completed(result.experiments)
    if not completed:
        return []

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "figure.facecolor": "white",
        }
    )

    models = sorted({e.model for e in completed})
    generated: list[Path] = []

    # 1. Batch size vs median latency (model_only)
    fig, axes = plt.subplots(1, len(models), figsize=(6.2 * len(models), 4.4), squeeze=False)
    for col, model in enumerate(models):
        ax = axes[0, col]
        subset = [e for e in completed if e.model == model and e.mode == "model_only"]
        for series in ("cpu_fp32", "cuda_fp32", "cuda_fp16"):
            pts = sorted(
                (e for e in subset if f"{e.device}_{e.precision}" == series),
                key=lambda x: x.batch_size,
            )
            if pts:
                ax.plot(
                    [p.batch_size for p in pts],
                    [p.latency_stats["median_ms"] for p in pts if p.latency_stats],
                    marker="o",
                    label=series.upper().replace("_", " "),
                    color=_SERIES_COLORS[series],
                )
        ax.set_title(f"{model} — Median Latency (Model-Only)")
        ax.set_xlabel("Batch Size")
        ax.set_ylabel("Median Latency (ms)")
        ax.set_yscale("log")
        ax.legend()
    fig.tight_layout()
    generated.extend(_save_fig(fig, charts_dir, "01_batch_size_vs_median_latency"))

    # 2. Batch size vs throughput (model_only)
    fig, axes = plt.subplots(1, len(models), figsize=(6.2 * len(models), 4.4), squeeze=False)
    for col, model in enumerate(models):
        ax = axes[0, col]
        subset = [e for e in completed if e.model == model and e.mode == "model_only"]
        for series in ("cpu_fp32", "cuda_fp32", "cuda_fp16"):
            pts = sorted(
                (e for e in subset if f"{e.device}_{e.precision}" == series),
                key=lambda x: x.batch_size,
            )
            if pts:
                ax.plot(
                    [p.batch_size for p in pts],
                    [p.samples_per_second for p in pts],
                    marker="o",
                    label=series.upper().replace("_", " "),
                    color=_SERIES_COLORS[series],
                )
        ax.set_title(f"{model} — Throughput (Model-Only)")
        ax.set_xlabel("Batch Size")
        ax.set_ylabel("Samples / Second (sequential)")
        ax.legend()
    fig.tight_layout()
    generated.extend(_save_fig(fig, charts_dir, "02_batch_size_vs_throughput"))

    # 3. CPU vs GPU speedup (model_only)
    comps_mo = [c for c in result.comparisons if c["mode"] == "model_only"]
    if comps_mo:
        fig, axes = plt.subplots(1, len(models), figsize=(6.2 * len(models), 4.4), squeeze=False)
        for col, model in enumerate(models):
            ax = axes[0, col]
            comp_pts = sorted(
                (c for c in comps_mo if c["model"] == model),
                key=lambda x: x["batch_size"],
            )
            for field_name, label, color in (
                ("speedup_cuda_fp32_vs_cpu", "CUDA FP32 / CPU", _SERIES_COLORS["cuda_fp32"]),
                ("speedup_cuda_fp16_vs_cpu", "CUDA FP16 / CPU", _SERIES_COLORS["cuda_fp16"]),
            ):
                valid = [
                    (p["batch_size"], p[field_name]) for p in comp_pts if p[field_name] is not None
                ]
                if valid:
                    ax.plot(
                        [v[0] for v in valid],
                        [v[1] for v in valid],
                        marker="o",
                        label=label,
                        color=color,
                    )
            ax.axhline(1.0, color="#666666", linestyle="--", linewidth=1.0, label="Parity (1x)")
            ax.set_title(f"{model} — Speedup vs CPU FP32 (Model-Only)")
            ax.set_xlabel("Batch Size")
            ax.set_ylabel("Speedup (x)")
            ax.legend()
        fig.tight_layout()
        generated.extend(_save_fig(fig, charts_dir, "03_cpu_vs_gpu_speedup"))

    # 4. FP32 vs FP16 GPU throughput (model_only)
    fig, axes = plt.subplots(1, len(models), figsize=(6.2 * len(models), 4.4), squeeze=False)
    for col, model in enumerate(models):
        ax = axes[0, col]
        subset = [
            e
            for e in completed
            if e.model == model and e.mode == "model_only" and e.device == "cuda"
        ]
        batch_sizes = sorted({e.batch_size for e in subset})
        if not batch_sizes:
            continue
        fp32_map = {e.batch_size: e.samples_per_second for e in subset if e.precision == "fp32"}
        fp16_map = {e.batch_size: e.samples_per_second for e in subset if e.precision == "fp16"}
        x = list(range(len(batch_sizes)))
        width = 0.36
        if fp32_map:
            ax.bar(
                [i - width / 2 for i in x if batch_sizes[i] in fp32_map],
                [fp32_map[b] for b in batch_sizes if b in fp32_map],
                width=width,
                label="CUDA FP32",
                color=_SERIES_COLORS["cuda_fp32"],
            )
        if fp16_map:
            ax.bar(
                [i + width / 2 for i in x if batch_sizes[i] in fp16_map],
                [fp16_map[b] for b in batch_sizes if b in fp16_map],
                width=width,
                label="CUDA FP16",
                color=_SERIES_COLORS["cuda_fp16"],
            )
        ax.set_xticks(x)
        ax.set_xticklabels([str(b) for b in batch_sizes])
        ax.set_title(f"{model} — CUDA FP32 vs FP16 Throughput")
        ax.set_xlabel("Batch Size")
        ax.set_ylabel("Samples / Second (sequential)")
        ax.legend()
    fig.tight_layout()
    generated.extend(_save_fig(fig, charts_dir, "04_fp32_vs_fp16_throughput"))

    # 5. Batch size vs GPU peak allocated & reserved memory (model_only)
    gpu_mem = [
        e
        for e in completed
        if e.device == "cuda" and e.mode == "model_only" and e.process_gpu_memory is not None
    ]
    if gpu_mem:
        fig, axes = plt.subplots(1, len(models), figsize=(6.2 * len(models), 4.4), squeeze=False)
        for col, model in enumerate(models):
            ax = axes[0, col]
            for prec, color in (
                ("fp32", _SERIES_COLORS["cuda_fp32"]),
                ("fp16", _SERIES_COLORS["cuda_fp16"]),
            ):
                pts = sorted(
                    (e for e in gpu_mem if e.model == model and e.precision == prec),
                    key=lambda x: x.batch_size,
                )
                if pts:
                    bs = [p.batch_size for p in pts]
                    alloc = [
                        p.process_gpu_memory["peak_allocated_mib"]
                        for p in pts
                        if p.process_gpu_memory
                    ]
                    resv = [
                        p.process_gpu_memory["peak_reserved_mib"]
                        for p in pts
                        if p.process_gpu_memory
                    ]
                    ax.plot(bs, alloc, marker="o", label=f"{prec.upper()} Peak Alloc", color=color)
                    ax.plot(
                        bs,
                        resv,
                        marker="s",
                        linestyle="--",
                        alpha=0.75,
                        label=f"{prec.upper()} Peak Reserved",
                        color=color,
                    )
            ax.set_title(f"{model} — Process GPU Memory (PyTorch Allocator)")
            ax.set_xlabel("Batch Size")
            ax.set_ylabel("Memory (MiB)")
            ax.legend()
        fig.tight_layout()
        generated.extend(_save_fig(fig, charts_dir, "05_batch_size_vs_gpu_memory"))

    # 6. Latency distribution (batch size 1 & largest common batch, model_only)
    fig, axes = plt.subplots(1, len(models), figsize=(6.8 * len(models), 4.6), squeeze=False)
    for col, model in enumerate(models):
        ax = axes[0, col]
        subset = [
            e
            for e in completed
            if e.model == model and e.mode == "model_only" and e.raw_latencies_ms
        ]
        if not subset:
            continue
        chosen_bs = sorted({e.batch_size for e in subset})
        pick = [chosen_bs[0]] if len(chosen_bs) == 1 else [chosen_bs[0], chosen_bs[-1]]
        labels: list[str] = []
        data: list[list[float]] = []
        for batch_val in pick:
            for series in ("cpu_fp32", "cuda_fp32", "cuda_fp16"):
                match = next(
                    (
                        e
                        for e in subset
                        if e.batch_size == batch_val and f"{e.device}_{e.precision}" == series
                    ),
                    None,
                )
                if match:
                    labels.append(f"{series.upper().replace('_', ' ')}\nbs={batch_val}")
                    data.append(match.raw_latencies_ms)
        if data:
            ax.boxplot(data, tick_labels=labels, showfliers=False)
            ax.set_yscale("log")
            ax.set_title(f"{model} — Latency Distribution (Model-Only)")
            ax.set_ylabel("Latency (ms, log scale)")
            ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    generated.extend(_save_fig(fig, charts_dir, "06_latency_distribution"))

    # 7. Model-only vs end-to-end latency on CUDA
    modes_present = {e.mode for e in completed if e.device == "cuda"}
    if {"model_only", "end_to_end"}.issubset(modes_present):
        fig, axes = plt.subplots(1, len(models), figsize=(6.4 * len(models), 4.4), squeeze=False)
        for col, model in enumerate(models):
            ax = axes[0, col]
            grouped: dict[tuple[str, str], list[ExperimentRecord]] = defaultdict(list)
            for e in completed:
                if e.model == model and e.device == "cuda":
                    grouped[(e.precision, e.mode)].append(e)
            for (prec, mode), pts in sorted(grouped.items()):
                pts_sorted = sorted(pts, key=lambda x: x.batch_size)
                style = "-" if mode == "model_only" else "--"
                marker = "o" if mode == "model_only" else "s"
                ax.plot(
                    [p.batch_size for p in pts_sorted],
                    [p.latency_stats["median_ms"] for p in pts_sorted if p.latency_stats],
                    linestyle=style,
                    marker=marker,
                    color=_SERIES_COLORS[f"cuda_{prec}"],
                    label=f"CUDA {prec.upper()} ({mode.replace('_', '-')})",
                )
            ax.set_title(f"{model} — Model-Only vs End-to-End (CUDA)")
            ax.set_xlabel("Batch Size")
            ax.set_ylabel("Median Latency (ms)")
            ax.legend()
        fig.tight_layout()
        generated.extend(_save_fig(fig, charts_dir, "07_model_only_vs_end_to_end"))

    return generated
