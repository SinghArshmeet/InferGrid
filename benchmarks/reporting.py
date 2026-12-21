"""JSON, CSV, and Markdown reporting utilities for benchmark suites."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from benchmarks.runner import SuiteResult

SUMMARY_COLUMNS: tuple[str, ...] = (
    "run_id",
    "model",
    "weights_id",
    "pretrained_loaded",
    "parameter_count",
    "weight_size_mib",
    "device",
    "precision",
    "mode",
    "batch_size",
    "status",
    "reason",
    "timing_method",
    "throughput_type",
    "allow_tf32",
    "cpu_threads",
    "warmup_iterations",
    "measured_iterations",
    "repetitions",
    "sample_count",
    "cold_start_load_ms",
    "cold_start_first_inference_ms",
    "min_ms",
    "max_ms",
    "mean_ms",
    "median_ms",
    "p90_ms",
    "p95_ms",
    "p99_ms",
    "p99_exploratory",
    "std_ms",
    "cv",
    "samples_per_second",
    "batches_per_second",
    "proc_peak_alloc_mib",
    "proc_peak_reserved_mib",
    "nvml_used_after_mib",
    "nvml_free_after_mib",
    "nvml_gpu_util_after_pct",
    "nvml_temp_after_c",
    "sys_ram_used_mib",
)


def _ensure_unique_dir(base: Path, run_id: str) -> Path:
    candidate = base / run_id
    if not candidate.exists():
        candidate.mkdir(parents=True, exist_ok=False)
        return candidate
    counter = 1
    while (base / f"{run_id}_{counter}").exists():
        counter += 1
    unique = base / f"{run_id}_{counter}"
    unique.mkdir(parents=True, exist_ok=False)
    return unique


def _fmt_num(val: Any, digits: int = 3) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, float):
        return f"{val:.{digits}f}"
    return str(val)


def suite_to_dict(result: SuiteResult) -> dict[str, Any]:
    """Serialize a ``SuiteResult`` into a JSON-compatible dictionary."""
    return {
        "run_id": result.run_id,
        "timestamp_utc": result.timestamp_utc,
        "completed": result.completed,
        "interrupted": result.interrupted,
        "config": result.config,
        "hardware": result.hardware,
        "warnings": result.warnings,
        "experiments": [asdict(exp) for exp in result.experiments],
        "correctness": [asdict(corr) for corr in result.correctness],
        "comparisons": result.comparisons,
    }


def write_json_results(result: SuiteResult, path: Path) -> None:
    """Write full structured benchmark results (including raw timings) to JSON."""
    payload = suite_to_dict(result)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_summary_csv(result: SuiteResult, path: Path) -> None:
    """Write flattened experiment summary rows to CSV."""
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        for exp in result.experiments:
            stats = exp.latency_stats or {}
            proc = exp.process_gpu_memory or {}
            nvml = exp.nvml_after or {}
            sys_mem = exp.system_memory_after or {}
            writer.writerow(
                {
                    "run_id": result.run_id,
                    "model": exp.model,
                    "weights_id": exp.weights_id,
                    "pretrained_loaded": exp.pretrained_loaded,
                    "parameter_count": exp.parameter_count,
                    "weight_size_mib": exp.weight_size_mib,
                    "device": exp.device,
                    "precision": exp.precision,
                    "mode": exp.mode,
                    "batch_size": exp.batch_size,
                    "status": exp.status,
                    "reason": exp.reason or "",
                    "timing_method": exp.timing_method or "",
                    "throughput_type": exp.throughput_type,
                    "allow_tf32": exp.allow_tf32,
                    "cpu_threads": exp.cpu_threads,
                    "warmup_iterations": exp.warmup_iterations,
                    "measured_iterations": exp.measured_iterations,
                    "repetitions": exp.repetitions,
                    "sample_count": stats.get("count", ""),
                    "cold_start_load_ms": exp.cold_start_load_ms,
                    "cold_start_first_inference_ms": exp.cold_start_first_inference_ms,
                    "min_ms": stats.get("min_ms", ""),
                    "max_ms": stats.get("max_ms", ""),
                    "mean_ms": stats.get("mean_ms", ""),
                    "median_ms": stats.get("median_ms", ""),
                    "p90_ms": stats.get("p90_ms", ""),
                    "p95_ms": stats.get("p95_ms", ""),
                    "p99_ms": stats.get("p99_ms", ""),
                    "p99_exploratory": stats.get("p99_exploratory", ""),
                    "std_ms": stats.get("std_ms", ""),
                    "cv": stats.get("cv", ""),
                    "samples_per_second": exp.samples_per_second,
                    "batches_per_second": exp.batches_per_second,
                    "proc_peak_alloc_mib": proc.get("peak_allocated_mib", ""),
                    "proc_peak_reserved_mib": proc.get("peak_reserved_mib", ""),
                    "nvml_used_after_mib": nvml.get("used_mib", ""),
                    "nvml_free_after_mib": nvml.get("free_mib", ""),
                    "nvml_gpu_util_after_pct": nvml.get("gpu_util_pct", ""),
                    "nvml_temp_after_c": nvml.get("temperature_c", ""),
                    "sys_ram_used_mib": sys_mem.get("used_mib", ""),
                }
            )


def write_correctness_csv(result: SuiteResult, path: Path) -> None:
    """Write numerical correctness results to CSV."""
    columns = (
        "model",
        "batch_size",
        "reference_label",
        "candidate_label",
        "max_abs_error",
        "mean_abs_error",
        "max_rel_error",
        "mean_rel_error",
        "cosine_similarity",
        "top1_agreement",
        "top5_overlap",
        "has_nan",
        "has_inf",
        "passed",
        "failure_reasons",
    )
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for corr in result.correctness:
            writer.writerow(
                {
                    "model": corr.model,
                    "batch_size": corr.batch_size,
                    "reference_label": corr.reference_label,
                    "candidate_label": corr.candidate_label,
                    "max_abs_error": corr.max_abs_error,
                    "mean_abs_error": corr.mean_abs_error,
                    "max_rel_error": corr.max_rel_error,
                    "mean_rel_error": corr.mean_rel_error,
                    "cosine_similarity": corr.cosine_similarity,
                    "top1_agreement": corr.top1_agreement,
                    "top5_overlap": corr.top5_overlap,
                    "has_nan": corr.has_nan,
                    "has_inf": corr.has_inf,
                    "passed": corr.passed,
                    "failure_reasons": "; ".join(corr.failure_reasons),
                }
            )


def render_markdown_report(result: SuiteResult) -> str:
    """Render a readable Markdown report from measured benchmark data."""
    hw = result.hardware
    cfg = result.config
    lines: list[str] = [
        f"# InferGrid Benchmark Report — `{result.run_id}`",
        "",
        f"- **Timestamp (UTC):** {result.timestamp_utc}",
        f"- **Completed:** {result.completed} (Interrupted: {result.interrupted})",
        f"- **Profile:** `{cfg['profile']}` "
        f"(warmup={cfg['warmup_iterations']}, iterations={cfg['measured_iterations']}, "
        f"repetitions={cfg['repetitions']})",
        f"- **TF32 Allowed:** `{cfg['allow_tf32']}`",
        f"- **CPU Threads:** `{cfg['cpu_threads']}` (interop={cfg['interop_threads']})",
        f"- **Seed / Input Shape:** `{cfg['seed']}` / `{cfg['input_shape']}`",
        f"- **GPU:** `{hw.get('gpu_name')}` (CC `{hw.get('gpu_compute_capability')}`, "
        f"driver `{hw.get('driver_version')}`)",
        f"- **Stack:** Python `{hw.get('python_version')}`, PyTorch `{hw.get('torch_version')}`, "
        f"CUDA `{hw.get('cuda_version')}`, cuDNN `{hw.get('cudnn_version')}`, "
        f"NumPy `{hw.get('numpy_version')}`",
        f"- **OS / Kernel:** `{hw.get('os_release')}` / `{hw.get('kernel')}` "
        f"(WSL={hw.get('is_wsl')})",
        "",
    ]

    if result.warnings:
        lines.extend(["## Warnings", ""])
        for warn in result.warnings:
            lines.append(f"- {warn}")
        lines.append("")

    lines.extend(
        [
            "## Summary Results (Sequential Throughput)",
            "",
            "| Model | Mode | BS | Device | Prec | Status | Median (ms) | P95 (ms) | P99 (ms) | "
            "Std (ms) | Tput (img/s) | Peak Alloc (MiB) | Peak Res (MiB) |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for exp in result.experiments:
        stats = exp.latency_stats or {}
        proc = exp.process_gpu_memory or {}
        p99_str = _fmt_num(stats.get("p99_ms"), 3)
        if stats.get("p99_exploratory"):
            p99_str += "*"
        lines.append(
            f"| {exp.model} | {exp.mode} | {exp.batch_size} | {exp.device} | {exp.precision} | "
            f"{exp.status} | {_fmt_num(stats.get('median_ms'))} | "
            f"{_fmt_num(stats.get('p95_ms'))} | "
            f"{p99_str} | {_fmt_num(stats.get('std_ms'))} | "
            f"{_fmt_num(exp.samples_per_second, 1)} | "
            f"{_fmt_num(proc.get('peak_allocated_mib'), 1)} | "
            f"{_fmt_num(proc.get('peak_reserved_mib'), 1)} |"
        )
    lines.extend(
        [
            "",
            "*P99 values marked with `*` are exploratory (sample count < 100).*",
            "",
            "## Speedup & Precision Comparisons (Median Latency)",
            "",
            "| Model | Mode | BS | CPU FP32 (ms) | CUDA FP32 (ms) | CUDA FP16 (ms) | "
            "FP32 vs CPU | FP16 vs CPU | FP16 vs FP32 | FP16/FP32 Tput |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for comp in result.comparisons:
        lines.append(
            f"| {comp['model']} | {comp['mode']} | {comp['batch_size']} | "
            f"{_fmt_num(comp['cpu_fp32_median_ms'])} | {_fmt_num(comp['cuda_fp32_median_ms'])} | "
            f"{_fmt_num(comp['cuda_fp16_median_ms'])} | "
            f"{_fmt_num(comp['speedup_cuda_fp32_vs_cpu'], 2)}x | "
            f"{_fmt_num(comp['speedup_cuda_fp16_vs_cpu'], 2)}x | "
            f"{_fmt_num(comp['speedup_cuda_fp16_vs_fp32'], 2)}x | "
            f"{_fmt_num(comp['throughput_ratio_fp16_vs_fp32'], 2)}x |"
        )

    lines.extend(
        [
            "",
            "## Numerical Correctness (vs CPU FP32)",
            "",
            "| Model | BS | Candidate | Max Abs Err | Mean Abs Err | Max Rel Err | "
            "Cosine Sim | Top-1 | Top-5 | Pass |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for corr in result.correctness:
        lines.append(
            f"| {corr.model} | {corr.batch_size} | {corr.candidate_label} | "
            f"{corr.max_abs_error:.3e} | {corr.mean_abs_error:.3e} | "
            f"{corr.max_rel_error:.3e} | {corr.cosine_similarity:.6f} | "
            f"{corr.top1_agreement:.3f} | {corr.top5_overlap:.3f} | "
            f"{'PASS' if corr.passed else 'FAIL'} |"
        )

    lines.extend(
        [
            "",
            "*Note: Correctness measures numerical agreement on seeded synthetic inputs, "
            "not dataset accuracy.*",
            "",
        ]
    )
    return "\n".join(lines)


def save_suite_outputs(
    result: SuiteResult,
    output_dir: str | Path,
    reports_dir: str | Path,
) -> dict[str, Path]:
    """Persist JSON, CSV, and Markdown outputs into unique non-overwriting run dirs."""
    res_dir = _ensure_unique_dir(Path(output_dir), result.run_id)
    rep_dir = _ensure_unique_dir(Path(reports_dir), result.run_id)

    json_path = res_dir / "results.json"
    summary_csv = res_dir / "summary.csv"
    correctness_csv = res_dir / "correctness.csv"
    report_md = rep_dir / "report.md"

    write_json_results(result, json_path)
    write_summary_csv(result, summary_csv)
    write_correctness_csv(result, correctness_csv)
    report_md.write_text(render_markdown_report(result), encoding="utf-8")

    return {
        "results_dir": res_dir,
        "reports_dir": rep_dir,
        "json": json_path,
        "summary_csv": summary_csv,
        "correctness_csv": correctness_csv,
        "report_md": report_md,
    }
