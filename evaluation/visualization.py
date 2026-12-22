"""Publication-quality PNG & SVG visualization suite for Phase 6.5 evaluation."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


def _save_both(fig: Any, out_dir: Path, stem: str) -> list[Path]:
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    svg_path = out_dir / f"{stem}.svg"
    fig.savefig(png_path, dpi=160, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)
    return [png_path, svg_path]


def _bar_with_ci(
    out_dir: Path,
    stem: str,
    title: str,
    ylabel: str,
    labels: list[str],
    values: list[float],
    ci_lows: list[float] | None = None,
    ci_highs: list[float] | None = None,
) -> list[Path]:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(labels))
    yerr = None
    if ci_lows is not None and ci_highs is not None:
        yerr = [
            [max(0.0, v - lo) for v, lo in zip(values, ci_lows, strict=True)],
            [max(0.0, hi - v) for v, hi in zip(values, ci_highs, strict=True)],
        ]
    colors = [
        "#2563eb" if "fp32" in lbl and "cpu" in lbl else ("#0891b2" if "fp32" in lbl else "#d97706")
        for lbl in labels
    ]
    bars = ax.bar(x, values, yerr=yerr, capsize=4, color=colors, edgecolor="#1e293b", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, val in zip(bars, values, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    return _save_both(fig, out_dir, stem)


def _scatter_tradeoff(
    out_dir: Path,
    stem: str,
    title: str,
    xlabel: str,
    ylabel: str,
    labels: list[str],
    xs: list[float],
    ys: list[float],
) -> list[Path]:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.scatter(xs, ys, s=90, color="#2563eb", edgecolors="#0f172a", zorder=3)
    for lbl, x, y in zip(labels, xs, ys, strict=True):
        ax.annotate(lbl, (x, y), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle="--", alpha=0.35)
    return _save_both(fig, out_dir, stem)


def generate_evaluation_charts(
    run_dirs: list[Path],
    output_dir: Path,
    *,
    category_names: list[str] | None = None,
) -> list[Path]:
    """Generate all 14 Phase 6.5 charts from actual completed run directories."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs: list[dict[str, Any]] = []
    for d in run_dirs:
        metrics = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        cfg = json.loads((d / "configuration.json").read_text(encoding="utf-8"))
        cmp_path = d / "comparison.json"
        cmp_data = json.loads(cmp_path.read_text(encoding="utf-8")) if cmp_path.exists() else None
        runs.append({"dir": d, "metrics": metrics, "config": cfg, "comparison": cmp_data})

    if not runs:
        raise ValueError("No evaluation run directories provided for chart generation")

    labels = [
        f"{r['config']['model_name']}\n"
        f"{r['config']['device'].upper()} {r['config']['precision'].upper()}"
        for r in runs
    ]
    short_labels = [
        f"{r['config']['model_name']} "
        f"{r['config']['device'].upper()} {r['config']['precision'].upper()}"
        for r in runs
    ]
    created: list[Path] = []

    # 1. Top-1 accuracy comparison (with 95% Wilson CI)
    created += _bar_with_ci(
        output_dir,
        "01_top1_accuracy",
        "Top-1 Accuracy Comparison (ImageNetV2 MatchedFrequency)",
        "Top-1 Accuracy (%)",
        labels,
        [r["metrics"]["classification"]["top1_accuracy"] * 100.0 for r in runs],
        [r["metrics"]["statistics"]["top1_wilson_95_low"] * 100.0 for r in runs],
        [r["metrics"]["statistics"]["top1_wilson_95_high"] * 100.0 for r in runs],
    )

    # 2. Top-5 accuracy comparison (with 95% Wilson CI)
    created += _bar_with_ci(
        output_dir,
        "02_top5_accuracy",
        "Top-5 Accuracy Comparison (ImageNetV2 MatchedFrequency)",
        "Top-5 Accuracy (%)",
        labels,
        [r["metrics"]["classification"]["top5_accuracy"] * 100.0 for r in runs],
        [r["metrics"]["statistics"]["top5_wilson_95_low"] * 100.0 for r in runs],
        [r["metrics"]["statistics"]["top5_wilson_95_high"] * 100.0 for r in runs],
    )

    # 3. Macro F1 comparison
    created += _bar_with_ci(
        output_dir,
        "03_macro_f1",
        "Macro F1-Score Comparison",
        "Macro F1",
        labels,
        [r["metrics"]["classification"]["macro_f1"] for r in runs],
    )

    # 4. Prediction agreement vs reference (FP32 vs FP16 / GPU)
    cmp_runs = [r for r in runs if r["comparison"] is not None]
    if cmp_runs:
        c_labels = [
            f"{r['config']['model_name']}\n"
            f"{r['config']['device'].upper()} {r['config']['precision'].upper()}"
            for r in cmp_runs
        ]
        created += _bar_with_ci(
            output_dir,
            "04_prediction_agreement",
            "Top-1 Prediction Agreement vs CPU FP32 Reference",
            "Agreement (%)",
            c_labels,
            [r["comparison"]["top1_prediction_agreement"] * 100.0 for r in cmp_runs],
        )
        # 5. Accuracy degradation in percentage points
        created += _bar_with_ci(
            output_dir,
            "05_accuracy_degradation_pp",
            "Top-1 Accuracy Difference vs CPU FP32 Reference (pp)",
            "Δ Top-1 Accuracy (percentage points)",
            c_labels,
            [r["comparison"]["top1_diff_pp"] for r in cmp_runs],
        )

    # 6. Throughput vs accuracy
    created += _scatter_tradeoff(
        output_dir,
        "06_throughput_vs_accuracy",
        "Steady-State Throughput vs Top-1 Accuracy",
        "Throughput (images/sec)",
        "Top-1 Accuracy (%)",
        short_labels,
        [r["metrics"]["efficiency"]["images_per_sec"] for r in runs],
        [r["metrics"]["classification"]["top1_accuracy"] * 100.0 for r in runs],
    )

    # 7. Latency vs accuracy
    created += _scatter_tradeoff(
        output_dir,
        "07_latency_vs_accuracy",
        "Model-Only P50 Latency vs Top-1 Accuracy",
        "Model-Only P50 Latency (ms/batch)",
        "Top-1 Accuracy (%)",
        short_labels,
        [r["metrics"]["efficiency"]["model_only_p50_ms"] for r in runs],
        [r["metrics"]["classification"]["top1_accuracy"] * 100.0 for r in runs],
    )

    # 8. VRAM usage vs accuracy (GPU runs only — never fabricate CPU VRAM)
    gpu_runs = [
        r for r in runs if r["metrics"]["efficiency"].get("peak_gpu_allocated_mib") is not None
    ]
    if gpu_runs:
        created += _scatter_tradeoff(
            output_dir,
            "08_vram_vs_accuracy",
            "Peak GPU Allocated VRAM vs Top-1 Accuracy",
            "Peak GPU Allocated VRAM (MiB)",
            "Top-1 Accuracy (%)",
            [f"{r['config']['model_name']} {r['config']['precision'].upper()}" for r in gpu_runs],
            [float(r["metrics"]["efficiency"]["peak_gpu_allocated_mib"]) for r in gpu_runs],
            [r["metrics"]["classification"]["top1_accuracy"] * 100.0 for r in gpu_runs],
        )

    # 9. Confidence distribution (correct vs incorrect on representative run)
    rep = runs[-1]
    preds_path = rep["dir"] / "predictions.csv"
    if preds_path.exists():
        confs_ok: list[float] = []
        confs_bad: list[float] = []
        with preds_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                val = float(row["top1_confidence"])
                if int(row["top1_correct"]) == 1:
                    confs_ok.append(val)
                else:
                    confs_bad.append(val)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.hist(confs_ok, bins=20, alpha=0.65, label="Correct", color="#16a34a")
        ax.hist(confs_bad, bins=20, alpha=0.65, label="Incorrect", color="#dc2626")
        ax.set_title(
            f"Top-1 Softmax Confidence Distribution ({rep['config']['model_name']} "
            f"{rep['config']['device'].upper()} {rep['config']['precision'].upper()})",
            fontsize=11,
            fontweight="bold",
        )
        ax.set_xlabel("Softmax Confidence")
        ax.set_ylabel("Sample Count")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        created += _save_both(fig, output_dir, "09_confidence_distribution")

    # 10. Reliability diagram
    bins = rep["metrics"]["calibration"]["bins"]
    centers = [0.5 * (b["lower_bound"] + b["upper_bound"]) for b in bins]
    accs = [b["avg_accuracy"] for b in bins]
    width = 1.0 / max(1, len(bins))
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#64748b", label="Perfect calibration")
    ax.bar(
        centers,
        accs,
        width=width * 0.9,
        alpha=0.8,
        color="#2563eb",
        edgecolor="#0f172a",
        label=f"ECE={rep['metrics']['calibration']['expected_calibration_error']:.4f}",
    )
    ax.set_title(
        f"Reliability Diagram ({rep['config']['model_name']} "
        f"{rep['config']['device'].upper()} {rep['config']['precision'].upper()})",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.35)
    created += _save_both(fig, output_dir, "10_reliability_diagram")

    # 11. Most frequent class confusions (top-15 bar chart, NOT 1000x1000 heatmap)
    cm_path = rep["dir"] / "confusion_matrix.npz"
    if cm_path.exists():
        cm = np.load(cm_path)["confusion_matrix"].copy()
        np.fill_diagonal(cm, 0)
        flat_idx = np.argsort(cm.ravel())[::-1][:15]
        pairs: list[str] = []
        counts: list[int] = []
        for idx in flat_idx:
            cnt = int(cm.ravel()[idx])
            if cnt <= 0:
                break
            t_cls, p_cls = divmod(int(idx), int(cm.shape[1]))
            t_name = (
                category_names[t_cls]
                if category_names and t_cls < len(category_names)
                else str(t_cls)
            )
            p_name = (
                category_names[p_cls]
                if category_names and p_cls < len(category_names)
                else str(p_cls)
            )
            pairs.append(f"{t_name[:14]} → {p_name[:14]}")
            counts.append(cnt)
        if counts:
            fig, ax = plt.subplots(figsize=(9, 5.2))
            y_pos = np.arange(len(pairs))[::-1]
            ax.barh(y_pos, counts, color="#ea580c", edgecolor="#1e293b", linewidth=0.5)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(pairs, fontsize=8)
            ax.set_title(
                "Most Frequent Class Confusions (Top 15 Off-Diagonal Pairs)",
                fontsize=11,
                fontweight="bold",
            )
            ax.set_xlabel("Misclassification Count")
            ax.grid(axis="x", linestyle="--", alpha=0.35)
            created += _save_both(fig, output_dir, "11_top_confusions")

    # 12. Per-class performance distribution (histogram over supported classes)
    pc_path = rep["dir"] / "per_class_metrics.csv"
    if pc_path.exists():
        accs_pc: list[float] = []
        with pc_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if int(row["support"]) > 0:
                    accs_pc.append(float(row["accuracy"]) * 100.0)
        if accs_pc:
            fig, ax = plt.subplots(figsize=(8, 4.5))
            ax.hist(accs_pc, bins=11, color="#0d9488", edgecolor="#0f172a", alpha=0.85)
            ax.set_title(
                f"Per-Class Top-1 Accuracy Distribution (n={len(accs_pc)} supported classes)",
                fontsize=11,
                fontweight="bold",
            )
            ax.set_xlabel("Per-Class Accuracy (%)")
            ax.set_ylabel("Number of Classes")
            ax.grid(axis="y", linestyle="--", alpha=0.35)
            created += _save_both(fig, output_dir, "12_per_class_distribution")

    # 13. Correct predictions per second
    created += _bar_with_ci(
        output_dir,
        "13_correct_predictions_per_sec",
        "Effective Throughput: Correct Predictions per Second",
        "Correct Top-1 Predictions / sec",
        labels,
        [r["metrics"]["efficiency"]["correct_predictions_per_sec"] for r in runs],
    )

    # 14. Backend comparison summary (normalized table-free dual-panel plot)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    x = np.arange(len(labels))
    axes[0].bar(
        x, [r["metrics"]["classification"]["top1_accuracy"] * 100.0 for r in runs], color="#2563eb"
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    axes[0].set_ylabel("Top-1 Accuracy (%)")
    axes[0].set_title("Accuracy")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    axes[1].bar(x, [r["metrics"]["efficiency"]["images_per_sec"] for r in runs], color="#16a34a")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    axes[1].set_ylabel("Images / sec")
    axes[1].set_title("Steady-State Throughput")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    fig.suptitle("Backend & Precision Evaluation Summary", fontsize=12, fontweight="bold")
    created += _save_both(fig, output_dir, "14_backend_summary")

    return created
