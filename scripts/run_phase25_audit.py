"""Phase 2.5 numerical correctness audit and Top-5 mismatch investigation.

Runs strictly sequentially on CPU and GPU with identical pretrained weights,
seeded inputs (seed=42), eval(), inference_mode(), and strict FP32
(allow_tf32=False, cudnn.benchmark=False). Does not modify prior results or
original strict tolerances.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

# Ensure repo root is importable when invoked as a script.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from benchmarks.config import ModelName, Precision  # noqa: E402
from benchmarks.models import build_model, generate_input_batch  # noqa: E402
from benchmarks.validation_audit import (  # noqa: E402
    DIAGNOSTIC_POLICY_VERSION,
    DIAGNOSTIC_TOLERANCES,
    evaluate_combined_tolerance,
    report_to_dict,
    trace_top5_mismatches,
)

BATCH_SIZES: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
SEED = 42
INPUT_SHAPE = (3, 224, 224)


def _save_fig(fig: Any, charts_dir: Path, name: str) -> list[str]:
    saved: list[str] = []
    for ext in ("png", "svg"):
        out = charts_dir / f"{name}.{ext}"
        fig.savefig(out, dpi=180, bbox_inches="tight")
        saved.append(str(out.relative_to(REPO_ROOT)))
    plt.close(fig)
    return saved


def _configure_strict_runtime() -> None:
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def run_numerical_audit() -> tuple[dict[str, Any], list[str]]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for Phase 2.5 numerical audit.")

    _configure_strict_runtime()

    results_dir = REPO_ROOT / "benchmarks" / "results" / "phase-02-5-audit"
    charts_dir = REPO_ROOT / "benchmarks" / "reports" / "phase-02-5-audit" / "charts"
    results_dir.mkdir(parents=True, exist_ok=True)
    charts_dir.mkdir(parents=True, exist_ok=True)

    reports: list[dict[str, Any]] = []
    top5_traces: list[dict[str, Any]] = []
    # Capture scatter / distribution data for bs=32 (both models)
    plot_samples: dict[str, dict[str, np.ndarray]] = {}
    r18_bs32_mismatch_for_plot: dict[str, Any] | None = None

    for model_name in (ModelName.RESNET18, ModelName.RESNET50):
        spec = build_model(model_name, use_pretrained=True, seed=SEED)
        base_state = {k: v.detach().cpu().clone() for k, v in spec.model.state_dict().items()}
        weights_id = spec.weights_id
        del spec

        cpu_model = build_model(model_name, use_pretrained=False, seed=SEED).model
        cpu_model.load_state_dict(base_state)
        cpu_model = cpu_model.to(device="cpu", dtype=torch.float32).eval()

        gpu_fp32_model = build_model(model_name, use_pretrained=False, seed=SEED).model
        gpu_fp32_model.load_state_dict(base_state)
        gpu_fp32_model = gpu_fp32_model.to(device="cuda", dtype=torch.float32).eval()

        gpu_fp16_model = build_model(model_name, use_pretrained=False, seed=SEED).model
        gpu_fp16_model.load_state_dict(base_state)
        gpu_fp16_model = gpu_fp16_model.to(device="cuda", dtype=torch.float16).eval()

        for bs in BATCH_SIZES:
            host_in = generate_input_batch(bs, INPUT_SHAPE, seed=SEED)
            with torch.inference_mode():
                ref_cpu = cpu_model(host_in).detach().cpu().to(torch.float32)
                out_fp32 = gpu_fp32_model(host_in.to("cuda", dtype=torch.float32)).detach().cpu()
                out_fp16 = gpu_fp16_model(host_in.to("cuda", dtype=torch.float16)).detach().cpu()
            torch.cuda.synchronize()

            for prec, cand, label in (
                (Precision.FP32, out_fp32, "cuda_fp32"),
                (Precision.FP16, out_fp16, "cuda_fp16"),
            ):
                rep = evaluate_combined_tolerance(
                    ref_cpu,
                    cand,
                    model_name=model_name.value,
                    batch_size=bs,
                    seed=SEED,
                    candidate_precision=prec,
                    candidate_label=label,
                )
                d = report_to_dict(rep)
                d["weights_id"] = weights_id
                reports.append(d)

                if rep.top5_overlap < 1.0 or rep.top1_agreement < 1.0:
                    mismatches = trace_top5_mismatches(ref_cpu, cand, k_display=10)
                    for m in mismatches:
                        trace_entry = {
                            "model": model_name.value,
                            "weights_id": weights_id,
                            "batch_size": bs,
                            "seed": SEED,
                            "candidate_label": label,
                            "sample_index": m.sample_index,
                            "cpu_top10_indices": m.cpu_top10_indices,
                            "cpu_top10_logits": m.cpu_top10_logits,
                            "cuda_top10_indices": m.cuda_top10_indices,
                            "cuda_top10_logits": m.cuda_top10_logits,
                            "cpu_rank5_rank6_margin": m.cpu_rank5_rank6_margin,
                            "cuda_rank5_rank6_margin": m.cuda_rank5_rank6_margin,
                            "missing_from_cuda_top5": m.missing_from_cuda_top5,
                            "added_in_cuda_top5": m.added_in_cuda_top5,
                            "class_logit_diffs": m.class_logit_diffs,
                        }
                        top5_traces.append(trace_entry)
                        if (
                            model_name is ModelName.RESNET18
                            and bs == 32
                            and label == "cuda_fp32"
                            and r18_bs32_mismatch_for_plot is None
                        ):
                            r18_bs32_mismatch_for_plot = trace_entry

                status_line = (
                    f"{model_name.value} bs={bs:>2} {label:<9} | "
                    f"strict={'PASS' if rep.original_strict_passed else 'FAIL'} | "
                    f"combined={'PASS' if rep.combined_passed else 'FAIL'} "
                    f"(fail_el={rep.failing_elements}/{rep.total_elements}) | "
                    f"max_abs={rep.max_abs_error:.3e} | max_rel={rep.max_rel_error:.3e} | "
                    f"top5={rep.top5_overlap:.4f}"
                )
                print(status_line, flush=True)

            if bs == 32:
                ref_np = ref_cpu.numpy().ravel()
                f32_np = out_fp32.to(torch.float32).numpy().ravel()
                f16_np = out_fp16.to(torch.float32).numpy().ravel()
                plot_samples[model_name.value] = {
                    "ref_abs": np.abs(ref_np),
                    "fp32_abs_err": np.abs(f32_np - ref_np),
                    "fp16_abs_err": np.abs(f16_np - ref_np),
                    "fp32_rel_err": np.abs(f32_np - ref_np) / np.maximum(np.abs(ref_np), 1e-6),
                    "fp16_rel_err": np.abs(f16_np - ref_np) / np.maximum(np.abs(ref_np), 1e-6),
                }

        del cpu_model, gpu_fp32_model, gpu_fp16_model, base_state
        torch.cuda.empty_cache()

    payload: dict[str, Any] = {
        "policy_version": DIAGNOSTIC_POLICY_VERSION,
        "diagnostic_tolerances": {
            k.value: {"atol": v.atol, "rtol": v.rtol, "rationale": v.rationale}
            for k, v in DIAGNOSTIC_TOLERANCES.items()
        },
        "seed": SEED,
        "input_shape": list(INPUT_SHAPE),
        "allow_tf32": False,
        "cudnn_benchmark": False,
        "reports": reports,
        "top5_mismatches": top5_traces,
    }
    json_path = results_dir / "numerical_audit.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Generate numerical audit charts (1-5; chart 6 runs after ResNet-50 bs=16,32 finish).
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
    generated_charts: list[str] = []

    # Chart 1: Absolute error distribution (bs=32, log10 scale)
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.4))
    for ax, mname in zip(axes, ("resnet18", "resnet50"), strict=True):
        s = plot_samples[mname]
        f32 = np.clip(s["fp32_abs_err"], 1e-9, None)
        f16 = np.clip(s["fp16_abs_err"], 1e-9, None)
        bins = np.logspace(-9, -1, 55)
        ax.hist(f32, bins=bins, alpha=0.65, label="CUDA FP32 vs CPU FP32", color="#F58518")
        ax.hist(f16, bins=bins, alpha=0.65, label="CUDA FP16 vs CPU FP32", color="#54A24B")
        ax.axvline(1e-5, color="#F58518", linestyle="--", linewidth=1.2, label="FP32 atol=1e-5")
        ax.axvline(1e-2, color="#54A24B", linestyle="--", linewidth=1.2, label="FP16 atol=1e-2")
        ax.set_xscale("log")
        ax.set_title(f"{mname} (bs=32) — Absolute Error Distribution")
        ax.set_xlabel("|actual - reference| (log scale)")
        ax.set_ylabel("Element Count")
        ax.legend(fontsize=8.5)
    fig.tight_layout()
    generated_charts.extend(_save_fig(fig, charts_dir, "01_abs_error_distribution"))

    # Chart 2: Relative error distribution (bs=32, log10 scale)
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.4))
    for ax, mname in zip(axes, ("resnet18", "resnet50"), strict=True):
        s = plot_samples[mname]
        f32 = np.clip(s["fp32_rel_err"], 1e-9, None)
        f16 = np.clip(s["fp16_rel_err"], 1e-9, None)
        bins = np.logspace(-9, 2, 60)
        ax.hist(f32, bins=bins, alpha=0.65, label="CUDA FP32 vs CPU FP32", color="#F58518")
        ax.hist(f16, bins=bins, alpha=0.65, label="CUDA FP16 vs CPU FP32", color="#54A24B")
        ax.axvline(
            1e-2, color="#F58518", linestyle="--", linewidth=1.2, label="Strict FP32 max_rel=1e-2"
        )
        ax.axvline(
            1e-1, color="#54A24B", linestyle="--", linewidth=1.2, label="Strict FP16 max_rel=1e-1"
        )
        ax.set_xscale("log")
        ax.set_title(f"{mname} (bs=32) — Relative Error Distribution")
        ax.set_xlabel("|actual - ref| / max(|ref|, 1e-6) (log scale)")
        ax.set_ylabel("Element Count")
        ax.legend(fontsize=8.5)
    fig.tight_layout()
    generated_charts.extend(_save_fig(fig, charts_dir, "02_rel_error_distribution"))

    # Chart 3: Reference magnitude vs relative error (FP16, bs=32)
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.4))
    rng = np.random.default_rng(42)
    for ax, mname in zip(axes, ("resnet18", "resnet50"), strict=True):
        s = plot_samples[mname]
        n = s["ref_abs"].size
        idx = rng.choice(n, size=min(8000, n), replace=False)
        x = np.clip(s["ref_abs"][idx], 1e-7, None)
        y = np.clip(s["fp16_rel_err"][idx], 1e-7, None)
        ax.scatter(
            x, y, s=6, alpha=0.35, color="#54A24B", edgecolors="none", label="Sampled elements"
        )
        # Plot the worst relative error point explicitly.
        wi = int(np.argmax(s["fp16_rel_err"]))
        ax.scatter(
            [max(float(s["ref_abs"][wi]), 1e-7)],
            [max(float(s["fp16_rel_err"][wi]), 1e-7)],
            s=60,
            color="#E45756",
            marker="x",
            linewidths=2.0,
            label="Max relative error",
        )
        ax.axhline(
            0.1, color="#333333", linestyle="--", linewidth=1.1, label="Strict max_rel_tol=0.1"
        )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"{mname} (bs=32, FP16) — |ref| vs Relative Error")
        ax.set_xlabel("|reference logit| (log scale)")
        ax.set_ylabel("Relative Error (log scale)")
        ax.legend(fontsize=8.5)
    fig.tight_layout()
    generated_charts.extend(_save_fig(fig, charts_dir, "03_ref_magnitude_vs_rel_error"))

    # Chart 4: FP32 vs FP16 numerical error summary across batch sizes
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.4))
    for ax, mname in zip(axes, ("resnet18", "resnet50"), strict=True):
        for label, color, marker in (
            ("cuda_fp32", "#F58518", "o"),
            ("cuda_fp16", "#54A24B", "s"),
        ):
            pts = sorted(
                (r for r in reports if r["model"] == mname and r["candidate_label"] == label),
                key=lambda x: x["batch_size"],
            )
            bs_vals = [p["batch_size"] for p in pts]
            ax.plot(
                bs_vals,
                [p["max_abs_error"] for p in pts],
                marker=marker,
                color=color,
                label=f"{label.upper()} Max Abs Err",
            )
            ax.plot(
                bs_vals,
                [p["rmse"] for p in pts],
                marker=marker,
                linestyle="--",
                alpha=0.8,
                color=color,
                label=f"{label.upper()} RMSE",
            )
        ax.set_yscale("log")
        ax.set_title(f"{mname} — FP32 vs FP16 Numerical Error")
        ax.set_xlabel("Batch Size")
        ax.set_ylabel("Error (log scale)")
        ax.legend(fontsize=8.5)
    fig.tight_layout()
    generated_charts.extend(_save_fig(fig, charts_dir, "04_fp32_vs_fp16_numerical_comparison"))

    # Chart 5: Top-5 classification margin visualization for ResNet-18 bs=32 FP32 mismatch
    if r18_bs32_mismatch_for_plot is not None:
        m = r18_bs32_mismatch_for_plot
        positions = np.arange(1, 11)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.4))
        width = 0.38
        ax1.bar(
            positions - width / 2,
            m["cpu_top10_logits"],
            width=width,
            label="CPU FP32",
            color="#4C78A8",
        )
        ax1.bar(
            positions + width / 2,
            m["cuda_top10_logits"],
            width=width,
            label="CUDA FP32",
            color="#F58518",
        )
        ax1.axvline(5.5, color="#E45756", linestyle="--", linewidth=1.3, label="Top-5 Cutoff")
        ax1.set_xticks(positions)
        ax1.set_title(f"ResNet-18 bs=32 Sample #{m['sample_index']} — Top-10 Logits")
        ax1.set_xlabel("Rank Position")
        ax1.set_ylabel("Logit Value")
        ax1.legend(fontsize=8.5)

        # Zoom tightly on ranks 4-7 to visualize the near-tie margin
        zoom_pos = np.arange(4, 8)
        zoom_cpu = m["cpu_top10_logits"][3:7]
        zoom_cuda = m["cuda_top10_logits"][3:7]
        ax2.plot(zoom_pos, zoom_cpu, marker="o", label="CPU FP32", color="#4C78A8")
        ax2.plot(
            zoom_pos, zoom_cuda, marker="s", linestyle="--", label="CUDA FP32", color="#F58518"
        )
        ax2.axvline(5.5, color="#E45756", linestyle="--", linewidth=1.3, label="Top-5 Cutoff")
        for p, cv, gv, cidx, gidx in zip(
            zoom_pos,
            zoom_cpu,
            zoom_cuda,
            m["cpu_top10_indices"][3:7],
            m["cuda_top10_indices"][3:7],
            strict=True,
        ):
            ax2.annotate(
                f"cpu:{cidx}\ncuda:{gidx}",
                (p, max(cv, gv)),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=7.5,
            )
        ax2.set_xticks(zoom_pos)
        ax2.set_title(
            f"Zoom Ranks 4-7 (5th-6th margin: CPU={m['cpu_rank5_rank6_margin']:.2e}, "
            f"CUDA={m['cuda_rank5_rank6_margin']:.2e})"
        )
        ax2.set_xlabel("Rank Position")
        ax2.set_ylabel("Logit Value")
        ax2.legend(fontsize=8.5)
        fig.tight_layout()
        generated_charts.extend(_save_fig(fig, charts_dir, "05_top5_classification_margin"))

    print(f"Saved audit JSON to: {json_path}")
    print(f"Generated {len(generated_charts)} chart files in: {charts_dir}")
    return payload, generated_charts


if __name__ == "__main__":
    run_numerical_audit()
