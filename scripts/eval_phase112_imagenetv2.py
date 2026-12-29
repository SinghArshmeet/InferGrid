"""Phase 11.2 paired ImageNetV2 workload validation (ResNet-18 & ResNet-50 FP32).

Compares:
  1. Baseline: PIL decode -> Resize/CenterCrop -> ToTensor+Normalize -> H2D FP32 -> Model
  2. Fused CUDA: PIL decode -> Resize/CenterCrop -> UINT8 NHWC -> Pinned H2D (4x smaller)
                 -> Fused CUDA kernel -> D2D copy straight into PyTorch GPU tensor -> Model

Preserves exact resize, center crop, interpolation, weights, and TF32=False strict FP32.
Avoids GPU->CPU->GPU round-trips for GPU-resident inference.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from engine.native.preprocess import IMAGENET_MEAN, IMAGENET_STD, PreprocessWorkspace
from evaluation.config import DEFAULT_CACHE_ROOT
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_JSON = REPO_ROOT / "benchmarks" / "results" / "phase-11-2" / "imagenetv2_paired.json"
DEFAULT_CHART_DIR = REPO_ROOT / "docs" / "benchmarks" / "charts" / "phase-11-2"


def _load_deterministic_samples(num_samples: int) -> list[tuple[Path, int]]:
    root = DEFAULT_CACHE_ROOT / "imagenetv2"
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    extracted = root / str(
        manifest.get("extracted_dirname", "imagenetv2-matched-frequency-format-val")
    )
    samples = manifest["samples"]
    # Even stride across all 1,000 classes for balanced deterministic sampling.
    step = max(1, len(samples) // num_samples)
    picked = samples[::step][:num_samples]
    ids = [str(s["sample_id"]) for s in picked]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate sample IDs detected in ImageNetV2 selection")
    return [(extracted / s["relative_path"], int(s["label"])) for s in picked]


def _run_model(
    model_name: str,
    samples: list[tuple[Path, int]],
    *,
    batch_size: int,
    fused_first: bool = False,
) -> dict[str, Any]:
    import torch
    import torchvision.models as tv_models
    from torchvision import transforms

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    if model_name == "resnet18":
        weights = tv_models.ResNet18_Weights.DEFAULT
        model = tv_models.resnet18(weights=weights).cuda().eval()
        resize_sz = 256
    elif model_name == "resnet50":
        weights = tv_models.ResNet50_Weights.DEFAULT
        model = tv_models.resnet50(weights=weights).cuda().eval()
        resize_sz = 232
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    geom_tf = transforms.Compose(
        [
            transforms.Resize(resize_sz, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(224),
        ]
    )
    baseline_tail = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=list(IMAGENET_MEAN), std=list(IMAGENET_STD)),
        ]
    )

    ws = PreprocessWorkspace(batch_size * 224 * 224 * 3, device_index=0, allocate_pinned_host=True)
    gpu_in_buf = torch.empty((batch_size, 3, 224, 224), dtype=torch.float32, device="cuda")

    # Warmup GPU model
    with torch.inference_mode():
        _ = model(gpu_in_buf.zero_())
    torch.cuda.synchronize()

    base_decode_ms = 0.0
    base_geom_ms = 0.0
    base_prep_ms = 0.0
    base_h2d_ms = 0.0
    base_infer_ms = 0.0

    fused_decode_ms = 0.0
    fused_geom_ms = 0.0
    fused_prep_ms = 0.0  # stage + H2D + fused kernel + D2D
    fused_stage_ms = 0.0
    fused_h2d_ms = 0.0
    fused_kern_ms = 0.0
    fused_d2d_ms = 0.0
    fused_infer_ms = 0.0

    max_input_abs = 0.0
    mean_input_abs_sum = 0.0
    total_input_elems = 0
    max_logit_abs = 0.0
    top1_agree = 0
    base_correct = 0
    fused_correct = 0
    total_imgs = 0

    ev_f: Any = torch.cuda.Event
    ev0, ev1, ev2 = ev_f(enable_timing=True), ev_f(enable_timing=True), ev_f(enable_timing=True)

    with torch.inference_mode():
        for start in range(0, len(samples), batch_size):
            chunk = samples[start : start + batch_size]
            bs = len(chunk)
            labels = [lbl for _, lbl in chunk]

            # Shared deterministic decode + geometric resize/crop (measured once)
            t0 = time.perf_counter()
            raw_imgs = [Image.open(p).convert("RGB") for p, _ in chunk]
            t1 = time.perf_counter()
            cropped = [geom_tf(im) for im in raw_imgs]
            t2 = time.perf_counter()
            dec_ms = (t1 - t0) * 1000.0
            geom_ms = (t2 - t1) * 1000.0
            base_decode_ms += dec_ms
            fused_decode_ms += dec_ms
            base_geom_ms += geom_ms
            fused_geom_ms += geom_ms

            # --- Ordered paired execution (alternating baseline-first vs fused-first) ---
            def _do_base(_cropped: list[Any] = cropped) -> tuple[Any, Any]:
                nonlocal base_prep_ms, base_h2d_ms, base_infer_ms
                tp0 = time.perf_counter()
                batch_cpu = torch.stack([baseline_tail(im) for im in _cropped])
                tp1 = time.perf_counter()
                base_prep_ms += (tp1 - tp0) * 1000.0
                ev0.record()
                xb = batch_cpu.to(device="cuda", non_blocking=False)
                ev1.record()
                lb = model(xb)
                ev2.record()
                torch.cuda.synchronize()
                base_h2d_ms += float(ev0.elapsed_time(ev1))
                base_infer_ms += float(ev1.elapsed_time(ev2))
                return xb, lb

            def _do_fused(_cropped: list[Any] = cropped, _bs: int = bs) -> tuple[Any, Any]:
                nonlocal fused_prep_ms, fused_stage_ms, fused_h2d_ms
                nonlocal fused_kern_ms, fused_d2d_ms, fused_infer_ms
                tf0 = time.perf_counter()
                nhwc_u8 = np.ascontiguousarray(
                    np.stack([np.asarray(im, dtype=np.uint8) for im in _cropped], axis=0)
                )
                _, pt = ws.run_fused(nhwc_u8, use_pinned_staging=True, copy_to_host=False)
                td0 = time.perf_counter()
                tv = gpu_in_buf[:_bs]
                ws.copy_output_to_torch_tensor(
                    tv,
                    batch=_bs,
                    height=224,
                    width=224,
                    expected_generation=pt.output_generation,
                )
                td1 = time.perf_counter()
                fused_prep_ms += (time.perf_counter() - tf0) * 1000.0
                fused_stage_ms += pt.stage_ms
                fused_h2d_ms += pt.h2d_ms
                fused_kern_ms += pt.kernel_ms
                fused_d2d_ms += (td1 - td0) * 1000.0
                ev1.record()
                lf = model(tv)
                ev2.record()
                torch.cuda.synchronize()
                fused_infer_ms += float(ev1.elapsed_time(ev2))
                return tv, lf

            if fused_first:
                target_view, logits_fused = _do_fused()
                x_base, logits_base = _do_base()
            else:
                x_base, logits_base = _do_base()
                target_view, logits_fused = _do_fused()

            # Parity & accuracy metrics
            in_diff = (x_base - target_view).abs()
            max_input_abs = max(max_input_abs, float(in_diff.max().item()))
            mean_input_abs_sum += float(in_diff.sum().item())
            total_input_elems += int(in_diff.numel())

            lg_diff = (logits_base - logits_fused).abs()
            max_logit_abs = max(max_logit_abs, float(lg_diff.max().item()))

            pred_base = logits_base.argmax(dim=1).cpu().tolist()
            pred_fused = logits_fused.argmax(dim=1).cpu().tolist()
            for pb, pf, gt in zip(pred_base, pred_fused, labels, strict=True):
                if pb == pf:
                    top1_agree += 1
                if pb == gt:
                    base_correct += 1
                if pf == gt:
                    fused_correct += 1
            total_imgs += bs

    base_total_ms = base_decode_ms + base_geom_ms + base_prep_ms + base_h2d_ms + base_infer_ms
    fused_total_ms = fused_decode_ms + fused_geom_ms + fused_prep_ms + fused_infer_ms
    base_tail_ms = base_prep_ms + base_h2d_ms
    fused_tail_ms = fused_prep_ms

    return {
        "model": model_name,
        "num_samples": total_imgs,
        "batch_size": batch_size,
        "resize_size": resize_sz,
        "baseline": {
            "decode_ms": base_decode_ms,
            "resize_crop_ms": base_geom_ms,
            "preprocess_cpu_ms": base_prep_ms,
            "h2d_fp32_ms": base_h2d_ms,
            "inference_ms": base_infer_ms,
            "total_ms": base_total_ms,
            "img_per_s": total_imgs / (base_total_ms * 1e-3),
        },
        "fused_cuda": {
            "decode_ms": fused_decode_ms,
            "resize_crop_ms": fused_geom_ms,
            "preprocess_total_ms": fused_prep_ms,
            "stage_ms": fused_stage_ms,
            "h2d_u8_ms": fused_h2d_ms,
            "fused_kernel_ms": fused_kern_ms,
            "d2d_ms": fused_d2d_ms,
            "inference_ms": fused_infer_ms,
            "total_ms": fused_total_ms,
            "img_per_s": total_imgs / (fused_total_ms * 1e-3),
        },
        "parity": {
            "max_input_abs_err": max_input_abs,
            "mean_input_abs_err": mean_input_abs_sum / max(1, total_input_elems),
            "max_logit_abs_err": max_logit_abs,
            "top1_agreement": top1_agree / max(1, total_imgs),
            "top1_agree_count": top1_agree,
            "baseline_top1_acc": base_correct / max(1, total_imgs),
            "fused_top1_acc": fused_correct / max(1, total_imgs),
        },
        "speedup_preprocess_stage": base_tail_ms / max(1e-9, fused_tail_ms),
        "speedup_full_pipeline": base_total_ms / max(1e-9, fused_total_ms),
    }


def generate_e2e_charts(results: list[dict[str, Any]], chart_dir: Path) -> None:
    chart_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.3})

    # 7. E2E ImageNetV2 stage breakdown (Amdahl's law visual!)
    fig, ax = plt.subplots(figsize=(9, 5))
    labels: list[str] = []
    dec, geom, prep, infer = [], [], [], []
    for r in results:
        b = r["baseline"]
        f = r["fused_cuda"]
        labels.extend([f"{r['model']}\nBaseline", f"{r['model']}\nFused CUDA"])
        dec.extend([b["decode_ms"], f["decode_ms"]])
        geom.extend([b["resize_crop_ms"], f["resize_crop_ms"]])
        prep.extend([b["preprocess_cpu_ms"] + b["h2d_fp32_ms"], f["preprocess_total_ms"]])
        infer.extend([b["inference_ms"], f["inference_ms"]])
    xs = np.arange(len(labels))
    d_a, g_a, p_a, i_a = np.array(dec), np.array(geom), np.array(prep), np.array(infer)
    ax.bar(xs, d_a, label="CPU Decode (PIL)")
    ax.bar(xs, g_a, bottom=d_a, label="CPU Resize + CenterCrop")
    ax.bar(xs, p_a, bottom=d_a + g_a, label="Convert + Layout + Norm + H2D")
    ax.bar(xs, i_a, bottom=d_a + g_a + p_a, label="GPU Model Inference (FP32)")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Total Time for 1,000 Images (ms)")
    ax.set_title("Paired ImageNetV2 E2E Breakdown (Amdahl's Law in Practice)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(chart_dir / "07_imagenetv2_e2e_breakdown.png", dpi=150)
    fig.savefig(chart_dir / "07_imagenetv2_e2e_breakdown.svg")
    plt.close(fig)

    # 8. Numerical parity (max/mean input & logit error; handles exact 0.00e+00 cleanly)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    models = [r["model"] for r in results]
    mx = np.arange(len(models))
    w = 0.25
    max_in = [r["parity"]["max_input_abs_err"] for r in results]
    mean_in = [r["parity"]["mean_input_abs_err"] for r in results]
    max_lg = [r["parity"]["max_logit_abs_err"] for r in results]
    ax.bar(mx - w, max_in, w, label="Max Input Abs Err")
    ax.bar(mx, mean_in, w, label="Mean Input Abs Err")
    ax.bar(mx + w, max_lg, w, label="Max Logit Abs Err")
    all_vals = max_in + mean_in + max_lg
    if all(v > 0 for v in all_vals):
        ax.set_yscale("log")
    else:
        ax.set_ylim(0.0, max(1e-7, max(all_vals) * 1.25))
        for i in range(len(models)):
            ax.text(
                i - w, max_in[i] + 3e-9, f"{max_in[i]:.1e}", ha="center", va="bottom", fontsize=7
            )
            ax.text(i, mean_in[i] + 3e-9, f"{mean_in[i]:.1e}", ha="center", va="bottom", fontsize=7)
            ax.text(
                i + w, max_lg[i] + 3e-9, f"{max_lg[i]:.1e}", ha="center", va="bottom", fontsize=7
            )
    ax.set_xticks(mx)
    ax.set_xticklabels(models)
    ax.set_ylabel("Absolute Error (bit-exact = 0.00e+00)")
    ax.set_title("ImageNetV2 Numerical Parity (Fused CUDA vs Torchvision CPU)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(chart_dir / "08_numerical_parity.png", dpi=150)
    fig.savefig(chart_dir / "08_numerical_parity.svg")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Paired ImageNetV2 Phase 11.2 evaluation")
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    parser.add_argument("--chart-dir", default=str(DEFAULT_CHART_DIR))
    args = parser.parse_args(argv)

    samples = _load_deterministic_samples(args.num_samples)
    print(f"Loaded {len(samples)} unique deterministic ImageNetV2 samples (trials={args.trials})")
    # Warm filesystem page cache once across selected images before alternating trials.
    for p, _ in samples:
        _ = p.read_bytes()

    import statistics

    results: list[dict[str, Any]] = []
    all_trials: dict[str, list[dict[str, Any]]] = {"resnet18": [], "resnet50": []}
    for model_name in ("resnet18", "resnet50"):
        for ti in range(args.trials):
            ff = (ti % 2) == 1
            r = _run_model(model_name, samples, batch_size=args.batch_size, fused_first=ff)
            r["trial_index"] = ti
            r["fused_first"] = ff
            all_trials[model_name].append(r)
            print(
                f"  [{model_name} t={ti + 1}/{args.trials} fused_first={ff}] "
                f"prep_sp={r['speedup_preprocess_stage']:.2f}x "
                f"e2e_sp={r['speedup_full_pipeline']:.3f}x "
                f"base={r['baseline']['total_ms']:.0f}ms fused={r['fused_cuda']['total_ms']:.0f}ms"
            )
        rows = all_trials[model_name]
        rows_sorted = sorted(rows, key=lambda x: float(x["speedup_full_pipeline"]))
        rep = dict(rows_sorted[len(rows_sorted) // 2])
        e2e_sps = [float(x["speedup_full_pipeline"]) for x in rows]
        prep_sps = [float(x["speedup_preprocess_stage"]) for x in rows]
        rep["trial_summary"] = {
            "trials": args.trials,
            "e2e_speedup_median": statistics.median(e2e_sps),
            "e2e_speedup_min": min(e2e_sps),
            "e2e_speedup_max": max(e2e_sps),
            "e2e_speedup_stdev": statistics.stdev(e2e_sps) if len(e2e_sps) > 1 else 0.0,
            "prep_speedup_median": statistics.median(prep_sps),
            "base_total_ms_median": statistics.median(
                [float(x["baseline"]["total_ms"]) for x in rows]
            ),
            "fused_total_ms_median": statistics.median(
                [float(x["fused_cuda"]["total_ms"]) for x in rows]
            ),
            "base_ips_median": statistics.median([float(x["baseline"]["img_per_s"]) for x in rows]),
            "fused_ips_median": statistics.median(
                [float(x["fused_cuda"]["img_per_s"]) for x in rows]
            ),
        }
        rep["all_trials"] = rows
        results.append(rep)
        p = rep["parity"]
        ts = rep["trial_summary"]
        agree_pct = p["top1_agreement"] * 100.0
        print(
            f"{model_name} MEDIAN ({args.trials} trials): "
            f"prep_sp={ts['prep_speedup_median']:.2f}x | "
            f"e2e_sp={ts['e2e_speedup_median']:.3f}x "
            f"[{ts['e2e_speedup_min']:.3f}..{ts['e2e_speedup_max']:.3f}] | "
            f"ips={ts['base_ips_median']:.1f}->{ts['fused_ips_median']:.1f} | "
            f"top1_agree={p['top1_agree_count']}/{rep['num_samples']} ({agree_pct:.2f}%) | "
            f"max_in={p['max_input_abs_err']:.2e} max_lg={p['max_logit_abs_err']:.2e}"
        )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")
    generate_e2e_charts(results, Path(args.chart_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
