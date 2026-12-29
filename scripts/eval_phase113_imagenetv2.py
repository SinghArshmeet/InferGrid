"""Phase 11.3 paired ImageNetV2 postprocessing evaluation (ResNet-18 & ResNet-50).

Evaluates >=1,000 unique ImageNetV2 samples across 5 alternating trials comparing:
  1. pytorch_softmax_topk : PyTorch GPU softmax + topk + D2H Top-5
  2. custom_cuda_softmax  : Custom CUDA fused_online softmax (full [B, C] D2H + CPU topk)
  3. custom_cuda_topk     : Custom CUDA Top-5 directly on logits (no probs)
  4. fused_cuda_postproc  : Custom CUDA single-kernel exact online softmax + Top-5 (B*K*12 D2H)
  5. separate_cuda_post   : Custom CUDA separate softmax + Top-5 (2 launches, [B, C] intermediate)

Uses identical images, ordering, preprocessing, weights, and TF32=False strict FP32.
Measures exact Top-1 / Top-5 agreement, Top-1 / Top-5 accuracy, max probability error,
postprocessing latency (kernel + D2H), throughput, and host transfer bytes.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
from engine.native.postprocess import PostprocessWorkspace, softmax_cuda
from engine.native.preprocess import IMAGENET_MEAN, IMAGENET_STD
from evaluation.config import DEFAULT_CACHE_ROOT
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "benchmarks" / "results" / "phase-11-3"


def _smi() -> dict[str, str]:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return {"temp_c": "?", "power": "?", "clock_sm": "?", "pstate": "?"}
    raw = subprocess.check_output(  # noqa: S603
        [exe, "--query-gpu=temperature.gpu,power.draw,clocks.sm,pstate", "--format=csv,noheader"],
        text=True,
    ).strip()
    p = [x.strip() for x in raw.split(",")]
    return {"temp_c": p[0], "power": p[1], "clock_sm": p[2], "pstate": p[3]}


def _load_samples(num_samples: int) -> list[tuple[Path, int]]:
    root = DEFAULT_CACHE_ROOT / "imagenetv2"
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    extracted = root / str(
        manifest.get("extracted_dirname", "imagenetv2-matched-frequency-format-val")
    )
    samples = manifest["samples"]
    step = max(1, len(samples) // num_samples)
    picked = samples[::step][:num_samples]
    ids = [str(s["sample_id"]) for s in picked]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate sample IDs detected")
    return [(extracted / s["relative_path"], int(s["label"])) for s in picked]


def _eval_model(
    torch: Any,
    model_name: str,
    samples: list[tuple[Path, int]],
    *,
    batch_size: int,
    trials: int,
    k: int = 5,
) -> dict[str, Any]:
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

    tf = transforms.Compose(
        [
            transforms.Resize(resize_sz, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(IMAGENET_MEAN), std=list(IMAGENET_STD)),
        ]
    )

    # Pre-run forward inference once to cache paired FP32 GPU logits per batch.
    # (Eliminates JPEG decode noise when comparing postprocessing methods identically.)
    print(f"  Caching {len(samples)} {model_name} logits batches (bs={batch_size})...")
    batches_cpu: list[np.ndarray[Any, Any]] = []
    batches_gpu: list[Any] = []
    labels_all: list[list[int]] = []
    infer_ms_total = 0.0
    ev_f: Any = torch.cuda.Event
    e0, e1 = ev_f(enable_timing=True), ev_f(enable_timing=True)

    with torch.inference_mode():
        # Warmup model & GPU clocks
        dummy = torch.zeros((batch_size, 3, 224, 224), dtype=torch.float32, device="cuda")
        for _ in range(10):
            _ = model(dummy)
        torch.cuda.synchronize()
        for start in range(0, len(samples), batch_size):
            chunk = samples[start : start + batch_size]
            xb = torch.stack([tf(Image.open(p).convert("RGB")) for p, _ in chunk]).cuda()
            e0.record()
            lg = model(xb).contiguous()
            e1.record()
            e1.synchronize()
            infer_ms_total += float(e0.elapsed_time(e1))
            batches_gpu.append(lg)
            batches_cpu.append(lg.cpu().numpy())
            labels_all.append([lbl for _, lbl in chunk])

    n_samples = len(samples)
    ws = PostprocessWorkspace(batch_size, 1000, max_k=k)
    methods = [
        "pytorch_softmax_topk",
        "custom_cuda_softmax",
        "separate_cuda_postproc",
        "fused_cuda_postproc",
        "topk_logits_only",
    ]
    py_rng = random.Random(1134 if model_name == "resnet18" else 1135)  # noqa: S311

    # Capture accuracy & agreement on deterministic pass
    ref_top1: list[int] = []
    ref_top5: list[list[int]] = []
    ref_probs: list[np.ndarray[Any, Any]] = []
    gt_flat: list[int] = []
    for lg_cpu, lbls in zip(batches_cpu, labels_all, strict=True):
        # Exact FP64 softmax reference for probability accuracy checks
        x64 = lg_cpu.astype(np.float64)
        x64 -= x64.max(axis=-1, keepdims=True)
        e = np.exp(x64)
        p64 = (e / e.sum(axis=-1, keepdims=True)).astype(np.float32)
        for row_i, lbl in enumerate(lbls):
            order = np.argsort(-lg_cpu[row_i], kind="stable")[:k]
            ref_top1.append(int(order[0]))
            ref_top5.append([int(x) for x in order])
            ref_probs.append(p64[row_i, order])
            gt_flat.append(lbl)

    trial_totals_ms: dict[str, list[float]] = {m: [] for m in methods}
    trial_kernel_ms: dict[str, list[float]] = {m: [] for m in methods}
    trial_d2h_bytes: dict[str, int] = {
        "pytorch_softmax_topk": n_samples * k * 12,
        "custom_cuda_softmax": n_samples * 1000 * 4,
        "separate_cuda_postproc": n_samples * k * 12,
        "fused_cuda_postproc": n_samples * k * 12,
        "topk_logits_only": n_samples * k * 12,
    }
    agreement_stats: dict[str, dict[str, float]] = {}

    for tr in range(trials):
        order = list(methods)
        py_rng.shuffle(order)
        for m in order:
            tot_ms = 0.0
            kern_ms = 0.0
            top1_ok = 0
            top5_ok = 0
            top1_agree = 0
            top5_agree = 0
            max_p_err = 0.0
            idx_cursor = 0

            for lg_cpu, lg_gpu in zip(batches_cpu, batches_gpu, strict=True):
                bs = lg_cpu.shape[0]
                if m == "pytorch_softmax_topk":
                    t0 = time.perf_counter()
                    e0.record()
                    pv, pi = torch.topk(torch.softmax(lg_gpu, dim=-1), k, dim=-1)
                    e1.record()
                    e1.synchronize()
                    kern_ms += float(e0.elapsed_time(e1))
                    pv_np = pv.cpu().numpy()
                    pi_np = pi.cpu().numpy()
                    tot_ms += (time.perf_counter() - t0) * 1000.0
                elif m == "custom_cuda_softmax":
                    t0 = time.perf_counter()
                    probs_np, pt = softmax_cuda(lg_cpu, variant="fused_online", block_size=256)
                    kern_ms += pt.kernel_ms
                    pi_np = np.argsort(-probs_np, axis=-1, kind="stable")[:, :k]
                    pv_np = np.take_along_axis(probs_np, pi_np, axis=-1)
                    tot_ms += (time.perf_counter() - t0) * 1000.0
                elif m == "separate_cuda_postproc":
                    t0 = time.perf_counter()
                    ws.copy_logits_from_torch_tensor(lg_gpu)
                    pt = ws.run_separate_resident(bs, 1000, k, block_size=256)
                    kern_ms += pt.kernel_ms
                    pv_np, pi_np = ws.download_topk(bs, k, expected_generation=pt.output_generation)
                    tot_ms += (time.perf_counter() - t0) * 1000.0
                elif m == "fused_cuda_postproc":
                    t0 = time.perf_counter()
                    ws.copy_logits_from_torch_tensor(lg_gpu)
                    pt = ws.run_fused_resident(bs, 1000, k, compute_probs=True, block_size=256)
                    kern_ms += pt.kernel_ms
                    pv_np, pi_np = ws.download_topk(bs, k, expected_generation=pt.output_generation)
                    tot_ms += (time.perf_counter() - t0) * 1000.0
                else:
                    t0 = time.perf_counter()
                    ws.copy_logits_from_torch_tensor(lg_gpu)
                    pt = ws.run_fused_resident(bs, 1000, k, compute_probs=False, block_size=256)
                    kern_ms += pt.kernel_ms
                    pv_np, pi_np = ws.download_topk(bs, k, expected_generation=pt.output_generation)
                    tot_ms += (time.perf_counter() - t0) * 1000.0

                if tr == 0:
                    for r_i in range(bs):
                        g = idx_cursor + r_i
                        pred_k = [int(x) for x in pi_np[r_i]]
                        if pred_k[0] == gt_flat[g]:
                            top1_ok += 1
                        if gt_flat[g] in pred_k:
                            top5_ok += 1
                        if pred_k[0] == ref_top1[g]:
                            top1_agree += 1
                        if pred_k == ref_top5[g]:
                            top5_agree += 1
                        if m != "topk_logits_only":
                            diff = float(np.max(np.abs(pv_np[r_i] - ref_probs[g])))
                            max_p_err = max(max_p_err, diff)
                    idx_cursor += bs

            trial_totals_ms[m].append(tot_ms)
            trial_kernel_ms[m].append(kern_ms)
            if tr == 0:
                agreement_stats[m] = {
                    "top1_acc": top1_ok / n_samples,
                    "top5_acc": top5_ok / n_samples,
                    "top1_agree_vs_f64_ref": top1_agree / n_samples,
                    "top5_exact_agree_vs_f64_ref": top5_agree / n_samples,
                    "max_prob_abs_err": max_p_err,
                }

    summary: dict[str, Any] = {}
    for m in methods:
        med_tot = statistics.median(trial_totals_ms[m])
        med_k = statistics.median(trial_kernel_ms[m])
        summary[m] = {
            "total_ms_p50": med_tot,
            "kernel_ms_p50": med_k,
            "total_trials_ms": trial_totals_ms[m],
            "kernel_trials_ms": trial_kernel_ms[m],
            "throughput_samples_per_s": n_samples / (med_tot * 1e-3),
            "host_d2h_bytes": trial_d2h_bytes[m],
            "kernel_launches_per_batch": 2
            if m in ("pytorch_softmax_topk", "separate_cuda_postproc")
            else 1,
            **agreement_stats[m],
        }
        print(
            f"  {model_name} {m:24s} | total={med_tot:6.2f}ms kern={med_k:5.2f}ms "
            f"| Top1={agreement_stats[m]['top1_acc'] * 100:.2f}% "
            f"Top5={agreement_stats[m]['top5_acc'] * 100:.2f}% "
            f"Agree1={agreement_stats[m]['top1_agree_vs_f64_ref'] * 100:.2f}% "
            f"Agree5={agreement_stats[m]['top5_exact_agree_vs_f64_ref'] * 100:.2f}% "
            f"maxErr={agreement_stats[m]['max_prob_abs_err']:.2e}"
        )

    return {
        "model": model_name,
        "num_samples": n_samples,
        "batch_size": batch_size,
        "trials": trials,
        "k": k,
        "model_inference_ms_total": infer_ms_total,
        "methods": summary,
        "smi_after": _smi(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--trials", type=int, default=5)
    args = parser.parse_args()

    import torch

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    samples = _load_samples(args.samples)
    print(f"Loaded {len(samples)} unique ImageNetV2 samples; pre-SMI={_smi()}")
    results = {
        "phase": "11.3",
        "num_samples": len(samples),
        "batch_size": args.batch_size,
        "trials": args.trials,
        "models": [
            _eval_model(torch, "resnet18", samples, batch_size=args.batch_size, trials=args.trials),
            _eval_model(torch, "resnet50", samples, batch_size=args.batch_size, trials=args.trials),
        ],
    }
    out_path = OUT_DIR / "imagenetv2_postprocess.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
