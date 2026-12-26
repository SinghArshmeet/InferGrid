"""Phase 10 real-world ImageNetV2 (10,000 images) evaluation for native TensorRT 11.5.

Reuses the exact Phase 6.5/9 dataset manifest, preprocessing, ordering, labels,
metrics, bootstrap confidence intervals, and McNemar significance tests.
Preserves all historical PyTorch and ONNX Runtime evaluation directories unchanged.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))

from evaluation.adapters.pytorch import get_torchvision_categories
from evaluation.adapters.tensorrt import TensorRTEvaluationAdapter
from evaluation.config import DEFAULT_CACHE_ROOT, DEFAULT_RESULTS_ROOT
from evaluation.contracts import EvaluationConfig, EvaluationProfile
from evaluation.datasets.imagenet_v2 import load_or_build_imagenet_v2_manifest
from evaluation.runner import run_evaluation

BUILDS_JSON = Path("benchmarks/results/phase-10/engine_builds.json")


def main() -> None:
    builds = json.loads(BUILDS_JSON.read_text(encoding="utf-8"))
    dataset_root = DEFAULT_CACHE_ROOT / "imagenetv2"
    summary: dict[str, object] = {}

    jobs = (
        (
            "r18_trt_cuda_fp32_full",
            "resnet18",
            "resnet18_fp32_strict",
            "fp32",
            False,
            False,
            32,
            "r18_cuda_fp32_full",
        ),
        (
            "r50_trt_cuda_fp32_full",
            "resnet50",
            "resnet50_fp32_strict",
            "fp32",
            False,
            False,
            32,
            "r50_cuda_fp32_full",
        ),
        (
            "r18_trt_cuda_fp16_mixed_full",
            "resnet18",
            "resnet18_fp16_mixed",
            "fp16",
            False,
            False,
            32,
            "r18_cuda_fp32_full",
        ),
        (
            "r50_trt_cuda_fp16_mixed_full",
            "resnet50",
            "resnet50_fp16_mixed",
            "fp16",
            False,
            False,
            32,
            "r50_cuda_fp32_full",
        ),
        (
            "r18_trt_cuda_fp16_pure_full",
            "resnet18",
            "resnet18_fp16_pure",
            "fp16",
            False,
            True,
            32,
            "r18_cuda_fp32_full",
        ),
        (
            "r50_trt_cuda_fp16_pure_full",
            "resnet50",
            "resnet50_fp16_pure",
            "fp16",
            False,
            True,
            32,
            "r50_cuda_fp32_full",
        ),
    )

    for run_id, arch, bkey, prec, tf32, fp16_io, bs, ref_dir_name in jobs:
        ent = builds[bkey]
        cats = get_torchvision_categories(arch)
        ds_manifest = load_or_build_imagenet_v2_manifest(
            dataset_root,
            reference_categories=cats,
            verify_images=False,
        )
        ref_dir = DEFAULT_RESULTS_ROOT / ref_dir_name
        ref_logits = ref_dir / "logits.npz"
        cfg = EvaluationConfig(
            run_id=run_id,
            model_name=arch,
            backend="tensorrt",
            device="cuda",
            precision=prec,
            batch_size=bs,
            profile=EvaluationProfile.FULL,
            seed=42,
            dataset_name=ds_manifest.dataset_name,
            dataset_variant=ds_manifest.variant,
            num_classes=ds_manifest.num_classes,
            bootstrap_iterations=1000,
            research_diagnostic_only=(prec == "fp16"),
        )
        adapter = TensorRTEvaluationAdapter(
            model_name=arch,
            engine_path=str(ent["engine_path"]),
            precision=prec,
            allow_tf32=tf32,
            fp16_io=fp16_io,
            artifact_sha256=str(ent["engine_sha256"]),
            max_batch_size=32,
            profile_id=str(ent["profile"]),
            builder_opt_level=3,
        )
        out_dir = DEFAULT_RESULTS_ROOT / run_id
        metrics_file = out_dir / "metrics.json"
        if metrics_file.is_file():
            m = json.loads(metrics_file.read_text(encoding="utf-8"))
            if m.get("status") == "completed":
                cmp_file = out_dir / "comparison.json"
                cmp_dict = (
                    json.loads(cmp_file.read_text(encoding="utf-8")) if cmp_file.is_file() else None
                )
                summary[run_id] = {"metrics": m, "comparison": cmp_dict}
                cl = m["classification"]
                ca = m["calibration"]
                print(
                    f"=== Reusing completed {run_id}: top1={cl['top1_accuracy']:.4f} "
                    f"top5={cl['top5_accuracy']:.4f} nll={ca['negative_log_likelihood']:.4f} "
                    f"ece={ca['expected_calibration_error']:.4f} brier={ca['brier_score']:.4f} ===",
                    flush=True,
                )
                continue

        print(
            f"=== Evaluating {run_id} (10,000 images, ref={ref_dir_name}, "
            f"ref_logits_present={ref_logits.is_file()}) ===",
            flush=True,
        )
        res, cmp_res = run_evaluation(
            config=cfg,
            manifest=ds_manifest,
            adapter=adapter,
            results_root=DEFAULT_RESULTS_ROOT,
            resume=False,
            save_logits_npz=False,
            reference_logits_path=ref_logits if ref_logits.is_file() else None,
            reference_run_dir=ref_dir if ref_dir.is_dir() else None,
        )
        m = res.to_metrics_dict()
        cmp_dict = cmp_res.to_dict() if cmp_res is not None else None
        summary[run_id] = {
            "metrics": m,
            "comparison": cmp_dict,
            "reference_logits_present": ref_logits.is_file(),
        }
        cl = m["classification"]
        ca = m["calibration"]
        print(
            f"  OK top1={cl['top1_accuracy']:.4f} top5={cl['top5_accuracy']:.4f} "
            f"nll={ca['negative_log_likelihood']:.4f} ece={ca['expected_calibration_error']:.4f} "
            f"brier={ca['brier_score']:.4f}",
            flush=True,
        )
        if cmp_dict is not None:
            print(
                f"  VS {ref_dir_name}: deltaTop1={cmp_dict.get('top1_delta')} "
                f"disagree={cmp_dict.get('prediction_disagreement_rate')} "
                f"mcnemar_p={cmp_dict.get('mcnemar_p_value')}",
                flush=True,
            )

    out_summary = Path("benchmarks/results/phase-10/imagenetv2_trt_summary.json")
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {out_summary}", flush=True)


if __name__ == "__main__":
    main()
