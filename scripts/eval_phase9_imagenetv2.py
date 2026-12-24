"""Phase 9 real-world ImageNetV2 (10,000 images) evaluation for ONNX Runtime FP32.

Reuses the exact Phase 6.5 dataset manifest, preprocessing, ordering, labels,
metrics, bootstrap confidence intervals, and McNemar significance tests.
Preserves all historical PyTorch evaluation directories unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path

from evaluation.adapters.onnxruntime import ONNXRuntimeEvaluationAdapter
from evaluation.adapters.pytorch import get_torchvision_categories
from evaluation.config import DEFAULT_CACHE_ROOT, DEFAULT_RESULTS_ROOT
from evaluation.contracts import EvaluationConfig, EvaluationProfile
from evaluation.datasets.imagenet_v2 import load_or_build_imagenet_v2_manifest
from evaluation.runner import run_evaluation

ONNX_DIR = Path("artifacts/onnx")


def main() -> None:
    dataset_root = DEFAULT_CACHE_ROOT / "imagenetv2"
    summary: dict[str, object] = {}

    jobs = (
        ("r18_ort_cuda_fp32_full", "resnet18", "cuda", 32, "r18_cuda_fp32_full"),
        ("r50_ort_cuda_fp32_full", "resnet50", "cuda", 32, "r50_cuda_fp32_full"),
        ("r18_ort_cpu_fp32_full", "resnet18", "cpu", 32, "r18_cpu_fp32_full"),
        ("r50_ort_cpu_fp32_full", "resnet50", "cpu", 32, "r50_cpu_fp32_full"),
    )

    for run_id, arch, dev, bs, ref_dir_name in jobs:
        onnx_path = ONNX_DIR / f"{arch}_fp32.onnx"
        manifest_meta = json.loads(
            (ONNX_DIR / f"{arch}_fp32.manifest.json").read_text(encoding="utf-8")
        )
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
            backend="onnxruntime",
            device=dev,
            precision="fp32",
            batch_size=bs,
            profile=EvaluationProfile.FULL,
            seed=42,
            dataset_name=ds_manifest.dataset_name,
            dataset_variant=ds_manifest.variant,
            num_classes=ds_manifest.num_classes,
            bootstrap_iterations=1000,
            research_diagnostic_only=False,
        )
        adapter = ONNXRuntimeEvaluationAdapter(
            model_name=arch,
            onnx_path=str(onnx_path),
            device=dev,
            precision="fp32",
            graph_opt_level="all",
            enable_io_binding=False,
            artifact_sha256=str(manifest_meta["artifact_sha256"]),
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

        print(f"=== Evaluating {run_id} (10,000 images, ref={ref_dir_name}) ===", flush=True)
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
        entry: dict[str, object] = {
            "metrics": m,
            "comparison": cmp_res.to_dict() if cmp_res is not None else None,
        }
        summary[run_id] = entry
        cl = m["classification"]
        ca = m["calibration"]
        print(
            f"  OK top1={cl['top1_accuracy']:.4f} top5={cl['top5_accuracy']:.4f} "
            f"nll={ca['negative_log_likelihood']:.4f} ece={ca['expected_calibration_error']:.4f} "
            f"brier={ca['brier_score']:.4f}",
            flush=True,
        )
        if cmp_res is not None:
            cd = cmp_res.to_dict()
            print(
                f"  VS {ref_dir_name}: deltaTop1={cd.get('top1_delta')} "
                f"disagree={cd.get('prediction_disagreement_rate')} "
                f"mcnemar_p={cd.get('mcnemar_p_value')}",
                flush=True,
            )

    out_path = Path("benchmarks/results/phase-09/phase9_imagenetv2_summary.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved ImageNetV2 summary to {out_path}", flush=True)


if __name__ == "__main__":
    main()
