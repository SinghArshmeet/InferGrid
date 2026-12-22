"""Command-line interface for InferGrid real-world model accuracy evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluation.adapters.pytorch import PyTorchEvaluationAdapter, get_torchvision_categories
from evaluation.config import DEFAULT_CACHE_ROOT, DEFAULT_RESULTS_ROOT
from evaluation.contracts import EvaluationConfig, EvaluationProfile
from evaluation.datasets.imagenet_v2 import download_imagenet_v2, load_or_build_imagenet_v2_manifest
from evaluation.runner import run_evaluation
from evaluation.visualization import generate_evaluation_charts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="InferGrid Model Accuracy Evaluation CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    dl = sub.add_parser(
        "download", help="Download, verify, and manifest ImageNetV2 MatchedFrequency"
    )
    dl.add_argument("--dataset-root", type=Path, default=DEFAULT_CACHE_ROOT / "imagenetv2")
    dl.add_argument("--skip-image-verify", action="store_true")

    run_p = sub.add_parser("run", help="Run a labeled evaluation profile")
    run_p.add_argument("--run-id", required=True)
    run_p.add_argument("--model", required=True, choices=["resnet18", "resnet50", "tiny_conv"])
    run_p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    run_p.add_argument("--precision", default="fp32", choices=["fp32", "fp16"])
    run_p.add_argument("--profile", default="smoke", choices=["smoke", "quick", "full"])
    run_p.add_argument("--batch-size", type=int, default=32)
    run_p.add_argument("--seed", type=int, default=42)
    run_p.add_argument("--dataset-root", type=Path, default=DEFAULT_CACHE_ROOT / "imagenetv2")
    run_p.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    run_p.add_argument("--reference-run-dir", type=Path, default=None)
    run_p.add_argument("--reference-logits-path", type=Path, default=None)
    run_p.add_argument("--save-logits", action="store_true")
    run_p.add_argument("--resume", action="store_true")
    run_p.add_argument("--bootstrap-iterations", type=int, default=1000)

    chart_p = sub.add_parser("charts", help="Generate PNG/SVG charts from completed run dirs")
    chart_p.add_argument("--run-dirs", nargs="+", type=Path, required=True)
    chart_p.add_argument("--output-dir", type=Path, required=True)

    args = parser.parse_args(argv)

    if args.command == "download":
        manifest = download_imagenet_v2(
            args.dataset_root,
            verify_images=not args.skip_image_verify,
        )
        print(json.dumps(manifest.to_summary_dict(), indent=2))
        return 0

    if args.command == "run":
        cats = get_torchvision_categories(args.model)
        manifest = load_or_build_imagenet_v2_manifest(
            args.dataset_root,
            reference_categories=cats,
            verify_images=False,
        )
        cfg = EvaluationConfig(
            run_id=args.run_id,
            model_name=args.model,
            backend="pytorch",
            device=args.device,
            precision=args.precision,
            batch_size=args.batch_size,
            profile=EvaluationProfile(args.profile),
            seed=args.seed,
            dataset_name=manifest.dataset_name,
            dataset_variant=manifest.variant,
            num_classes=manifest.num_classes,
            bootstrap_iterations=args.bootstrap_iterations,
            research_diagnostic_only=(args.precision == "fp16"),
        )
        adapter = PyTorchEvaluationAdapter(
            model_name=args.model,
            device=args.device,
            precision=args.precision,
            allow_tf32=False,
            seed=args.seed,
        )
        res, cmp_res = run_evaluation(
            config=cfg,
            manifest=manifest,
            adapter=adapter,
            results_root=args.results_root,
            resume=args.resume,
            save_logits_npz=args.save_logits,
            reference_logits_path=args.reference_logits_path,
            reference_run_dir=args.reference_run_dir,
        )
        print(json.dumps(res.to_metrics_dict(), indent=2))
        if cmp_res is not None:
            print(json.dumps({"comparison": cmp_res.to_dict()}, indent=2))
        return 0

    if args.command == "charts":
        cats = get_torchvision_categories("resnet18")
        paths = generate_evaluation_charts(args.run_dirs, args.output_dir, category_names=cats)
        print(f"Generated {len(paths)} chart files in {args.output_dir}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
