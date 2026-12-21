"""Command-line interface for running InferGrid PyTorch benchmarks."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from benchmarks.config import (
    BenchmarkConfig,
    BenchmarkMode,
    DeviceType,
    ExecutionProfile,
    ModelName,
    Precision,
)
from benchmarks.plotting import generate_charts
from benchmarks.reporting import save_suite_outputs
from benchmarks.runner import run_benchmark_suite


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks.cli",
        description="Run reproducible PyTorch CPU/GPU inference benchmarks for InferGrid.",
    )
    parser.add_argument(
        "--profile",
        type=ExecutionProfile,
        choices=list(ExecutionProfile),
        default=ExecutionProfile.SMOKE,
        help="Iteration profile (smoke, standard, extended).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        type=ModelName,
        choices=list(ModelName),
        default=[ModelName.RESNET18],
        help="Models to benchmark.",
    )
    parser.add_argument(
        "--devices",
        nargs="+",
        type=DeviceType,
        choices=list(DeviceType),
        default=[DeviceType.CPU, DeviceType.CUDA],
        help="Target execution devices.",
    )
    parser.add_argument(
        "--precisions",
        nargs="+",
        type=Precision,
        choices=list(Precision),
        default=[Precision.FP32, Precision.FP16],
        help="Numerical precisions to evaluate.",
    )
    parser.add_argument(
        "--batch-sizes",
        nargs="+",
        type=int,
        default=[1, 2, 4, 8, 16, 32],
        help="Batch sizes to test.",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        type=BenchmarkMode,
        choices=list(BenchmarkMode),
        default=[BenchmarkMode.MODEL_ONLY, BenchmarkMode.END_TO_END],
        help="Benchmark timing scopes.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument(
        "--allow-tf32",
        action="store_true",
        default=False,
        help="Explicitly allow TF32 for FP32 CUDA matmul/convolutions (default: strict FP32).",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=8,
        help="PyTorch intra-op CPU thread count (default: 8 physical cores).",
    )
    parser.add_argument(
        "--vram-headroom-mib",
        type=int,
        default=768,
        help="Minimum free VRAM safety headroom in MiB before launching a GPU config.",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        default=False,
        help="Skip downloading torchvision pretrained weights (uses seeded random init).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        default=False,
        help="Skip generating PNG/SVG charts.",
    )
    parser.add_argument(
        "--output-dir",
        default="benchmarks/results",
        help="Directory for JSON/CSV benchmark results.",
    )
    parser.add_argument(
        "--reports-dir",
        default="benchmarks/reports",
        help="Directory for Markdown reports and charts.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments, run benchmarks, save reports/charts, and return exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    config = BenchmarkConfig(
        models=tuple(args.models),
        devices=tuple(args.devices),
        precisions=tuple(args.precisions),
        batch_sizes=tuple(args.batch_sizes),
        modes=tuple(args.modes),
        profile=args.profile,
        seed=args.seed,
        allow_tf32=args.allow_tf32,
        cpu_threads=args.cpu_threads,
        vram_safety_headroom_mib=args.vram_headroom_mib,
        use_pretrained=not args.no_pretrained,
        output_dir=args.output_dir,
        reports_dir=args.reports_dir,
    )

    result = run_benchmark_suite(config)
    saved = save_suite_outputs(result, config.output_dir, config.reports_dir)
    print(f"Saved results to: {saved['results_dir']}")
    print(f"Saved report to:  {saved['report_md']}")

    if not args.no_plots:
        charts = generate_charts(result, saved["reports_dir"] / "charts")
        print(f"Generated {len(charts)} chart files in: {saved['reports_dir'] / 'charts'}")

    return 130 if result.interrupted else 0


if __name__ == "__main__":
    raise SystemExit(main())
