"""Reproducible Phase 10 offline TensorRT 11.5 engine compilation matrix."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path.cwd()))

from engine.tensorrt.builder import build_engine_subprocess
from engine.tensorrt.contracts import (
    DEFAULT_WORKSPACE_LIMIT_BYTES,
    TensorRTBuildConfig,
    TensorRTOptimizationProfile,
)

MODELS: dict[str, dict[str, Any]] = {
    "tiny_conv": {
        "onnx": "artifacts/onnx/tiny_conv_fp32.onnx",
        "shape": (3, 16, 16),
        "workspace": 256 * 1024 * 1024,
        "manifest": "artifacts/onnx/tiny_conv_fp32.manifest.json",
    },
    "resnet18": {
        "onnx": "artifacts/onnx/resnet18_fp32.onnx",
        "shape": (3, 224, 224),
        "workspace": DEFAULT_WORKSPACE_LIMIT_BYTES,
        "manifest": "artifacts/onnx/resnet18_fp32.manifest.json",
    },
    "resnet50": {
        "onnx": "artifacts/onnx/resnet50_fp32.onnx",
        "shape": (3, 224, 224),
        "workspace": DEFAULT_WORKSPACE_LIMIT_BYTES,
        "manifest": "artifacts/onnx/resnet50_fp32.manifest.json",
    },
}

SPECS: list[dict[str, Any]] = [
    # tiny_conv
    {
        "arch": "tiny_conv",
        "label": "tiny_conv_fp32_strict",
        "prec": "fp32",
        "tf32": False,
        "fp16_io": False,
        "min": 1,
        "opt": 16,
        "max": 32,
    },
    {
        "arch": "tiny_conv",
        "label": "tiny_conv_fp16_mixed",
        "prec": "fp16",
        "tf32": False,
        "fp16_io": False,
        "min": 1,
        "opt": 16,
        "max": 32,
    },
    {
        "arch": "tiny_conv",
        "label": "tiny_conv_fp16_pure",
        "prec": "fp16",
        "tf32": False,
        "fp16_io": True,
        "min": 1,
        "opt": 16,
        "max": 32,
    },
    # resnet18 primary precision matrix (dynamic 1-16-32)
    {
        "arch": "resnet18",
        "label": "resnet18_fp32_strict",
        "prec": "fp32",
        "tf32": False,
        "fp16_io": False,
        "min": 1,
        "opt": 16,
        "max": 32,
    },
    {
        "arch": "resnet18",
        "label": "resnet18_fp32_tf32",
        "prec": "fp32",
        "tf32": True,
        "fp16_io": False,
        "min": 1,
        "opt": 16,
        "max": 32,
    },
    {
        "arch": "resnet18",
        "label": "resnet18_fp16_mixed",
        "prec": "fp16",
        "tf32": False,
        "fp16_io": False,
        "min": 1,
        "opt": 16,
        "max": 32,
    },
    {
        "arch": "resnet18",
        "label": "resnet18_fp16_pure",
        "prec": "fp16",
        "tf32": False,
        "fp16_io": True,
        "min": 1,
        "opt": 16,
        "max": 32,
    },
    # resnet18 profile comparison (dynamic opt=4, opt=8 vs fixed 1 and 16)
    {
        "arch": "resnet18",
        "label": "resnet18_fp32_opt4",
        "prec": "fp32",
        "tf32": False,
        "fp16_io": False,
        "min": 1,
        "opt": 4,
        "max": 32,
    },
    {
        "arch": "resnet18",
        "label": "resnet18_fp32_opt8",
        "prec": "fp32",
        "tf32": False,
        "fp16_io": False,
        "min": 1,
        "opt": 8,
        "max": 32,
    },
    {
        "arch": "resnet18",
        "label": "resnet18_fp32_fixed1",
        "prec": "fp32",
        "tf32": False,
        "fp16_io": False,
        "min": 1,
        "opt": 1,
        "max": 1,
    },
    {
        "arch": "resnet18",
        "label": "resnet18_fp32_fixed16",
        "prec": "fp32",
        "tf32": False,
        "fp16_io": False,
        "min": 16,
        "opt": 16,
        "max": 16,
    },
    # resnet50 primary precision matrix (dynamic 1-16-32, 1 GiB workspace)
    {
        "arch": "resnet50",
        "label": "resnet50_fp32_strict",
        "prec": "fp32",
        "tf32": False,
        "fp16_io": False,
        "min": 1,
        "opt": 16,
        "max": 32,
    },
    {
        "arch": "resnet50",
        "label": "resnet50_fp32_tf32",
        "prec": "fp32",
        "tf32": True,
        "fp16_io": False,
        "min": 1,
        "opt": 16,
        "max": 32,
    },
    {
        "arch": "resnet50",
        "label": "resnet50_fp16_mixed",
        "prec": "fp16",
        "tf32": False,
        "fp16_io": False,
        "min": 1,
        "opt": 16,
        "max": 32,
    },
    {
        "arch": "resnet50",
        "label": "resnet50_fp16_pure",
        "prec": "fp16",
        "tf32": False,
        "fp16_io": True,
        "min": 1,
        "opt": 16,
        "max": 32,
    },
]


def main() -> int:
    cache_dir = Path("artifacts/tensorrt")
    out_path = Path("benchmarks/results/phase-10/engine_builds.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}

    for spec in SPECS:
        meta = MODELS[spec["arch"]]
        mdata = json.loads(Path(meta["manifest"]).read_text(encoding="utf-8"))
        profile = TensorRTOptimizationProfile(
            input_name="input",
            non_batch_shape=meta["shape"],
            min_batch=spec["min"],
            opt_batch=spec["opt"],
            max_batch=spec["max"],
        )
        bcfg = TensorRTBuildConfig(
            profile=profile,
            precision=spec["prec"],
            allow_tf32=spec["tf32"],
            fp16_io=spec["fp16_io"],
            workspace_limit_bytes=meta["workspace"],
            builder_opt_level=3,
            use_timing_cache=True,
        )
        print(
            f"Building {spec['label']} (profile={profile.profile_id}, "
            f"mode={bcfg.precision_mode.value})...",
            flush=True,
        )
        res = build_engine_subprocess(
            source_onnx=Path(meta["onnx"]),
            expected_onnx_sha256=mdata["artifact_sha256"],
            source_weights_sha256=mdata["source_weight_sha256"],
            model_architecture=spec["arch"],
            build_config=bcfg,
            cache_dir=cache_dir,
            timeout_s=300.0,
        )
        res["label"] = spec["label"]
        res["arch"] = spec["arch"]
        res["precision"] = spec["prec"]
        res["fp16_io"] = spec["fp16_io"]
        results[spec["label"]] = res
        print(
            f"  -> {spec['label']}: hit={res['cache_hit']} t={res['build_duration_s']}s "
            f"size={round(res['engine_size_bytes'] / 1048576, 2)}MiB "
            f"peak={res['peak_build_vram_mib']}MiB tc_hit={res['timing_cache_hit']} "
            f"warn={len(res['warnings'])}",
            flush=True,
        )

    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
