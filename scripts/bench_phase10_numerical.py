"""Phase 10 three-backend numerical validation matrix (reference: PyTorch CPU FP32).

Preserves exact Phase 2.5 thresholds (strict_v1 and combined_v1):
- FP32 combined_v1: atol=1e-5, rtol=1.3e-6
- FP16 combined_v1: atol=1e-2, rtol=1e-2
Never weakens or tunes thresholds.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path.cwd()))

from engine.backends.onnxruntime import ONNXRuntimeBackend
from engine.backends.pytorch import PyTorchBackend
from engine.backends.tensorrt import TensorRTBackend
from engine.contracts.configuration import (
    BackendConfig,
    BackendType,
    DeviceKind,
    ExecutionMode,
    ModelIdentity,
    ModelSpec,
    PrecisionKind,
    PrecisionPolicy,
    TensorDType,
    TensorSpec,
)
from engine.contracts.requests import TensorPayload

BATCH_SIZES = (1, 2, 4, 8, 16, 32)
MODELS = {
    "tiny_conv": {"shape": (3, 16, 16), "out": 10, "onnx": "artifacts/onnx/tiny_conv_fp32.onnx"},
    "resnet18": {"shape": (3, 224, 224), "out": 1000, "onnx": "artifacts/onnx/resnet18_fp32.onnx"},
    "resnet50": {"shape": (3, 224, 224), "out": 1000, "onnx": "artifacts/onnx/resnet50_fp32.onnx"},
}


def _metrics(
    ref: np.ndarray[Any, Any], act: np.ndarray[Any, Any], *, is_fp16: bool
) -> dict[str, Any]:
    ref64 = ref.astype(np.float64)
    act64 = act.astype(np.float64)
    diff = np.abs(act64 - ref64)
    max_abs = float(np.max(diff))
    mean_abs = float(np.mean(diff))
    denom = np.maximum(np.abs(ref64), 1e-12)
    max_rel = float(np.max(diff / denom))
    r_flat = ref64.reshape(-1)
    a_flat = act64.reshape(-1)
    cos = float(np.dot(r_flat, a_flat) / (np.linalg.norm(r_flat) * np.linalg.norm(a_flat) + 1e-12))

    bs = ref.shape[0]
    top1_agree = float(np.mean(np.argmax(ref64, axis=1) == np.argmax(act64, axis=1)))
    k = min(5, ref.shape[1])
    overlaps = []
    for i in range(bs):
        r_top = set(np.argsort(ref64[i])[-k:].tolist())
        a_top = set(np.argsort(act64[i])[-k:].tolist())
        overlaps.append(len(r_top & a_top) / k)
    top5_overlap = float(np.mean(overlaps))
    nan_cnt = int(np.isnan(act64).sum())
    inf_cnt = int(np.isinf(act64).sum())

    atol, rtol = (1e-2, 1e-2) if is_fp16 else (1e-5, 1.3e-6)
    tol = atol + rtol * np.abs(ref64)
    fail_elems = int(np.sum(diff > tol))
    combined_pass = nan_cnt == 0 and inf_cnt == 0 and fail_elems == 0
    return {
        "max_abs": max_abs,
        "mean_abs": mean_abs,
        "max_rel": max_rel,
        "cosine": cos,
        "top1_agree": top1_agree,
        "top5_overlap": top5_overlap,
        "nan_count": nan_cnt,
        "inf_count": inf_cnt,
        "combined_v1_fail_elems": fail_elems,
        "total_elems": int(ref64.size),
        "combined_v1_pass": combined_pass,
        "atol": atol,
        "rtol": rtol,
    }


def _run_config(
    *,
    arch: str,
    label: str,
    backend_obj: Any,
    spec: ModelSpec,
    refs: dict[int, np.ndarray[Any, Any]],
    inputs: dict[int, np.ndarray[Any, Any]],
    is_fp16_tol: bool,
    fp16_io: bool = False,
) -> list[dict[str, Any]]:
    rows = []
    backend_obj.load(spec)
    backend_obj.warmup(1)
    try:
        for bs in BATCH_SIZES:
            arr = inputs[bs].astype(np.float16) if fp16_io else inputs[bs]
            t_dt = TensorDType.FLOAT16 if fp16_io else TensorDType.FLOAT32
            np_dt = np.float16 if fp16_io else np.float32
            out, _ = backend_obj.infer(TensorPayload("input", arr.shape, t_dt, arr.tobytes()), 0)
            act = np.frombuffer(out.data, dtype=np_dt).reshape(bs, MODELS[arch]["out"])
            m = _metrics(refs[bs], act, is_fp16=is_fp16_tol)
            m.update({"arch": arch, "config": label, "batch_size": bs})
            rows.append(m)
            status = "PASS" if m["combined_v1_pass"] else "FAIL"
            print(
                f"  [{arch:9s} {label:22s} bs={bs:2d}] {status} "
                f"maxAbs={m['max_abs']:.2e} meanAbs={m['mean_abs']:.2e} "
                f"cos={m['cosine']:.6f} top1={m['top1_agree']:.3f} top5={m['top5_overlap']:.3f} "
                f"fails={m['combined_v1_fail_elems']}",
                flush=True,
            )
    finally:
        backend_obj.unload()
    return rows


def main() -> int:
    builds = json.loads(Path("benchmarks/results/phase-10/engine_builds.json").read_text())
    all_rows: list[dict[str, Any]] = []

    for arch, meta in MODELS.items():
        print(f"\n=== Numerical Validation: {arch} ===", flush=True)
        in_shape = (-1, *meta["shape"])
        out_shape = (-1, meta["out"])
        rng = np.random.default_rng(42)
        inputs = {
            bs: np.ascontiguousarray(rng.standard_normal((bs, *meta["shape"]), dtype=np.float32))
            for bs in BATCH_SIZES
        }

        # Reference: PyTorch CPU FP32 (allow_tf32=False)
        pt_cpu = PyTorchBackend()
        pt_cpu.load(
            ModelSpec(
                ModelIdentity(arch, "1.0.0"),
                arch,
                TensorSpec("input", in_shape, TensorDType.FLOAT32),
                TensorSpec("logits", out_shape, TensorDType.FLOAT32),
                backend_config=BackendConfig(
                    backend=BackendType.PYTORCH,
                    device=DeviceKind.CPU,
                    warmup_iterations=1,
                    use_pretrained=(arch != "tiny_conv"),
                    seed=42,
                ),
            )
        )
        refs = {}
        try:
            for bs in BATCH_SIZES:
                out, _ = pt_cpu.infer(
                    TensorPayload(
                        "input", inputs[bs].shape, TensorDType.FLOAT32, inputs[bs].tobytes()
                    ),
                    0,
                )
                refs[bs] = np.frombuffer(out.data, dtype=np.float32).reshape(bs, meta["out"]).copy()
        finally:
            pt_cpu.unload()

        # PyTorch CUDA FP32
        all_rows.extend(
            _run_config(
                arch=arch,
                label="pytorch_cuda_fp32",
                backend_obj=PyTorchBackend(),
                spec=ModelSpec(
                    ModelIdentity(arch, "1.0.0"),
                    arch,
                    TensorSpec("input", in_shape, TensorDType.FLOAT32),
                    TensorSpec("logits", out_shape, TensorDType.FLOAT32),
                    backend_config=BackendConfig(
                        backend=BackendType.PYTORCH,
                        device=DeviceKind.CUDA,
                        warmup_iterations=1,
                        use_pretrained=(arch != "tiny_conv"),
                        seed=42,
                    ),
                ),
                refs=refs,
                inputs=inputs,
                is_fp16_tol=False,
            )
        )

        # ONNX Runtime CPU & CUDA FP32 (EXHAUSTIVE default)
        for dev in (DeviceKind.CPU, DeviceKind.CUDA):
            all_rows.extend(
                _run_config(
                    arch=arch,
                    label=f"ort_{dev.value}_fp32",
                    backend_obj=ONNXRuntimeBackend(),
                    spec=ModelSpec(
                        ModelIdentity(arch, "1.0.0"),
                        arch,
                        TensorSpec("input", in_shape, TensorDType.FLOAT32),
                        TensorSpec("logits", out_shape, TensorDType.FLOAT32),
                        backend_config=BackendConfig(
                            backend=BackendType.ONNXRUNTIME,
                            device=dev,
                            warmup_iterations=1,
                            artifact_path=meta["onnx"],
                        ),
                    ),
                    refs=refs,
                    inputs=inputs,
                    is_fp16_tol=False,
                )
            )

        # TensorRT CUDA variants
        trt_variants = [
            (
                f"{arch}_fp32_strict",
                "trt_cuda_fp32_strict",
                PrecisionKind.FP32,
                False,
                False,
                False,
            ),
            (f"{arch}_fp16_mixed", "trt_cuda_fp16_mixed", PrecisionKind.FP16, False, True, False),
            (f"{arch}_fp16_pure", "trt_cuda_fp16_pure", PrecisionKind.FP16, False, True, True),
        ]
        if f"{arch}_fp32_tf32" in builds:
            trt_variants.insert(
                1,
                (f"{arch}_fp32_tf32", "trt_cuda_fp32_tf32", PrecisionKind.FP32, True, False, False),
            )
        for bkey, label, prec, tf32, is_fp16_tol, fp16_io in trt_variants:
            ent = builds[bkey]
            io_dt = TensorDType.FLOAT16 if fp16_io else TensorDType.FLOAT32
            all_rows.extend(
                _run_config(
                    arch=arch,
                    label=label,
                    backend_obj=TensorRTBackend(),
                    spec=ModelSpec(
                        ModelIdentity(arch, "1.0.0"),
                        arch,
                        TensorSpec("input", in_shape, io_dt),
                        TensorSpec("logits", out_shape, io_dt),
                        backend_config=BackendConfig(
                            backend=BackendType.TENSORRT,
                            device=DeviceKind.CUDA,
                            precision=PrecisionPolicy(
                                requested=prec,
                                execution_mode=ExecutionMode.EXPERIMENTAL,
                                allow_tf32=tf32,
                            ),
                            warmup_iterations=1,
                            artifact_path=ent["engine_path"],
                            artifact_sha256=ent["engine_sha256"],
                            trt_profile_id=ent["profile"],
                            trt_fp16_io=fp16_io,
                        ),
                    ),
                    refs=refs,
                    inputs=inputs,
                    is_fp16_tol=is_fp16_tol,
                    fp16_io=fp16_io,
                )
            )

    out_path = Path("benchmarks/results/phase-10/numerical_matrix.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} ({len(all_rows)} rows)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
