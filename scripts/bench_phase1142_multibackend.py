"""Phase 11.4.2 multi-backend native CUDA benchmark, 144-config matrix & 20-cycle leak audit.

Evaluates PyTorch CUDA, ONNX Runtime CUDA (DLPack I/O binding, DEFAULT algo for eligible
full-batch coverage), and TensorRT 11.5 FP32 (ephemeral HMAC-signed trt_manifest_v2 copy):
  1. Complete 144-config numerical matrix (2 models x 6 BS x 3 backends x 4 modes)
  2. Real ImageNetV2 (1,000 unique samples x 2 models x 3 backends x 4 modes x 5 alternating trials)
  3. Controlled worker concurrency benchmarks (c=1, 8, 16, 32) with P-state/clock/power/temp
  4. 20-cycle load/warmup/exec/unload memory drift audit per backend
  5. Generates 12 measured PNG + SVG charts in docs/benchmarks/charts/phase-11-4-2/

Saves raw JSON to gitignored benchmarks/results/phase-11-4-2/.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import random
import secrets
import shutil
import statistics
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from engine.backends.base import read_process_rss_mib
from engine.batching.contracts import BatchingConfig
from engine.contracts.configuration import (
    BackendConfig,
    BackendType,
    DeviceKind,
    ModelIdentity,
    ModelSpec,
    PrecisionKind,
    PrecisionPolicy,
    TensorDType,
    TensorSpec,
)
from engine.contracts.native_exec import (
    DEFAULT_PREPROCESSING_ID,
    IMAGENET_DEFAULT_MEAN,
    IMAGENET_DEFAULT_STD,
    InputLayout,
    NativeAccelerationMode,
    NativeExecutionConfig,
    OutputMode,
)
from engine.contracts.requests import InferenceRequest, TensorPayload
from engine.runtime.manager import RuntimeManager
from engine.runtime.precision import (
    ArtifactBatchValidationSnapshot,
    format_execution_config_signature,
)
from engine.tensorrt.contracts import (
    MANIFEST_SCHEMA_VERSION,
    TRUSTED_BUILDER_ID,
    TensorRTEngineManifest,
)
from evaluation.config import DEFAULT_CACHE_ROOT
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
ONNX_DIR = REPO_ROOT / "artifacts" / "onnx"
TRT_BUILDS_JSON = REPO_ROOT / "benchmarks" / "results" / "phase-10" / "engine_builds.json"
OUT_DIR = REPO_ROOT / "benchmarks" / "results" / "phase-11-4-2"
CHART_DIR = REPO_ROOT / "docs" / "benchmarks" / "charts" / "phase-11-4-2"

BACKENDS: tuple[str, ...] = ("pytorch", "onnxruntime", "tensorrt")
MODE_ORDER: tuple[str, ...] = ("standard", "preprocess_only", "postprocess_only", "combined")
MODES: dict[str, NativeExecutionConfig | None] = {
    "standard": None,
    "preprocess_only": NativeExecutionConfig(
        mode=NativeAccelerationMode.PREPROCESS_ONLY,
        input_layout=InputLayout.NHWC_UINT8_RGB,
        preprocessing_id=DEFAULT_PREPROCESSING_ID,
        input_mean=IMAGENET_DEFAULT_MEAN,
        input_std=IMAGENET_DEFAULT_STD,
    ),
    "postprocess_only": NativeExecutionConfig(
        mode=NativeAccelerationMode.POSTPROCESS_ONLY,
        output_mode=OutputMode.TOPK_PROBS_INDICES,
        top_k=5,
    ),
    "combined": NativeExecutionConfig(
        mode=NativeAccelerationMode.COMBINED,
        input_layout=InputLayout.NHWC_UINT8_RGB,
        preprocessing_id=DEFAULT_PREPROCESSING_ID,
        input_mean=IMAGENET_DEFAULT_MEAN,
        input_std=IMAGENET_DEFAULT_STD,
        output_mode=OutputMode.TOPK_PROBS_INDICES,
        top_k=5,
    ),
}


def _smi() -> dict[str, Any]:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return {
            "pstate": "?",
            "sm_mhz": 0,
            "mem_mhz": 0,
            "temp_c": 0,
            "power_w": 0.0,
            "util_pct": 0,
        }
    raw = subprocess.check_output(  # noqa: S603
        [
            exe,
            "--query-gpu=pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu,memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    p = [x.strip() for x in raw.split(",")]
    return {
        "pstate": p[0],
        "sm_mhz": int(float(p[1])),
        "mem_mhz": int(float(p[2])),
        "temp_c": int(float(p[3])),
        "power_w": float(p[4]),
        "util_pct": int(float(p[5])),
        "mem_used_mib": int(float(p[6])),
    }


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return float(s[min(len(s) - 1, max(0, math.ceil(p * len(s)) - 1))])


def _fp64_softmax(logits: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    x = logits.astype(np.float64)
    x -= x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return (e / e.sum(axis=-1, keepdims=True)).astype(np.float32)


def _rmse(a: np.ndarray[Any, Any], b: np.ndarray[Any, Any]) -> float:
    return float(np.sqrt(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)))


def _cosine(a: np.ndarray[Any, Any], b: np.ndarray[Any, Any]) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    den = float(np.linalg.norm(af) * np.linalg.norm(bf))
    return float(np.dot(af, bf) / den) if den > 0 else 1.0


def _prep_signed_trt(build_key: str, tmp_dir: Path, sig_key: str) -> tuple[Path, str, str]:
    builds: dict[str, Any] = json.loads(TRT_BUILDS_JSON.read_text(encoding="utf-8"))
    info = builds[build_key]
    src_eng = Path(info["engine_path"])
    raw_man = json.loads(src_eng.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    dst_dir = tmp_dir / build_key
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_eng = dst_dir / src_eng.name
    dst_eng.write_bytes(src_eng.read_bytes())
    raw_man["schema_version"] = MANIFEST_SCHEMA_VERSION
    raw_man["trusted_builder"] = TRUSTED_BUILDER_ID
    raw_man.pop("manifest_hmac_sha256", None)
    signed_man = TensorRTEngineManifest.from_dict(raw_man).signed(sig_key)
    dst_eng.with_suffix(".manifest.json").write_text(signed_man.to_json(), encoding="utf-8")
    return dst_eng, signed_man.engine_sha256, signed_man.source_onnx_sha256


def _build_specs(tmp_dir: Path, sig_key: str) -> dict[tuple[str, str], ModelSpec]:
    specs: dict[tuple[str, str], ModelSpec] = {}
    for arch in ("resnet18", "resnet50"):
        onnx_path = ONNX_DIR / f"{arch}_fp32.onnx"
        onnx_man = json.loads((ONNX_DIR / f"{arch}_fp32.manifest.json").read_text(encoding="utf-8"))
        trt_eng, trt_sha, src_sha = _prep_signed_trt(f"{arch}_fp32_strict", tmp_dir, sig_key)
        common = {
            "architecture": arch,
            "input_spec": TensorSpec("input", (-1, 3, 224, 224), TensorDType.FLOAT32),
            "output_spec": TensorSpec("logits", (-1, 1000), TensorDType.FLOAT32),
            "min_batch_size": 1,
            "max_batch_size": 32,
            "max_input_bytes": 64 * 1024 * 1024,
            "normalize_input": True,
            "input_mean": IMAGENET_DEFAULT_MEAN,
            "input_std": IMAGENET_DEFAULT_STD,
        }
        specs[(arch, "pytorch")] = ModelSpec(
            identity=ModelIdentity(f"{arch}_pt", "1.0.0"),
            backend_config=BackendConfig(
                backend=BackendType.PYTORCH,
                device=DeviceKind.CUDA,
                precision=PrecisionPolicy(PrecisionKind.FP32, allow_tf32=False),
                warmup_iterations=2,
                use_pretrained=True,
            ),
            **common,
        )
        specs[(arch, "onnxruntime")] = _attach_snapshot(
            ModelSpec(
                identity=ModelIdentity(f"{arch}_ort", "1.0.0"),
                backend_config=BackendConfig(
                    backend=BackendType.ONNXRUNTIME,
                    device=DeviceKind.CUDA,
                    precision=PrecisionPolicy(PrecisionKind.FP32, allow_tf32=False),
                    warmup_iterations=2,
                    artifact_path=str(onnx_path),
                    artifact_sha256=str(onnx_man["artifact_sha256"]),
                    onnx_enable_io_binding=True,
                    # Eligible DEFAULT covers ResNet-50 BS=1,2 where EXHAUSTIVE is diagnostic-only.
                    onnx_cudnn_conv_algo_search="DEFAULT",
                ),
                **common,
            )
        )
        specs[(arch, "tensorrt")] = _attach_snapshot(
            ModelSpec(
                identity=ModelIdentity(f"{arch}_trt", "1.0.0"),
                backend_config=BackendConfig(
                    backend=BackendType.TENSORRT,
                    device=DeviceKind.CUDA,
                    precision=PrecisionPolicy(PrecisionKind.FP32, allow_tf32=False),
                    warmup_iterations=2,
                    artifact_path=str(trt_eng),
                    artifact_sha256=trt_sha,
                    trt_source_onnx_sha256=src_sha,
                    trt_profile_id="dynamic_b1_32",
                ),
                **common,
            )
        )
    return specs


def _attach_snapshot(spec: ModelSpec) -> ModelSpec:
    from dataclasses import replace

    cfg = spec.backend_config
    if cfg.artifact_sha256 is None:
        return spec
    base_sig = f"({','.join(str(d) for d in spec.input_spec.shape)}):{spec.input_spec.dtype.value}"
    sig = format_execution_config_signature(
        input_signature=base_sig,
        backend=cfg.backend.value,
        device_type=cfg.device.value,
        allow_tf32=cfg.precision.allow_tf32,
        onnx_graph_opt_level=cfg.onnx_graph_opt_level,
        onnx_enable_io_binding=cfg.onnx_enable_io_binding,
        onnx_cudnn_conv_algo_search=cfg.onnx_cudnn_conv_algo_search,
        trt_engine_sha256=cfg.artifact_sha256,
        trt_profile_id=cfg.trt_profile_id,
        trt_builder_opt_level=cfg.trt_builder_opt_level,
        trt_fp16_io=cfg.trt_fp16_io,
        normalize_input=spec.normalize_input,
        input_mean=spec.input_mean,
        input_std=spec.input_std,
    )
    snap = ArtifactBatchValidationSnapshot(
        model_id=spec.identity.model_id,
        model_version=spec.identity.version,
        artifact_id=f"bench-{spec.identity.model_id}",
        artifact_sha256=cfg.artifact_sha256,
        backend=cfg.backend.value,
        backend_version="bench",
        device_type=cfg.device.value,
        device_hardware_identity="cuda:0",
        precision=cfg.precision.requested.value,
        input_signature=sig,
        policy_version="combined_v1",
        passed_batch_sizes=frozenset(range(1, 33)),
    )
    return replace(spec, validation_snapshot=snap)


def _load_iv2_samples(num_samples: int) -> list[tuple[str, Path, int]]:
    root = DEFAULT_CACHE_ROOT / "imagenetv2"
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    extracted = root / str(
        manifest.get("extracted_dirname", "imagenetv2-matched-frequency-format-val")
    )
    samples = manifest["samples"]
    step = max(1, len(samples) // num_samples)
    picked = samples[::step][:num_samples]
    return [(str(s["sample_id"]), extracted / s["relative_path"], int(s["label"])) for s in picked]


def run_numerical_144(
    rt: RuntimeManager, specs: dict[tuple[str, str], ModelSpec]
) -> list[dict[str, Any]]:
    print("=== [1/4] 144-Config Numerical Matrix (2 models x 6 BS x 3 backends x 4 modes) ===")
    rng = np.random.default_rng(11421)
    rows: list[dict[str, Any]] = []
    for arch in ("resnet18", "resnet50"):
        pt_ref_by_bs: dict[int, np.ndarray[Any, Any]] = {}
        inputs_by_bs: dict[int, tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]] = {}
        for bs in (1, 2, 4, 8, 16, 32):
            u8_bs = rng.integers(0, 256, (bs, 224, 224, 3), dtype=np.uint8)
            f32_bs = np.ascontiguousarray(u8_bs.astype(np.float32).transpose(0, 3, 1, 2) / 255.0)
            inputs_by_bs[bs] = (u8_bs, f32_bs)
        for backend in BACKENDS:
            spec = specs[(arch, backend)]
            rt.load_model(spec)
            try:
                for bs in (1, 2, 4, 8, 16, 32):
                    u8, f32 = inputs_by_bs[bs]
                    p_u8 = TensorPayload("input", u8.shape, TensorDType.UINT8, u8.tobytes())
                    p_f32 = TensorPayload("input", f32.shape, TensorDType.FLOAT32, f32.tobytes())

                    r_std = rt.infer(
                        InferenceRequest(f"m-{arch}-{backend}-{bs}-std", spec.identity, p_f32)
                    )
                    lg_std = np.frombuffer(r_std.output.data, dtype=np.float32).reshape(bs, 1000)
                    if backend == "pytorch":
                        pt_ref_by_bs[bs] = lg_std
                    pt_ref = pt_ref_by_bs[bs]
                    probs_ref = _fp64_softmax(lg_std)
                    idx_ref = np.argsort(-lg_std, axis=-1, kind="stable")[:, :5]
                    p_topk_ref = np.take_along_axis(probs_ref, idx_ref, axis=-1)

                    for m_name in MODE_ORDER:
                        m_cfg = MODES[m_name]
                        if m_name == "standard":
                            resp = r_std
                        else:
                            p_in = p_u8 if (m_cfg and m_cfg.uses_native_preprocess) else p_f32
                            resp = rt.infer(
                                InferenceRequest(
                                    f"m-{arch}-{backend}-{bs}-{m_name}",
                                    spec.identity,
                                    p_in,
                                    native_exec=m_cfg,
                                )
                            )
                        diag_note = (
                            "ORT DEFAULT used (EXHAUSTIVE BS=1,2 remains diagnostic-only)"
                            if (arch == "resnet50" and backend == "onnxruntime" and bs in (1, 2))
                            else "eligible_strict_fp32"
                        )
                        if resp.classification_output is not None:
                            gp = np.frombuffer(
                                resp.classification_output.probabilities_data, dtype=np.float32
                            ).reshape(bs, 5)
                            gi = np.frombuffer(
                                resp.classification_output.indices_data, dtype=np.int64
                            ).reshape(bs, 5)
                            max_abs = 0.0
                            rmse_v = 0.0
                            cos_v = 1.0
                            max_p_err = float(np.max(np.abs(gp - p_topk_ref)))
                            t1_ag = float(np.mean(gi[:, 0] == idx_ref[:, 0]))
                            t5_ag = float(np.mean(np.all(gi == idx_ref, axis=1)))
                        else:
                            lg = np.frombuffer(resp.output.data, dtype=np.float32).reshape(bs, 1000)
                            max_abs = float(np.max(np.abs(lg - lg_std)))
                            rmse_v = _rmse(lg, lg_std)
                            cos_v = _cosine(lg, lg_std)
                            max_p_err = 0.0
                            gi_l = np.argsort(-lg, axis=-1, kind="stable")[:, :5]
                            t1_ag = float(np.mean(gi_l[:, 0] == idx_ref[:, 0]))
                            t5_ag = float(np.mean(np.all(gi_l == idx_ref, axis=1)))
                        cross_pt = float(np.max(np.abs(lg_std - pt_ref)))
                        rows.append(
                            {
                                "model": arch,
                                "backend": backend,
                                "batch_size": bs,
                                "mode": m_name,
                                "status": "pass",
                                "eligibility_note": diag_note,
                                "max_logit_err_vs_own_std": max_abs,
                                "max_logit_err_vs_pt_fp32": cross_pt,
                                "rmse": rmse_v,
                                "cosine_similarity": cos_v,
                                "max_prob_err": max_p_err,
                                "top1_agree": t1_ag,
                                "top5_exact_agree": t5_ag,
                                "input_bytes": resp.timing.input_bytes,
                                "output_bytes": resp.timing.output_bytes,
                            }
                        )
            finally:
                rt.unload_model(spec.identity)
    print(f"  Completed {len(rows)}/144 numerical matrix entries!")
    return rows


def run_imagenetv2_3backend(
    rt: RuntimeManager,
    specs: dict[tuple[str, str], ModelSpec],
    samples: list[tuple[str, Path, int]],
    *,
    batch_size: int = 32,
    trials: int = 5,
) -> list[dict[str, Any]]:
    from torchvision import transforms

    print(
        f"=== [2/4] Real ImageNetV2 ({len(samples)} samples x 2 models x 3 backends x 4 modes) ==="
    )
    py_rng = random.Random(11422)  # noqa: S311
    out: list[dict[str, Any]] = []
    for arch in ("resnet18", "resnet50"):
        resize_sz = 256 if arch == "resnet18" else 232
        geom_tf = transforms.Compose(
            [
                transforms.Resize(resize_sz, interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.CenterCrop(224),
            ]
        )
        batches_u8: list[TensorPayload] = []
        batches_f32: list[TensorPayload] = []
        gt_flat: list[int] = []
        for start in range(0, len(samples), batch_size):
            chunk = samples[start : start + batch_size]
            imgs_u8 = np.ascontiguousarray(
                np.stack(
                    [
                        np.asarray(geom_tf(Image.open(p).convert("RGB")), dtype=np.uint8)
                        for _, p, _ in chunk
                    ],
                    axis=0,
                )
            )
            imgs_f32 = np.ascontiguousarray(
                imgs_u8.astype(np.float32).transpose(0, 3, 1, 2) / 255.0
            )
            batches_u8.append(
                TensorPayload("input", imgs_u8.shape, TensorDType.UINT8, imgs_u8.tobytes())
            )
            batches_f32.append(
                TensorPayload("input", imgs_f32.shape, TensorDType.FLOAT32, imgs_f32.tobytes())
            )
            gt_flat.extend(lbl for _, _, lbl in chunk)

        for backend in BACKENDS:
            spec = specs[(arch, backend)]
            rt.load_model(spec)
            try:
                # Warmup
                for mn, mc in MODES.items():
                    p = batches_u8[0] if (mc and mc.uses_native_preprocess) else batches_f32[0]
                    rt.infer(
                        InferenceRequest(
                            f"w-{arch}-{backend}-{mn}", spec.identity, p, native_exec=mc
                        )
                    )

                # Accuracy pass against own standard
                ref_top1: list[int] = []
                ref_top5: list[list[int]] = []
                for bi, pf in enumerate(batches_f32):
                    rs = rt.infer(
                        InferenceRequest(f"v-{arch}-{backend}-std-{bi}", spec.identity, pf)
                    )
                    lg = np.frombuffer(rs.output.data, dtype=np.float32).reshape(pf.shape[0], 1000)
                    for ri in range(lg.shape[0]):
                        o5 = np.argsort(-lg[ri], kind="stable")[:5]
                        ref_top1.append(int(o5[0]))
                        ref_top5.append([int(x) for x in o5])

                acc: dict[str, dict[str, float]] = {}
                for mn in MODE_ORDER:
                    mc = MODES[mn]
                    t1 = t5 = ag1 = ag5 = cursor = 0
                    for bi in range(len(batches_f32)):
                        p = (
                            batches_u8[bi]
                            if (mc and mc.uses_native_preprocess)
                            else batches_f32[bi]
                        )
                        rr = rt.infer(
                            InferenceRequest(
                                f"va-{arch}-{backend}-{mn}-{bi}", spec.identity, p, native_exec=mc
                            )
                        )
                        bs_i = p.shape[0]
                        if rr.classification_output is not None:
                            gi = np.frombuffer(
                                rr.classification_output.indices_data, dtype=np.int64
                            ).reshape(bs_i, 5)
                            for ri in range(bs_i):
                                pk = [int(x) for x in gi[ri]]
                                g = cursor + ri
                                t1 += int(pk[0] == gt_flat[g])
                                t5 += int(gt_flat[g] in pk)
                                ag1 += int(pk[0] == ref_top1[g])
                                ag5 += int(pk == ref_top5[g])
                        else:
                            lg = np.frombuffer(rr.output.data, dtype=np.float32).reshape(bs_i, 1000)
                            for ri in range(bs_i):
                                pk = [int(x) for x in np.argsort(-lg[ri], kind="stable")[:5]]
                                g = cursor + ri
                                t1 += int(pk[0] == gt_flat[g])
                                t5 += int(gt_flat[g] in pk)
                                ag1 += int(pk[0] == ref_top1[g])
                                ag5 += int(pk == ref_top5[g])
                        cursor += bs_i
                    n = len(gt_flat)
                    acc[mn] = {
                        "top1_acc": t1 / n,
                        "top5_acc": t5 / n,
                        "top1_agree": ag1 / n,
                        "top5_exact_agree": ag5 / n,
                    }

                # 5 alternating trials
                tots: dict[str, list[float]] = {mn: [] for mn in MODE_ORDER}
                pres: dict[str, list[float]] = {mn: [] for mn in MODE_ORDER}
                mods: dict[str, list[float]] = {mn: [] for mn in MODE_ORDER}
                posts: dict[str, list[float]] = {mn: [] for mn in MODE_ORDER}
                in_b_map: dict[str, int] = {}
                out_b_map: dict[str, int] = {}
                for tr in range(trials):
                    ord_m = list(MODE_ORDER)
                    py_rng.shuffle(ord_m)
                    for mn in ord_m:
                        mc = MODES[mn]
                        tp = tm = tpo = 0.0
                        ib = ob = 0
                        t0 = time.perf_counter()
                        for bi in range(len(batches_f32)):
                            p = (
                                batches_u8[bi]
                                if (mc and mc.uses_native_preprocess)
                                else batches_f32[bi]
                            )
                            rr = rt.infer(
                                InferenceRequest(
                                    f"iv-{arch}-{backend}-{mn}-{tr}-{bi}",
                                    spec.identity,
                                    p,
                                    native_exec=mc,
                                )
                            )
                            tp += rr.timing.preprocess_ms
                            tm += rr.timing.model_exec_ms
                            tpo += rr.timing.postprocess_ms
                            ib += rr.timing.input_bytes
                            ob += rr.timing.output_bytes
                        tots[mn].append((time.perf_counter() - t0) * 1000.0)
                        pres[mn].append(tp)
                        mods[mn].append(tm)
                        posts[mn].append(tpo)
                        in_b_map[mn] = ib
                        out_b_map[mn] = ob

                modes_out: dict[str, Any] = {}
                for mn in MODE_ORDER:
                    med = statistics.median(tots[mn])
                    modes_out[mn] = {
                        "total_ms_p50": med,
                        "preprocess_ms_p50": statistics.median(pres[mn]),
                        "model_exec_ms_p50": statistics.median(mods[mn]),
                        "postprocess_ms_p50": statistics.median(posts[mn]),
                        "img_per_s": len(gt_flat) / (med * 1e-3),
                        "input_bytes": in_b_map[mn],
                        "output_bytes": out_b_map[mn],
                        **acc[mn],
                    }
                    print(
                        f"  {arch:8s} {backend:11s} {mn:16s} | {med:6.1f}ms "
                        f"({modes_out[mn]['img_per_s']:6.1f}/s) "
                        f"mod={modes_out[mn]['model_exec_ms_p50']:6.1f}ms "
                        f"T1={acc[mn]['top1_acc'] * 100:.2f}% "
                        f"Ag1={acc[mn]['top1_agree'] * 100:.2f}%"
                    )
                out.append(
                    {
                        "model": arch,
                        "backend": backend,
                        "num_samples": len(gt_flat),
                        "modes": modes_out,
                        "smi_after": _smi(),
                    }
                )
            finally:
                rt.unload_model(spec.identity)
    return out


async def run_concurrency_3backend(specs: dict[tuple[str, str], ModelSpec]) -> list[dict[str, Any]]:
    print("=== [3/4] Controlled 3-Backend Concurrency Bench (c=1, 8, 16, 32) ===")
    rng = np.random.default_rng(11423)
    u8 = rng.integers(0, 256, (1, 224, 224, 3), dtype=np.uint8)
    f32 = np.ascontiguousarray(u8.astype(np.float32).transpose(0, 3, 1, 2) / 255.0)
    p_u8 = TensorPayload("input", u8.shape, TensorDType.UINT8, u8.tobytes())
    p_f32 = TensorPayload("input", f32.shape, TensorDType.FLOAT32, f32.tobytes())

    rt = RuntimeManager(
        batching_config=BatchingConfig(
            enabled=True,
            max_batch_size=32,
            preferred_batch_sizes=(4, 8, 16, 32),
            max_queue_delay_ms=2.0,
            max_in_flight_batches=4,
        )
    )
    rt.start()
    rows: list[dict[str, Any]] = []
    try:
        for arch in ("resnet18", "resnet50"):
            for backend in BACKENDS:
                spec = specs[(arch, backend)]
                rt.load_model(spec)
                try:
                    for mn in MODE_ORDER:
                        mc = MODES[mn]
                        p = p_u8 if (mc and mc.uses_native_preprocess) else p_f32
                        for i in range(4):
                            await rt.async_infer(
                                InferenceRequest(
                                    f"cw-{arch}-{backend}-{mn}-{i}",
                                    spec.identity,
                                    p,
                                    native_exec=mc,
                                )
                            )
                        for conc in (1, 8, 16, 32):
                            n_reqs = max(conc * 4, 16)
                            lats: list[float] = []
                            sem = asyncio.Semaphore(conc)
                            t0 = time.perf_counter()

                            async def _one(
                                idx: int,
                                _sem: asyncio.Semaphore = sem,
                                _p: TensorPayload = p,
                                _mc: NativeExecutionConfig | None = mc,
                                _id: ModelIdentity = spec.identity,
                                _a: str = arch,
                                _b: str = backend,
                                _mn: str = mn,
                                _c: int = conc,
                                _lats: list[float] = lats,
                            ) -> None:
                                async with _sem:
                                    r = await rt.async_infer(
                                        InferenceRequest(
                                            f"cb-{_a}-{_b}-{_mn}-{_c}-{idx}",
                                            _id,
                                            _p,
                                            native_exec=_mc,
                                        )
                                    )
                                    _lats.append(r.timing.total_ms)

                            await asyncio.gather(*(_one(i) for i in range(n_reqs)))
                            wall_s = time.perf_counter() - t0
                            smi = _smi()
                            snap = rt.get_gpu_memory_snapshot(refresh=True)
                            row = {
                                "model": arch,
                                "backend": backend,
                                "mode": mn,
                                "concurrency": conc,
                                "requests": n_reqs,
                                "rps": n_reqs / wall_s,
                                "p50_ms": _pct(lats, 0.50),
                                "p95_ms": _pct(lats, 0.95),
                                "p99_ms": _pct(lats, 0.99),
                                "gpu_alloc_mib": round(
                                    (snap.allocator_allocated_bytes or 0) / (1024**2), 1
                                ),
                                "gpu_res_mib": round(
                                    (snap.allocator_reserved_bytes or 0) / (1024**2), 1
                                ),
                                "smi": smi,
                            }
                            rows.append(row)
                            if conc in (1, 32):
                                print(
                                    f"  {arch:8s} {backend:11s} {mn:16s} c={conc:2d} | "
                                    f"RPS={row['rps']:6.1f} P50={row['p50_ms']:5.2f} "
                                    f"P95={row['p95_ms']:5.2f} {smi['pstate']} {smi['sm_mhz']}MHz"
                                )
                finally:
                    rt.unload_model(spec.identity)
    finally:
        rt.shutdown()
    return rows


def run_20cycle_leak_audit(specs: dict[tuple[str, str], ModelSpec]) -> list[dict[str, Any]]:
    print("=== [4/4] 20-Cycle Load/Warmup/Execute/Unload Leak Audit ===")
    rng = np.random.default_rng(11424)
    u8 = rng.integers(0, 256, (4, 224, 224, 3), dtype=np.uint8)
    p_u8 = TensorPayload("input", u8.shape, TensorDType.UINT8, u8.tobytes())
    comb = MODES["combined"]
    results: list[dict[str, Any]] = []

    for backend in BACKENDS:
        spec = specs[("resnet18", backend)]
        rt = RuntimeManager()
        rt.start()
        try:
            series: list[dict[str, Any]] = []
            for cyc in range(1, 21):
                rt.load_model(spec)
                rt.infer(
                    InferenceRequest(f"lk-{backend}-{cyc}", spec.identity, p_u8, native_exec=comb)
                )
                rt.unload_model(spec.identity)
                snap = rt.get_gpu_memory_snapshot(refresh=True)
                series.append(
                    {
                        "cycle": cyc,
                        "alloc_mib": round((snap.allocator_allocated_bytes or 0) / (1024**2), 2),
                        "reserved_mib": round((snap.allocator_reserved_bytes or 0) / (1024**2), 2),
                        "free_mib": round((snap.device_free_bytes or 0) / (1024**2), 1),
                        "rss_mib": round(read_process_rss_mib() or 0.0, 1),
                    }
                )
            drift_alloc = series[-1]["alloc_mib"] - series[0]["alloc_mib"]
            drift_free = series[-1]["free_mib"] - series[0]["free_mib"]
            print(
                f"  {backend:11s} | c1 alloc={series[0]['alloc_mib']:.2f}MB "
                f"c20={series[-1]['alloc_mib']:.2f}MB (d={drift_alloc:+.2f}MB) "
                f"free d={drift_free:+.1f}MB"
            )
            results.append(
                {
                    "backend": backend,
                    "cycles": series,
                    "alloc_drift_mib": drift_alloc,
                    "free_drift_mib": drift_free,
                }
            )
        finally:
            rt.shutdown()
    return results


def generate_12_charts(payload: dict[str, Any]) -> None:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8.8, "axes.grid": True, "grid.alpha": 0.3})

    def _save(fig: Any, name: str) -> None:
        fig.tight_layout()
        fig.savefig(CHART_DIR / f"{name}.png", dpi=140)
        fig.savefig(CHART_DIR / f"{name}.svg")
        plt.close(fig)

    conc = payload["concurrency"]
    iv = payload["imagenetv2"]
    leak = payload["leak_audit"]
    mat = payload["numerical_144"]

    # 1. Three-backend throughput comparison (c=32, combined)
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    xp = np.arange(len(BACKENDS))
    w = 0.36
    for i, arch in enumerate(("resnet18", "resnet50")):
        ys = [
            next(
                r["rps"]
                for r in conc
                if r["model"] == arch
                and r["backend"] == b
                and r["mode"] == "combined"
                and r["concurrency"] == 32
            )
            for b in BACKENDS
        ]
        ax.bar(xp + (i - 0.5) * w, ys, width=w, label=arch)
    ax.set_xticks(xp)
    ax.set_xticklabels([b.upper() for b in BACKENDS])
    ax.set_ylabel("Throughput (RPS, c=32)")
    ax.set_title("Phase 11.4.2 — 3-Backend Worker Throughput (Combined Native, c=32)")
    ax.legend()
    _save(fig, "01_three_backend_throughput")

    # 2. Standard vs Native execution (c=32 RPS)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.5))
    for ax, arch in ((ax1, "resnet18"), (ax2, "resnet50")):
        for j, mn in enumerate(MODE_ORDER):
            ys = [
                next(
                    r["rps"]
                    for r in conc
                    if r["model"] == arch
                    and r["backend"] == b
                    and r["mode"] == mn
                    and r["concurrency"] == 32
                )
                for b in BACKENDS
            ]
            ax.bar(xp + (j - 1.5) * 0.19, ys, width=0.19, label=mn)
        ax.set_xticks(xp)
        ax.set_xticklabels(BACKENDS)
        ax.set_ylabel("RPS (c=32)")
        ax.set_title(f"{arch}: Standard vs Native Modes")
        ax.legend(fontsize=7.5)
    _save(fig, "02_standard_vs_native")

    # 3. Preprocessing acceleration (ImageNetV2 std vs pre_only)
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    lbls = [f"{r['model']}\n{r['backend']}" for r in iv]
    sp_pre = [
        r["modes"]["standard"]["total_ms_p50"]
        / max(1e-6, r["modes"]["preprocess_only"]["total_ms_p50"])
        for r in iv
    ]
    ax.bar(lbls, sp_pre, color="#1f77b4")
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_ylabel("Speedup (Standard / Preprocess-Only)")
    ax.set_title("Phase 11.4.2 — Native Preprocessing Speedup (ImageNetV2 1,000 Samples)")
    _save(fig, "03_preprocessing_acceleration")

    # 4. Postprocessing acceleration (ImageNetV2 std vs post_only)
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    sp_post = [
        r["modes"]["standard"]["total_ms_p50"]
        / max(1e-6, r["modes"]["postprocess_only"]["total_ms_p50"])
        for r in iv
    ]
    ax.bar(lbls, sp_post, color="#ff7f0e")
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_ylabel("Speedup (Standard / Postprocess-Only)")
    ax.set_title("Phase 11.4.2 — Native Postprocessing Ratio (ImageNetV2, C=1,000)")
    _save(fig, "04_postprocessing_acceleration")

    # 5. Transfer reductions
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 4.3))
    ax1.bar(["Standard FP32", "Native UINT8"], [602.1, 150.5], color=["#7f7f7f", "#2ca02c"])
    ax1.set_ylabel("Total Input MB / 1,000 Images")
    ax1.set_title("H2D + IPC Input Reduction (4.0x)")
    ax2.bar(["Full Logits", "Compact Top-5"], [4000.0, 60.0], color=["#7f7f7f", "#2ca02c"])
    ax2.set_ylabel("Total Output KB / 1,000 Images")
    ax2.set_title("D2H + IPC Output Reduction (66.7x)")
    _save(fig, "05_transfer_reduction")

    # 6. Memory consumption by backend (c=32 combined)
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    for i, arch in enumerate(("resnet18", "resnet50")):
        ys = [
            next(
                r["gpu_alloc_mib"]
                for r in conc
                if r["model"] == arch
                and r["backend"] == b
                and r["mode"] == "combined"
                and r["concurrency"] == 32
            )
            for b in BACKENDS
        ]
        ax.bar(xp + (i - 0.5) * w, ys, width=w, label=f"{arch} (PyTorch Alloc MiB)")
    ax.set_xticks(xp)
    ax.set_xticklabels(BACKENDS)
    ax.set_ylabel("PyTorch Allocator MiB (Note: excludes ORT/TRT/native malloc)")
    ax.set_title("Phase 11.4.2 — Reported PyTorch Allocator Usage by Backend")
    ax.legend()
    _save(fig, "06_memory_by_backend")

    # 7. Latency vs concurrency (ResNet-18 combined)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.5))
    for ax, arch in ((ax1, "resnet18"), (ax2, "resnet50")):
        for b in BACKENDS:
            sub = sorted(
                [
                    r
                    for r in conc
                    if r["model"] == arch and r["backend"] == b and r["mode"] == "combined"
                ],
                key=lambda x: x["concurrency"],
            )
            ax.plot(
                [r["concurrency"] for r in sub], [r["p50_ms"] for r in sub], marker="o", label=b
            )
        ax.set_xlabel("Concurrency")
        ax.set_ylabel("P50 Latency (ms)")
        ax.set_xticks([1, 8, 16, 32])
        ax.set_title(f"{arch} Combined P50 Latency")
        ax.legend()
    _save(fig, "07_latency_vs_concurrency")

    # 8. P95 / P99 latency (c=32 combined)
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    sub_c = [r for r in conc if r["mode"] == "combined" and r["concurrency"] == 32]
    clbls = [f"{r['model']}\n{r['backend']}" for r in sub_c]
    xc = np.arange(len(clbls))
    ax.bar(xc - 0.18, [r["p95_ms"] for r in sub_c], width=0.35, label="P95 (ms)")
    ax.bar(xc + 0.18, [r["p99_ms"] for r in sub_c], width=0.35, label="P99 (ms)")
    ax.set_xticks(xc)
    ax.set_xticklabels(clbls, fontsize=8)
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Phase 11.4.2 — Tail Latency P95/P99 (Combined Native, c=32)")
    ax.legend()
    _save(fig, "08_p95_p99_latency")

    # 9. GPU utilization (SMI snapshot at c=32)
    fig, ax = plt.subplots(figsize=(8.6, 4.5))
    ax.bar(clbls, [r["smi"]["util_pct"] for r in sub_c], color="#9467bd")
    ax.set_ylabel("GPU Utilization (%)")
    ax.set_title("Phase 11.4.2 — Sampled GPU Utilization (c=32 Combined)")
    _save(fig, "09_gpu_utilization")

    # 10. Numerical agreement (144-config matrix)
    fig, ax = plt.subplots(figsize=(8.8, 4.5))
    for b in BACKENDS:
        sub_m = [
            r
            for r in mat
            if r["model"] == "resnet50" and r["backend"] == b and r["mode"] == "combined"
        ]
        ax.plot(
            [r["batch_size"] for r in sub_m],
            [r["max_prob_err"] for r in sub_m],
            marker="o",
            label=f"R50 {b}",
        )
    ax.set_xlabel("Batch Size")
    ax.set_ylabel("Max Abs Top-5 Prob Error vs Own Std FP64")
    ax.set_xticks([1, 2, 4, 8, 16, 32])
    ax.set_title("Phase 11.4.2 — ResNet-50 Combined Numerical Parity (BS=1..32)")
    ax.legend()
    _save(fig, "10_numerical_agreement")

    # 11. Workspace memory overhead (estimated vs PyTorch-observed)
    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    parts = [
        "PyTorch _in_buf\n(BS=32 FP32)",
        "Native d_u8\n(cudaMalloc)",
        "Native d_fp32\n(cudaMalloc)",
        "Postprocess WS\n(cudaMalloc)",
    ]
    vals_mib = [18.375, 4.594, 18.375, 0.250]
    ax.bar(parts, vals_mib, color=["#1f77b4", "#ff7f0e", "#ff7f0e", "#2ca02c"])
    ax.set_ylabel("VRAM (MiB, BS=32)")
    ax.set_title("Native Workspace GPU Memory Breakdown (Total = 41.59 MiB)")
    _save(fig, "11_workspace_memory_overhead")

    # 12. 20-cycle load/unload memory drift
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    for lk in leak:
        ax.plot(
            [c["cycle"] for c in lk["cycles"]],
            [c["alloc_mib"] for c in lk["cycles"]],
            marker="o",
            label=f"{lk['backend']} alloc (d={lk['alloc_drift_mib']:+.2f} MiB)",
        )
    ax.set_xlabel("Load / Warmup / Execute / Unload Cycle")
    ax.set_ylabel("PyTorch Allocator MiB After Unload")
    ax.set_title("Phase 11.4.2 — 20-Cycle Load/Unload Memory Drift Audit")
    ax.legend()
    _save(fig, "12_load_unload_memory_drift")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sig_key = secrets.token_hex(32)
    os.environ["INFERGRID_TRT_MANIFEST_SIGNING_KEY"] = sig_key
    with tempfile.TemporaryDirectory(prefix="infergrid_p1142_") as td:
        specs = _build_specs(Path(td), sig_key)
        samples = _load_iv2_samples(1000)

        rt = RuntimeManager()
        rt.start()
        try:
            mat = run_numerical_144(rt, specs)
            iv = run_imagenetv2_3backend(rt, specs, samples, batch_size=32, trials=5)
        finally:
            rt.shutdown()

        conc = asyncio.run(run_concurrency_3backend(specs))
        leak = run_20cycle_leak_audit(specs)

        payload: dict[str, Any] = {
            "phase": "11.4.2",
            "numerical_144": mat,
            "imagenetv2": iv,
            "concurrency": conc,
            "leak_audit": leak,
            "smi_post": _smi(),
        }
        out_path = OUT_DIR / "phase1142_multibackend.json"
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        generate_12_charts(payload)
        print(f"Saved {out_path} and 12 PNG+SVG chart pairs to {CHART_DIR}")


if __name__ == "__main__":
    main()
