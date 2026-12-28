"""Phase 11.4.1 worker numerical parity, ImageNetV2 (1,000 samples) & concurrency benchmark.

Runs strictly through the real spawned PyTorch CUDA RuntimeManager + binary IPC worker
(strict FP32, allow_tf32=False), comparing all 4 modes:
  A. standard          (FP32 NCHW in, FP32 full logits out)
  B. preprocess_only   (UINT8 NHWC in -> fused CUDA pre -> FP32 logits out)
  C. postprocess_only  (FP32 NCHW in -> fused CUDA SM+Top5 -> compact probs+idx out)
  D. combined          (UINT8 NHWC in -> fused pre + model + fused post -> compact out)

Saves JSON to gitignored benchmarks/results/phase-11-4-1/ and generates 6 PNG+SVG charts
in docs/benchmarks/charts/phase-11-4-1/.
"""

from __future__ import annotations

import asyncio
import json
import math
import random
import shutil
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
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
from evaluation.config import DEFAULT_CACHE_ROOT
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "benchmarks" / "results" / "phase-11-4-1"
CHART_DIR = REPO_ROOT / "docs" / "benchmarks" / "charts" / "phase-11-4-1"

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


def _smi() -> dict[str, str]:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return {"temp_c": "?", "power": "?", "clock_sm": "?", "pstate": "?", "mem_used": "?"}
    raw = subprocess.check_output(  # noqa: S603
        [
            exe,
            "--query-gpu=temperature.gpu,power.draw,clocks.sm,pstate,memory.used",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    p = [x.strip() for x in raw.split(",")]
    return {
        "temp_c": p[0],
        "power": p[1],
        "clock_sm": p[2],
        "pstate": p[3],
        "mem_used": p[4],
    }


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil(p * len(s)) - 1))
    return float(s[idx])


def _make_model_spec(arch: str, *, max_batch: int = 32) -> ModelSpec:
    return ModelSpec(
        identity=ModelIdentity(model_id=arch, version="1.0.0"),
        architecture=arch,
        input_spec=TensorSpec("input", (-1, 3, 224, 224), TensorDType.FLOAT32),
        output_spec=TensorSpec("logits", (-1, 1000), TensorDType.FLOAT32),
        min_batch_size=1,
        max_batch_size=max_batch,
        max_input_bytes=64 * 1024 * 1024,
        normalize_input=True,
        input_mean=IMAGENET_DEFAULT_MEAN,
        input_std=IMAGENET_DEFAULT_STD,
        backend_config=BackendConfig(
            backend=BackendType.PYTORCH,
            device=DeviceKind.CUDA,
            precision=PrecisionPolicy(requested=PrecisionKind.FP32, allow_tf32=False),
            warmup_iterations=2,
            use_pretrained=True,
        ),
    )


def _load_imagenetv2_samples(num_samples: int) -> list[tuple[str, Path, int]]:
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
        raise ValueError("Duplicate sample IDs in ImageNetV2 selection")
    return [(str(s["sample_id"]), extracted / s["relative_path"], int(s["label"])) for s in picked]


def _fp64_softmax(logits: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    x = logits.astype(np.float64)
    x -= x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return (e / e.sum(axis=-1, keepdims=True)).astype(np.float32)


def run_numerical_matrix(rt: RuntimeManager, specs: dict[str, ModelSpec]) -> list[dict[str, Any]]:
    print("=== [1/3] Numerical Eligibility Matrix (BS=1,2,4,8,16,32) ===")
    rng = np.random.default_rng(11410)
    rows: list[dict[str, Any]] = []
    for arch, spec in specs.items():
        rt.load_model(spec)
        try:
            for bs in (1, 2, 4, 8, 16, 32):
                u8 = rng.integers(0, 256, size=(bs, 224, 224, 3), dtype=np.uint8)
                f32 = np.ascontiguousarray(u8.astype(np.float32).transpose(0, 3, 1, 2) / 255.0)
                p_u8 = TensorPayload("input", u8.shape, TensorDType.UINT8, u8.tobytes())
                p_f32 = TensorPayload("input", f32.shape, TensorDType.FLOAT32, f32.tobytes())

                r_std = rt.infer(InferenceRequest(f"num-{arch}-{bs}-std", spec.identity, p_f32))
                r_pre = rt.infer(
                    InferenceRequest(
                        f"num-{arch}-{bs}-pre",
                        spec.identity,
                        p_u8,
                        native_exec=MODES["preprocess_only"],
                    )
                )
                r_post = rt.infer(
                    InferenceRequest(
                        f"num-{arch}-{bs}-post",
                        spec.identity,
                        p_f32,
                        native_exec=MODES["postprocess_only"],
                    )
                )
                r_comb = rt.infer(
                    InferenceRequest(
                        f"num-{arch}-{bs}-comb",
                        spec.identity,
                        p_u8,
                        native_exec=MODES["combined"],
                    )
                )

                lg_std = np.frombuffer(r_std.output.data, dtype=np.float32).reshape(bs, 1000)
                lg_pre = np.frombuffer(r_pre.output.data, dtype=np.float32).reshape(bs, 1000)
                max_logit_err = float(np.max(np.abs(lg_pre - lg_std)))

                probs_ref = _fp64_softmax(lg_std)
                idx_ref = np.argsort(-lg_std, axis=-1, kind="stable")[:, :5]
                p_topk_ref = np.take_along_axis(probs_ref, idx_ref, axis=-1)

                if r_post.classification_output is None or r_comb.classification_output is None:
                    raise RuntimeError("Missing compact Top-K classification output")
                post_p = np.frombuffer(
                    r_post.classification_output.probabilities_data, dtype=np.float32
                ).reshape(bs, 5)
                post_i = np.frombuffer(
                    r_post.classification_output.indices_data, dtype=np.int64
                ).reshape(bs, 5)
                comb_p = np.frombuffer(
                    r_comb.classification_output.probabilities_data, dtype=np.float32
                ).reshape(bs, 5)
                comb_i = np.frombuffer(
                    r_comb.classification_output.indices_data, dtype=np.int64
                ).reshape(bs, 5)

                row = {
                    "model": arch,
                    "batch_size": bs,
                    "pre_max_logit_abs_err": max_logit_err,
                    "post_max_prob_abs_err": float(np.max(np.abs(post_p - p_topk_ref))),
                    "comb_max_prob_abs_err": float(np.max(np.abs(comb_p - p_topk_ref))),
                    "post_top1_agree": float(np.mean(post_i[:, 0] == idx_ref[:, 0])),
                    "post_top5_exact_agree": float(np.mean(np.all(post_i == idx_ref, axis=1))),
                    "comb_top1_agree": float(np.mean(comb_i[:, 0] == idx_ref[:, 0])),
                    "comb_top5_exact_agree": float(np.mean(np.all(comb_i == idx_ref, axis=1))),
                    "input_bytes_std": r_std.timing.input_bytes,
                    "input_bytes_u8": r_comb.timing.input_bytes,
                    "output_bytes_std": r_std.timing.output_bytes,
                    "output_bytes_topk": r_comb.timing.output_bytes,
                }
                rows.append(row)
                print(
                    f"  {arch:8s} BS={bs:2d} | logitErr={max_logit_err:.2e} "
                    f"combProbErr={row['comb_max_prob_abs_err']:.2e} "
                    f"T1={row['comb_top1_agree'] * 100:.1f}% "
                    f"T5={row['comb_top5_exact_agree'] * 100:.1f}%"
                )
        finally:
            rt.unload_model(spec.identity)
    return rows


def run_imagenetv2_validation(
    rt: RuntimeManager,
    specs: dict[str, ModelSpec],
    samples: list[tuple[str, Path, int]],
    *,
    batch_size: int = 32,
    trials: int = 5,
) -> list[dict[str, Any]]:
    from torchvision import transforms

    print(f"=== [2/3] Paired ImageNetV2 Validation ({len(samples)} samples, {trials} trials) ===")
    py_rng = random.Random(11411)  # noqa: S311
    results: list[dict[str, Any]] = []
    for arch, spec in specs.items():
        resize_sz = 256 if arch == "resnet18" else 232
        geom_tf = transforms.Compose(
            [
                transforms.Resize(resize_sz, interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.CenterCrop(224),
            ]
        )
        # Pre-decode paired NHWC uint8 and NCHW float32 [0,1] batches deterministically
        batches_u8: list[TensorPayload] = []
        batches_f32: list[TensorPayload] = []
        batches_lbl: list[list[int]] = []
        sample_ids: list[str] = []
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
            batches_lbl.append([lbl for _, _, lbl in chunk])
            sample_ids.extend(sid for sid, _, _ in chunk)

        rt.load_model(spec)
        try:
            # Warmup every mode once
            for m_name, m_cfg in MODES.items():
                p = batches_u8[0] if (m_cfg and m_cfg.uses_native_preprocess) else batches_f32[0]
                rt.infer(
                    InferenceRequest(f"warm-{arch}-{m_name}", spec.identity, p, native_exec=m_cfg)
                )

            # Validation pass for exact accuracy & agreement vs STANDARD
            ref_top1: list[int] = []
            ref_top5: list[list[int]] = []
            ref_probs: list[np.ndarray[Any, Any]] = []
            ref_logits_list: list[np.ndarray[Any, Any]] = []
            gt_flat = [lbl for bl in batches_lbl for lbl in bl]
            for bi, p_f32 in enumerate(batches_f32):
                rs = rt.infer(InferenceRequest(f"val-{arch}-std-{bi}", spec.identity, p_f32))
                lg = np.frombuffer(rs.output.data, dtype=np.float32).reshape(p_f32.shape[0], 1000)
                ref_logits_list.append(lg)
                pf = _fp64_softmax(lg)
                for ri in range(lg.shape[0]):
                    ord5 = np.argsort(-lg[ri], kind="stable")[:5]
                    ref_top1.append(int(ord5[0]))
                    ref_top5.append([int(x) for x in ord5])
                    ref_probs.append(pf[ri, ord5])

            acc_by_mode: dict[str, dict[str, float]] = {}
            for m_name, m_cfg in MODES.items():
                t1_ok = t5_ok = ag1 = ag5 = 0
                max_lg_err = max_p_err = 0.0
                cursor = 0
                for bi in range(len(batches_f32)):
                    p = (
                        batches_u8[bi]
                        if (m_cfg and m_cfg.uses_native_preprocess)
                        else batches_f32[bi]
                    )
                    resp = rt.infer(
                        InferenceRequest(
                            f"val-{arch}-{m_name}-{bi}", spec.identity, p, native_exec=m_cfg
                        )
                    )
                    bs_i = p.shape[0]
                    if resp.classification_output is not None:
                        gp = np.frombuffer(
                            resp.classification_output.probabilities_data, dtype=np.float32
                        ).reshape(bs_i, 5)
                        gi = np.frombuffer(
                            resp.classification_output.indices_data, dtype=np.int64
                        ).reshape(bs_i, 5)
                        for ri in range(bs_i):
                            g = cursor + ri
                            pk = [int(x) for x in gi[ri]]
                            t1_ok += int(pk[0] == gt_flat[g])
                            t5_ok += int(gt_flat[g] in pk)
                            ag1 += int(pk[0] == ref_top1[g])
                            ag5 += int(pk == ref_top5[g])
                            max_p_err = max(max_p_err, float(np.max(np.abs(gp[ri] - ref_probs[g]))))
                    else:
                        lg = np.frombuffer(resp.output.data, dtype=np.float32).reshape(bs_i, 1000)
                        max_lg_err = max(
                            max_lg_err, float(np.max(np.abs(lg - ref_logits_list[bi])))
                        )
                        for ri in range(bs_i):
                            g = cursor + ri
                            pk = [int(x) for x in np.argsort(-lg[ri], kind="stable")[:5]]
                            t1_ok += int(pk[0] == gt_flat[g])
                            t5_ok += int(gt_flat[g] in pk)
                            ag1 += int(pk[0] == ref_top1[g])
                            ag5 += int(pk == ref_top5[g])
                    cursor += bs_i
                acc_by_mode[m_name] = {
                    "top1_acc": t1_ok / len(sample_ids),
                    "top5_acc": t5_ok / len(sample_ids),
                    "top1_agree": ag1 / len(sample_ids),
                    "top5_exact_agree": ag5 / len(sample_ids),
                    "max_logit_abs_err": max_lg_err,
                    "max_prob_abs_err": max_p_err,
                }

            # 5 alternating timed trials (compact outputs stay compact, zero validation overhead!)
            trial_tot: dict[str, list[float]] = {k: [] for k in MODES}
            trial_pre: dict[str, list[float]] = {k: [] for k in MODES}
            trial_mod: dict[str, list[float]] = {k: [] for k in MODES}
            trial_post: dict[str, list[float]] = {k: [] for k in MODES}
            in_bytes_map: dict[str, int] = {}
            out_bytes_map: dict[str, int] = {}

            for tr in range(trials):
                order = list(MODES.keys())
                py_rng.shuffle(order)
                for m_name in order:
                    m_cfg = MODES[m_name]
                    t_pre = t_mod = t_post = 0.0
                    in_b = out_b = 0
                    t0 = time.perf_counter()
                    for bi in range(len(batches_f32)):
                        p = (
                            batches_u8[bi]
                            if (m_cfg and m_cfg.uses_native_preprocess)
                            else batches_f32[bi]
                        )
                        resp = rt.infer(
                            InferenceRequest(
                                f"iv-{arch}-{m_name}-{tr}-{bi}",
                                spec.identity,
                                p,
                                native_exec=m_cfg,
                            )
                        )
                        t_pre += resp.timing.preprocess_ms
                        t_mod += resp.timing.model_exec_ms
                        t_post += resp.timing.postprocess_ms
                        in_b += resp.timing.input_bytes
                        out_b += resp.timing.output_bytes
                    trial_tot[m_name].append((time.perf_counter() - t0) * 1000.0)
                    trial_pre[m_name].append(t_pre)
                    trial_mod[m_name].append(t_mod)
                    trial_post[m_name].append(t_post)
                    in_bytes_map[m_name] = in_b
                    out_bytes_map[m_name] = out_b

            mode_summary: dict[str, Any] = {}
            for m_name in MODES:
                med_tot = statistics.median(trial_tot[m_name])
                mode_summary[m_name] = {
                    "total_ms_p50": med_tot,
                    "total_trials_ms": trial_tot[m_name],
                    "preprocess_ms_p50": statistics.median(trial_pre[m_name]),
                    "model_exec_ms_p50": statistics.median(trial_mod[m_name]),
                    "postprocess_ms_p50": statistics.median(trial_post[m_name]),
                    "throughput_img_per_s": len(sample_ids) / (med_tot * 1e-3),
                    "input_bytes_total": in_bytes_map[m_name],
                    "output_bytes_total": out_bytes_map[m_name],
                    **acc_by_mode[m_name],
                }
                print(
                    f"  {arch:8s} {m_name:17s} | tot={med_tot:6.1f}ms "
                    f"({mode_summary[m_name]['throughput_img_per_s']:6.1f} img/s) "
                    f"mod={mode_summary[m_name]['model_exec_ms_p50']:5.1f}ms "
                    f"in={in_bytes_map[m_name] / 1e6:5.1f}MB "
                    f"out={out_bytes_map[m_name] / 1e3:6.1f}KB "
                    f"T1={acc_by_mode[m_name]['top1_acc'] * 100:.2f}% "
                    f"Ag1={acc_by_mode[m_name]['top1_agree'] * 100:.2f}%"
                )

            results.append(
                {
                    "model": arch,
                    "num_samples": len(sample_ids),
                    "sample_count_unique": len(set(sample_ids)),
                    "batch_size": batch_size,
                    "trials": trials,
                    "modes": mode_summary,
                    "smi_after": _smi(),
                }
            )
        finally:
            rt.unload_model(spec.identity)
    return results


async def run_worker_concurrency_bench(specs: dict[str, ModelSpec]) -> list[dict[str, Any]]:
    print("=== [3/3] Worker Concurrency Benchmarks (c=1, 8, 16, 32) ===")
    rng = np.random.default_rng(11412)
    u8 = rng.integers(0, 256, size=(1, 224, 224, 3), dtype=np.uint8)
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
        for arch, spec in specs.items():
            rt.load_model(spec)
            try:
                for m_name, m_cfg in MODES.items():
                    p = p_u8 if (m_cfg and m_cfg.uses_native_preprocess) else p_f32
                    # Warmup
                    for i in range(4):
                        await rt.async_infer(
                            InferenceRequest(
                                f"bw-{arch}-{m_name}-{i}", spec.identity, p, native_exec=m_cfg
                            )
                        )
                    for conc in (1, 8, 16, 32):
                        n_reqs = max(conc * 4, 16)
                        lats: list[float] = []
                        q_waits: list[float] = []
                        w_tots: list[float] = []
                        sem = asyncio.Semaphore(conc)
                        t0 = time.perf_counter()

                        async def _one(
                            idx: int,
                            _sem: asyncio.Semaphore = sem,
                            _p: TensorPayload = p,
                            _mc: NativeExecutionConfig | None = m_cfg,
                            _arch: str = arch,
                            _mn: str = m_name,
                            _c: int = conc,
                            _id: ModelIdentity = spec.identity,
                            _lats: list[float] = lats,
                            _q: list[float] = q_waits,
                            _w: list[float] = w_tots,
                        ) -> None:
                            async with _sem:
                                r = await rt.async_infer(
                                    InferenceRequest(
                                        f"cb-{_arch}-{_mn}-{_c}-{idx}",
                                        _id,
                                        _p,
                                        native_exec=_mc,
                                    )
                                )
                                _lats.append(r.timing.total_ms)
                                _q.append(r.timing.queue_wait_ms)
                                _w.append(r.timing.worker_total_ms)

                        await asyncio.gather(*(_one(i) for i in range(n_reqs)))
                        wall_s = time.perf_counter() - t0
                        snap = rt.get_gpu_memory_snapshot(refresh=True)
                        row = {
                            "model": arch,
                            "mode": m_name,
                            "concurrency": conc,
                            "requests": n_reqs,
                            "wall_s": wall_s,
                            "rps": n_reqs / wall_s,
                            "p50_ms": _pct(lats, 0.50),
                            "p95_ms": _pct(lats, 0.95),
                            "p99_ms": _pct(lats, 0.99),
                            "queue_wait_p50_ms": _pct(q_waits, 0.50),
                            "worker_total_p50_ms": _pct(w_tots, 0.50),
                            "input_bytes_per_req": p.byte_size,
                            "output_bytes_per_req": 60
                            if (m_cfg and m_cfg.uses_native_postprocess)
                            else 4000,
                            "gpu_alloc_mib": round(
                                (snap.allocator_allocated_bytes or 0) / (1024**2), 1
                            ),
                            "gpu_res_mib": round(
                                (snap.allocator_reserved_bytes or 0) / (1024**2), 1
                            ),
                        }
                        rows.append(row)
                        if conc in (1, 16, 32):
                            print(
                                f"  {arch:8s} {m_name:17s} c={conc:2d} | "
                                f"RPS={row['rps']:6.1f} P50={row['p50_ms']:5.2f}ms "
                                f"P95={row['p95_ms']:5.2f}ms alloc={row['gpu_alloc_mib']:.0f}MiB"
                            )
            finally:
                rt.unload_model(spec.identity)
    finally:
        rt.shutdown()
    return rows


def generate_charts(payload: dict[str, Any]) -> None:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9.2, "axes.grid": True, "grid.alpha": 0.3})

    def _save(fig: Any, name: str) -> None:
        fig.tight_layout()
        fig.savefig(CHART_DIR / f"{name}.png", dpi=140)
        fig.savefig(CHART_DIR / f"{name}.svg")
        plt.close(fig)

    mode_order = ["standard", "preprocess_only", "postprocess_only", "combined"]
    mode_labels = [
        "Standard\n(FP32/Logits)",
        "Native\nPreprocess",
        "Native\nPostprocess",
        "Combined\nNative",
    ]

    # 01 Payload bytes per sample (BS=1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.4))
    r18_b1 = next(
        r for r in payload["numerical_matrix"] if r["model"] == "resnet18" and r["batch_size"] == 1
    )
    in_kb = [
        r18_b1["input_bytes_std"] / 1024,
        r18_b1["input_bytes_u8"] / 1024,
        r18_b1["input_bytes_std"] / 1024,
        r18_b1["input_bytes_u8"] / 1024,
    ]
    out_b = [
        r18_b1["output_bytes_std"],
        r18_b1["output_bytes_std"],
        r18_b1["output_bytes_topk"],
        r18_b1["output_bytes_topk"],
    ]
    ax1.bar(mode_labels, in_kb, color=["#7f7f7f", "#1f77b4", "#7f7f7f", "#2ca02c"])
    ax1.set_ylabel("Input Bytes / Image (KiB)")
    ax1.set_title("Worker IPC & H2D Input Payload (4x Reduction)")
    ax2.bar(mode_labels, out_b, color=["#7f7f7f", "#7f7f7f", "#ff7f0e", "#2ca02c"])
    ax2.set_ylabel("Output Bytes / Image (Bytes)")
    ax2.set_title("Worker IPC & D2H Output Payload (66.7x Reduction)")
    _save(fig, "01_worker_payload_bytes")

    # 02 ImageNetV2 stage breakdown
    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    iv = payload["imagenetv2"]
    labels: list[str] = []
    pre_ms, mod_ms, post_ms = [], [], []
    for m in iv:
        for mk in mode_order:
            md = m["modes"][mk]
            labels.append(f"{m['model']}\n{mk.replace('_', ' ')}")
            pre_ms.append(md["preprocess_ms_p50"])
            mod_ms.append(md["model_exec_ms_p50"])
            post_ms.append(md["postprocess_ms_p50"])
    xs = np.arange(len(labels))
    p_a, m_a, po_a = np.array(pre_ms), np.array(mod_ms), np.array(post_ms)
    ax.bar(xs, p_a, label="Preprocess (ms)")
    ax.bar(xs, m_a, bottom=p_a, label="Model Exec (ms)")
    ax.bar(xs, po_a, bottom=p_a + m_a, label="Postprocess (ms)")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("Cumulative Stage Time (ms / 1,000 samples)")
    ax.set_title("Phase 11.4.1 — Worker Stage Breakdown (ImageNetV2 1,000 Samples)")
    ax.legend(fontsize=8.2)
    _save(fig, "02_worker_stage_latency")

    # 03 Worker concurrency RPS
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.6))
    for ax, arch in ((ax1, "resnet18"), (ax2, "resnet50")):
        for mk in mode_order:
            sub = sorted(
                [r for r in payload["concurrency"] if r["model"] == arch and r["mode"] == mk],
                key=lambda x: x["concurrency"],
            )
            ax.plot([r["concurrency"] for r in sub], [r["rps"] for r in sub], marker="o", label=mk)
        ax.set_xlabel("Concurrency")
        ax.set_ylabel("Throughput (RPS)")
        ax.set_title(f"{arch} Worker Throughput (Dynamic Batching ON)")
        ax.set_xticks([1, 8, 16, 32])
        ax.legend(fontsize=8)
    _save(fig, "03_worker_concurrency_rps")

    # 04 ImageNetV2 total latency & throughput
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    xp = np.arange(len(mode_order))
    w = 0.36
    for i, m in enumerate(iv):
        ys = [m["modes"][mk]["total_ms_p50"] for mk in mode_order]
        ax.bar(xp + (i - 0.5) * w, ys, width=w, label=f"{m['model']} (1,000 samples)")
    ax.set_xticks(xp)
    ax.set_xticklabels(mode_labels)
    ax.set_ylabel("Median Total Worker Time (ms / 1,000 samples)")
    ax.set_title("Phase 11.4.1 — Paired ImageNetV2 Total Worker Time (5 Alternating Trials)")
    ax.legend(fontsize=8.5)
    _save(fig, "04_imagenetv2_paired_latency")

    # 05 Accuracy & agreement
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.6))
    for m in iv:
        ax1.plot(
            xp,
            [m["modes"][mk]["top1_acc"] * 100 for mk in mode_order],
            marker="o",
            label=f"{m['model']} Top-1",
        )
        ax1.plot(
            xp,
            [m["modes"][mk]["top5_acc"] * 100 for mk in mode_order],
            marker="s",
            linestyle="--",
            label=f"{m['model']} Top-5",
        )
    ax1.set_xticks(xp)
    ax1.set_xticklabels(mode_labels, fontsize=8)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("ImageNetV2 Accuracy Across All 4 Modes")
    ax1.legend(fontsize=8)
    for i, m in enumerate(iv):
        ax2.bar(
            xp + (i - 0.5) * w,
            [m["modes"][mk]["top5_exact_agree"] * 100 for mk in mode_order],
            width=w,
            label=m["model"],
        )
    ax2.set_xticks(xp)
    ax2.set_xticklabels(mode_labels, fontsize=8)
    ax2.set_ylim(95.0, 100.5)
    ax2.set_ylabel("Exact Top-5 Agreement vs Standard (%)")
    ax2.set_title("Exact Top-5 Prediction Agreement")
    ax2.legend(fontsize=8.2)
    _save(fig, "05_imagenetv2_accuracy_agreement")

    # 06 Numerical parity across batch sizes 1..32
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.5))
    for arch in ("resnet18", "resnet50"):
        sub = [r for r in payload["numerical_matrix"] if r["model"] == arch]
        bs = [r["batch_size"] for r in sub]
        ax1.plot(bs, [r["pre_max_logit_abs_err"] for r in sub], marker="o", label=arch)
        ax2.plot(bs, [r["comb_max_prob_abs_err"] for r in sub], marker="s", label=arch)
    ax1.set_xlabel("Batch Size")
    ax1.set_ylabel("Max Abs Logit Error vs Standard")
    ax1.set_title("PREPROCESS_ONLY Logit Parity (Strict FP32)")
    ax1.set_xticks([1, 2, 4, 8, 16, 32])
    ax1.legend()
    ax2.set_xlabel("Batch Size")
    ax2.set_ylabel("Max Abs Prob Error vs FP64 Ref")
    ax2.set_title("COMBINED Top-5 Probability Parity")
    ax2.set_xticks([1, 2, 4, 8, 16, 32])
    ax2.legend()
    _save(fig, "06_batch_numerical_parity")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    specs = {
        "resnet18": _make_model_spec("resnet18", max_batch=32),
        "resnet50": _make_model_spec("resnet50", max_batch=32),
    }
    samples = _load_imagenetv2_samples(1000)
    print(f"Pre-SMI={_smi()} | loaded {len(samples)} unique ImageNetV2 samples")

    rt = RuntimeManager()
    rt.start()
    try:
        num_matrix = run_numerical_matrix(rt, specs)
        iv_results = run_imagenetv2_validation(rt, specs, samples, batch_size=32, trials=5)
    finally:
        rt.shutdown()

    conc_rows = asyncio.run(run_worker_concurrency_bench(specs))
    payload: dict[str, Any] = {
        "phase": "11.4.1",
        "numerical_matrix": num_matrix,
        "imagenetv2": iv_results,
        "concurrency": conc_rows,
        "smi_post": _smi(),
    }
    out_path = OUT_DIR / "phase1141_worker.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    generate_charts(payload)
    print(f"Saved {out_path} and 6 PNG+SVG chart pairs to {CHART_DIR}")


if __name__ == "__main__":
    main()
