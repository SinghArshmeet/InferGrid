"""Reproducible Phase 7 dynamic batching benchmark suite (RTX 4060 Laptop GPU).

Outputs raw measurements to gitignored ``benchmarks/results/phase-07/results.json``.
Does NOT modify historical Phase 2/2.5/6.5 benchmark outputs.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from benchmarks.hardware import collect_hardware_environment
from engine.batching.contracts import BatchingConfig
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
from engine.contracts.requests import InferenceRequest, TensorPayload
from engine.runtime.manager import RuntimeManager
from PIL import Image

OUT_DIR = Path("benchmarks/results/phase-07")
IMAGENET_V2_ROOT = Path.home() / ".cache" / "infergrid" / "datasets" / "imagenetv2"


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (p / 100.0) * (len(s) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return round(s[lo] + (s[hi] - s[lo]) * frac, 3)


def _model_spec(
    arch: str,
    precision: PrecisionKind,
    max_batch_size: int = 32,
    instance_id: str = "bench",
) -> ModelSpec:
    return ModelSpec(
        identity=ModelIdentity(model_id=arch, version="1.0.0", instance_id=instance_id),
        architecture=arch,
        input_spec=TensorSpec(name="input", shape=(-1, 3, 224, 224), dtype=TensorDType.FLOAT32),
        output_spec=TensorSpec(name="output", shape=(-1, 1000), dtype=TensorDType.FLOAT32),
        min_batch_size=1,
        max_batch_size=max_batch_size,
        max_input_bytes=64 * 1024 * 1024,
        backend_config=BackendConfig(
            backend=BackendType.PYTORCH,
            device=DeviceKind.CUDA,
            precision=PrecisionPolicy(
                requested=precision,
                execution_mode=ExecutionMode.STANDARD,
                allow_tf32=False,
            ),
            warmup_iterations=3,
            use_pretrained=True,
            seed=42,
        ),
    )


def _make_inputs(count: int, batch_size: int = 1, seed: int = 42) -> list[TensorPayload]:
    gen = torch.Generator().manual_seed(seed)
    payloads: list[TensorPayload] = []
    for _ in range(count):
        t = torch.randn((batch_size, 3, 224, 224), generator=gen, dtype=torch.float32)
        payloads.append(
            TensorPayload(
                name="input",
                shape=tuple(t.shape),
                dtype=TensorDType.FLOAT32,
                data=t.contiguous().numpy().tobytes(),
            )
        )
    return payloads


def _nvml_sample() -> tuple[float | None, float | None]:
    try:
        import pynvml

        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        util = pynvml.nvmlDeviceGetUtilizationRates(h)
        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
        return float(util.gpu), round(float(mem.used) / (1024 * 1024), 2)
    except Exception:
        return None, None


async def _run_closed_loop(
    rt: RuntimeManager,
    spec: ModelSpec,
    payloads: list[TensorPayload],
    *,
    concurrency: int,
    total_requests: int,
    warmup_requests: int,
    tag: str,
) -> dict[str, Any]:
    # Warm up
    w_tasks = [
        asyncio.create_task(
            rt.async_infer(
                InferenceRequest(
                    request_id=f"{tag}-w-{i}",
                    model=spec.identity,
                    tensor=payloads[i % len(payloads)],
                )
            )
        )
        for i in range(warmup_requests)
    ]
    await asyncio.gather(*w_tasks)

    sem = asyncio.Semaphore(concurrency)
    latencies_ms: list[float] = []
    queue_waits_ms: list[float] = []
    batch_sizes: list[int] = []
    errors = 0
    rejected = 0
    gpu_utils: list[float] = []
    gpu_mems: list[float] = []
    samples_done = 0

    stop_poll = asyncio.Event()

    async def _poll_gpu() -> None:
        while not stop_poll.is_set():
            u, m = _nvml_sample()
            if u is not None:
                gpu_utils.append(u)
            if m is not None:
                gpu_mems.append(m)
            await asyncio.sleep(0.05)

    poller = asyncio.create_task(_poll_gpu())
    t0 = time.perf_counter()

    async def _one(i: int) -> None:
        nonlocal errors, rejected, samples_done
        async with sem:
            pl = payloads[i % len(payloads)]
            s0 = time.perf_counter()
            try:
                resp = await rt.async_infer(
                    InferenceRequest(
                        request_id=f"{tag}-{i}",
                        model=spec.identity,
                        tensor=pl,
                    ),
                    timeout_s=30.0,
                )
                dt_ms = (time.perf_counter() - s0) * 1000.0
                latencies_ms.append(dt_ms)
                queue_waits_ms.append(
                    resp.batch_queue_wait_ms
                    if resp.batch_queue_wait_ms is not None
                    else resp.timing.queue_wait_ms
                )
                batch_sizes.append(resp.batch_size)
                samples_done += pl.shape[0]
            except Exception as exc:
                if "QUEUE_FULL" in str(exc) or "QUEUE_MEMORY" in str(exc):
                    rejected += 1
                else:
                    errors += 1

    await asyncio.gather(*[_one(i) for i in range(total_requests)])
    elapsed_s = max(1e-6, time.perf_counter() - t0)
    stop_poll.set()
    await poller

    health = rt.health_check()
    gpu_alloc = health.memory.gpu_peak_allocated_mib if health.memory else None
    gpu_res = health.memory.gpu_peak_reserved_mib if health.memory else None
    hist: dict[int, int] = {}
    for b in batch_sizes:
        hist[b] = hist.get(b, 0) + 1

    return {
        "tag": tag,
        "concurrency": concurrency,
        "total_requests": total_requests,
        "completed_requests": len(latencies_ms),
        "samples_completed": samples_done,
        "elapsed_s": round(elapsed_s, 4),
        "requests_per_sec": round(len(latencies_ms) / elapsed_s, 2),
        "samples_per_sec": round(samples_done / elapsed_s, 2),
        "latency_p50_ms": _pct(latencies_ms, 50.0),
        "latency_p95_ms": _pct(latencies_ms, 95.0),
        "latency_p99_ms": _pct(latencies_ms, 99.0),
        "queue_wait_p50_ms": _pct(queue_waits_ms, 50.0),
        "queue_wait_p95_ms": _pct(queue_waits_ms, 95.0),
        "mean_effective_batch_size": round(sum(batch_sizes) / max(1, len(batch_sizes)), 2),
        "batch_size_distribution": hist,
        "errors": errors,
        "rejected": rejected,
        "gpu_util_mean_pct": round(sum(gpu_utils) / len(gpu_utils), 1) if gpu_utils else None,
        "gpu_mem_used_mib": max(gpu_mems) if gpu_mems else None,
        "gpu_peak_allocated_mib": gpu_alloc,
        "gpu_peak_reserved_mib": gpu_res,
    }


async def _run_open_loop(
    rt: RuntimeManager,
    spec: ModelSpec,
    payloads: list[TensorPayload],
    *,
    target_rps: float,
    duration_s: float,
    tag: str,
) -> dict[str, Any]:
    """Fixed-schedule offered-load test (avoids coordinated omission)."""
    interval_s = 1.0 / target_rps
    count = max(1, int(target_rps * duration_s))
    latencies_ms: list[float] = []
    errors = 0
    rejected = 0
    start = time.perf_counter()
    tasks: list[asyncio.Task[None]] = []

    async def _send(idx: int, scheduled_t: float) -> None:
        nonlocal errors, rejected
        pl = payloads[idx % len(payloads)]
        try:
            await rt.async_infer(
                InferenceRequest(
                    request_id=f"{tag}-{idx}",
                    model=spec.identity,
                    tensor=pl,
                ),
                timeout_s=5.0,
            )
            latencies_ms.append((time.perf_counter() - scheduled_t) * 1000.0)
        except Exception as exc:
            if "QUEUE_FULL" in str(exc) or "QUEUE_MEMORY" in str(exc):
                rejected += 1
            else:
                errors += 1

    for i in range(count):
        sched_t = start + i * interval_s
        wait = sched_t - time.perf_counter()
        if wait > 0:
            await asyncio.sleep(wait)
        tasks.append(asyncio.create_task(_send(i, sched_t)))
    await asyncio.gather(*tasks)
    elapsed_s = max(1e-6, time.perf_counter() - start)
    return {
        "tag": tag,
        "target_rps": target_rps,
        "submitted": count,
        "completed": len(latencies_ms),
        "achieved_rps": round(len(latencies_ms) / elapsed_s, 2),
        "rejection_rate_pct": round(100.0 * rejected / max(1, count), 2),
        "error_rate_pct": round(100.0 * errors / max(1, count), 2),
        "latency_p50_ms": _pct(latencies_ms, 50.0),
        "latency_p95_ms": _pct(latencies_ms, 95.0),
        "latency_p99_ms": _pct(latencies_ms, 99.0),
    }


def _load_imagenet_v2_subset(limit: int = 64) -> tuple[list[TensorPayload], list[int]]:
    manifest_path = IMAGENET_V2_ROOT / "manifest.json"
    if not manifest_path.exists():
        return [], []
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
    payloads: list[TensorPayload] = []
    labels: list[int] = []
    root = Path(data["dataset_root"])
    for rec in data["samples"][:limit]:
        with Image.open(root / rec["relative_path"]) as im:
            im = im.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
            arr = np.asarray(im, dtype=np.float32) / 255.0
            arr = arr[16:240, 16:240, :].transpose(2, 0, 1)
            arr = (arr - mean) / std
            payloads.append(
                TensorPayload(
                    name="input",
                    shape=(1, 3, 224, 224),
                    dtype=TensorDType.FLOAT32,
                    data=np.ascontiguousarray(arr, dtype=np.float32).tobytes(),
                )
            )
            labels.append(int(rec["label"]))
    return payloads, labels


async def _validate_numerical_correctness(
    arch: str,
    precision: PrecisionKind,
    payloads: list[TensorPayload],
) -> dict[str, Any]:
    spec_seq = _model_spec(arch, precision, max_batch_size=16, instance_id="num-seq")
    spec_bat = _model_spec(arch, precision, max_batch_size=16, instance_id="num-bat")

    rt_seq = RuntimeManager(batching_config=BatchingConfig(enabled=False))
    rt_seq.start()
    try:
        rt_seq.load_model(spec_seq)
        ref_logits: list[np.ndarray[Any, Any]] = []
        for i, pl in enumerate(payloads):
            r = await rt_seq.async_infer(
                InferenceRequest(request_id=f"nr-{i}", model=spec_seq.identity, tensor=pl)
            )
            ref_logits.append(np.frombuffer(r.output.data, dtype=np.float32).copy())
    finally:
        rt_seq.shutdown()

    rt_bat = RuntimeManager(
        max_queue_size=64,
        batching_config=BatchingConfig(
            enabled=True,
            max_batch_size=16,
            preferred_batch_sizes=(4, 8, 16),
            max_queue_delay_ms=10.0,
        ),
    )
    rt_bat.start()
    try:
        rt_bat.load_model(spec_bat)
        tasks = [
            asyncio.create_task(
                rt_bat.async_infer(
                    InferenceRequest(request_id=f"nb-{i}", model=spec_bat.identity, tensor=pl)
                )
            )
            for i, pl in enumerate(payloads)
        ]
        resps = await asyncio.gather(*tasks)
        bat_logits = [np.frombuffer(r.output.data, dtype=np.float32).copy() for r in resps]
        batch_sizes = [r.batch_size for r in resps]
    finally:
        if rt_bat.batch_scheduler is not None:
            await rt_bat.batch_scheduler.shutdown()
        rt_bat.shutdown()

    ref_arr = np.stack(ref_logits, axis=0)
    bat_arr = np.stack(bat_logits, axis=0)
    abs_err = np.abs(bat_arr - ref_arr)
    top1_agree = float(np.mean(np.argmax(bat_arr, axis=1) == np.argmax(ref_arr, axis=1)))
    ref_top5 = np.argsort(-ref_arr, axis=1)[:, :5]
    bat_top5 = np.argsort(-bat_arr, axis=1)[:, :5]
    top5_overlap = float(
        np.mean(
            [
                len(set(r.tolist()) & set(b.tolist())) / 5.0
                for r, b in zip(ref_top5, bat_top5, strict=True)
            ]
        )
    )
    atol, rtol = (1e-5, 1.3e-6) if precision is PrecisionKind.FP32 else (1e-2, 1e-2)
    allowed = atol + rtol * np.abs(ref_arr)
    violations = int(np.sum(abs_err > allowed))
    return {
        "architecture": arch,
        "precision": precision.value,
        "num_samples": len(payloads),
        "unique_batch_sizes_used": sorted(set(batch_sizes)),
        "top1_agreement": round(top1_agree, 6),
        "top5_overlap": round(top5_overlap, 6),
        "mean_abs_logit_err": float(f"{float(np.mean(abs_err)):.3e}"),
        "max_abs_logit_err": float(f"{float(np.max(abs_err)):.3e}"),
        "tolerance_policy": f"combined_v1 (atol={atol}, rtol={rtol})",
        "tolerance_violations": violations,
        "correlation_verified": all(r.request_id == f"nb-{i}" for i, r in enumerate(resps)),
    }


async def main() -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Phase 7 RTX 4060 benchmarks.")

    hw = asdict(collect_hardware_environment())
    pool_bs1 = _make_inputs(16, batch_size=1, seed=42)

    results: dict[str, Any] = {
        "timestamp_utc": datetime.now(tz=UTC).isoformat(),
        "hardware": hw,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "experiments": {},
        "numerical_correctness": [],
    }

    # --- Experiment 1: ResNet-18 CUDA FP32 ---
    print("Running ResNet-18 CUDA FP32 sequential vs dynamic vs sweeps...")
    r18_seq: list[dict[str, Any]] = []
    spec_r18 = _model_spec("resnet18", PrecisionKind.FP32, max_batch_size=32, instance_id="r18-seq")
    rt_seq = RuntimeManager(max_queue_size=128, batching_config=BatchingConfig(enabled=False))
    rt_seq.start()
    try:
        rt_seq.load_model(spec_r18)
        for c in (1, 2, 4, 8, 16, 32, 64):
            n_req = max(32, min(128, c * 4))
            row = await _run_closed_loop(
                rt_seq,
                spec_r18,
                pool_bs1,
                concurrency=c,
                total_requests=n_req,
                warmup_requests=8,
                tag=f"r18-seq-c{c}",
            )
            r18_seq.append(row)
            print(
                f"  R18 seq c={c:2d}: {row['samples_per_sec']:7.1f} sps"
                f"  P50={row['latency_p50_ms']:6.2f}ms  P99={row['latency_p99_ms']:6.2f}ms"
            )
    finally:
        rt_seq.shutdown()

    r18_dyn: list[dict[str, Any]] = []
    spec_r18d = _model_spec(
        "resnet18", PrecisionKind.FP32, max_batch_size=32, instance_id="r18-dyn"
    )
    rt_dyn = RuntimeManager(
        max_queue_size=128,
        batching_config=BatchingConfig(
            enabled=True,
            max_batch_size=32,
            preferred_batch_sizes=(4, 8, 16, 32),
            max_queue_delay_ms=2.0,
            max_queue_requests=256,
            max_in_flight_batches=4,
        ),
    )
    rt_dyn.start()
    try:
        rt_dyn.load_model(spec_r18d)
        for c in (1, 2, 4, 8, 16, 32, 64):
            n_req = max(64, min(256, c * 6))
            row = await _run_closed_loop(
                rt_dyn,
                spec_r18d,
                pool_bs1,
                concurrency=c,
                total_requests=n_req,
                warmup_requests=8,
                tag=f"r18-dyn-c{c}",
            )
            r18_dyn.append(row)
            print(
                f"  R18 dyn c={c:2d}: {row['samples_per_sec']:7.1f} sps"
                f"  P50={row['latency_p50_ms']:6.2f}ms  P99={row['latency_p99_ms']:6.2f}ms"
                f"  avgBS={row['mean_effective_batch_size']}"
            )

        # Open-loop offered load test on ResNet-18 dynamic
        r18_open: list[dict[str, Any]] = []
        for rps in (50.0, 150.0, 250.0, 400.0):
            ol = await _run_open_loop(
                rt_dyn,
                spec_r18d,
                pool_bs1,
                target_rps=rps,
                duration_s=1.5,
                tag=f"r18-ol-{int(rps)}",
            )
            r18_open.append(ol)
            print(
                f"  R18 open-loop {rps:5.0f} rps -> achieved={ol['achieved_rps']:6.1f}"
                f"  P99={ol['latency_p99_ms']:6.1f}ms  rej={ol['rejection_rate_pct']}%"
            )
    finally:
        if rt_dyn.batch_scheduler is not None:
            await rt_dyn.batch_scheduler.shutdown()
        rt_dyn.shutdown()

    # Delay sweep (ResNet-18, c=16, max_bs=16)
    r18_delay_sweep: list[dict[str, Any]] = []
    for dms in (0.0, 1.0, 2.0, 5.0):
        spec_sw = _model_spec(
            "resnet18", PrecisionKind.FP32, max_batch_size=16, instance_id=f"r18-d{int(dms)}"
        )
        rt_sw = RuntimeManager(
            max_queue_size=64,
            batching_config=BatchingConfig(
                enabled=True,
                max_batch_size=16,
                preferred_batch_sizes=(4, 8, 16),
                max_queue_delay_ms=dms,
            ),
        )
        rt_sw.start()
        try:
            rt_sw.load_model(spec_sw)
            row = await _run_closed_loop(
                rt_sw,
                spec_sw,
                pool_bs1,
                concurrency=16,
                total_requests=128,
                warmup_requests=8,
                tag=f"r18-delay-{int(dms)}",
            )
            row["delay_ms"] = dms
            r18_delay_sweep.append(row)
            print(
                f"  R18 delay={dms:.0f}ms: {row['samples_per_sec']:7.1f} sps"
                f"  qP50={row['queue_wait_p50_ms']:.2f}ms  P99={row['latency_p99_ms']:.2f}ms"
                f"  avgBS={row['mean_effective_batch_size']}"
            )
        finally:
            if rt_sw.batch_scheduler is not None:
                await rt_sw.batch_scheduler.shutdown()
            rt_sw.shutdown()

    # Max-batch sweep (ResNet-18, c=16, delay=2ms)
    r18_maxbs_sweep: list[dict[str, Any]] = []
    for mbs in (4, 8, 16, 32):
        prefs = tuple(p for p in (4, 8, 16, 32) if p <= mbs)
        spec_m = _model_spec(
            "resnet18", PrecisionKind.FP32, max_batch_size=mbs, instance_id=f"r18-m{mbs}"
        )
        rt_m = RuntimeManager(
            max_queue_size=64,
            batching_config=BatchingConfig(
                enabled=True,
                max_batch_size=mbs,
                preferred_batch_sizes=prefs,
                max_queue_delay_ms=2.0,
            ),
        )
        rt_m.start()
        try:
            rt_m.load_model(spec_m)
            row = await _run_closed_loop(
                rt_m,
                spec_m,
                pool_bs1,
                concurrency=16,
                total_requests=128,
                warmup_requests=8,
                tag=f"r18-mbs-{mbs}",
            )
            row["max_batch_size"] = mbs
            r18_maxbs_sweep.append(row)
        finally:
            if rt_m.batch_scheduler is not None:
                await rt_m.batch_scheduler.shutdown()
            rt_m.shutdown()

    # Pre-batched reference (ResNet-18)
    r18_prebat: list[dict[str, Any]] = []
    spec_pb = _model_spec("resnet18", PrecisionKind.FP32, max_batch_size=32, instance_id="r18-pb")
    rt_pb = RuntimeManager(max_queue_size=32, batching_config=BatchingConfig(enabled=False))
    rt_pb.start()
    try:
        rt_pb.load_model(spec_pb)
        for bs in (1, 4, 8, 16, 32):
            pl = _make_inputs(2, batch_size=bs, seed=77)
            row = await _run_closed_loop(
                rt_pb,
                spec_pb,
                pl,
                concurrency=1,
                total_requests=max(8, 64 // bs),
                warmup_requests=4,
                tag=f"r18-pb-b{bs}",
            )
            row["static_batch_size"] = bs
            r18_prebat.append(row)
            print(
                f"  R18 pre-batched bs={bs:2d}: {row['samples_per_sec']:7.1f} sps"
                f"  vram={row['gpu_peak_allocated_mib']} MiB"
            )
    finally:
        rt_pb.shutdown()

    # --- Experiment 2: ResNet-50 CUDA FP32 ---
    print("Running ResNet-50 CUDA FP32 sequential vs dynamic vs pre-batched...")
    r50_seq: list[dict[str, Any]] = []
    spec_r50 = _model_spec("resnet50", PrecisionKind.FP32, max_batch_size=32, instance_id="r50-seq")
    rt_r50s = RuntimeManager(max_queue_size=64, batching_config=BatchingConfig(enabled=False))
    rt_r50s.start()
    try:
        rt_r50s.load_model(spec_r50)
        for c in (1, 2, 4, 8, 16, 32):
            row = await _run_closed_loop(
                rt_r50s,
                spec_r50,
                pool_bs1,
                concurrency=c,
                total_requests=max(24, min(64, c * 3)),
                warmup_requests=4,
                tag=f"r50-seq-c{c}",
            )
            r50_seq.append(row)
            print(
                f"  R50 seq c={c:2d}: {row['samples_per_sec']:7.1f} sps"
                f"  P50={row['latency_p50_ms']:6.2f}ms"
            )
    finally:
        rt_r50s.shutdown()

    r50_dyn: list[dict[str, Any]] = []
    spec_r50d = _model_spec(
        "resnet50", PrecisionKind.FP32, max_batch_size=16, instance_id="r50-dyn"
    )
    rt_r50d = RuntimeManager(
        max_queue_size=64,
        batching_config=BatchingConfig(
            enabled=True,
            max_batch_size=16,
            preferred_batch_sizes=(4, 8, 16),
            max_queue_delay_ms=2.0,
            max_queue_requests=256,
            max_in_flight_batches=4,
        ),
    )
    rt_r50d.start()
    try:
        rt_r50d.load_model(spec_r50d)
        for c in (1, 2, 4, 8, 16, 32):
            row = await _run_closed_loop(
                rt_r50d,
                spec_r50d,
                pool_bs1,
                concurrency=c,
                total_requests=max(32, min(96, c * 4)),
                warmup_requests=4,
                tag=f"r50-dyn-c{c}",
            )
            r50_dyn.append(row)
            print(
                f"  R50 dyn c={c:2d}: {row['samples_per_sec']:7.1f} sps"
                f"  P50={row['latency_p50_ms']:6.2f}ms  avgBS={row['mean_effective_batch_size']}"
            )
    finally:
        if rt_r50d.batch_scheduler is not None:
            await rt_r50d.batch_scheduler.shutdown()
        rt_r50d.shutdown()

    # Pre-batched ResNet-50 (memory vs batch size)
    r50_prebat: list[dict[str, Any]] = []
    spec_r50pb = _model_spec(
        "resnet50", PrecisionKind.FP32, max_batch_size=32, instance_id="r50-pb"
    )
    rt_r50pb = RuntimeManager(max_queue_size=32, batching_config=BatchingConfig(enabled=False))
    rt_r50pb.start()
    try:
        rt_r50pb.load_model(spec_r50pb)
        for bs in (1, 4, 8, 16, 32):
            pl = _make_inputs(2, batch_size=bs, seed=99)
            row = await _run_closed_loop(
                rt_r50pb,
                spec_r50pb,
                pl,
                concurrency=1,
                total_requests=max(4, 32 // bs),
                warmup_requests=2,
                tag=f"r50-pb-b{bs}",
            )
            row["static_batch_size"] = bs
            r50_prebat.append(row)
            print(
                f"  R50 pre-batched bs={bs:2d}: {row['samples_per_sec']:7.1f} sps"
                f"  vram={row['gpu_peak_allocated_mib']} MiB"
            )
    finally:
        rt_r50pb.shutdown()

    # Policy-permitted ResNet-50 CUDA FP16 (max_batch_size=16; BS=32 forbidden under STANDARD!)
    spec_r50f16 = _model_spec(
        "resnet50", PrecisionKind.FP16, max_batch_size=32, instance_id="r50-f16"
    )
    rt_r50f16 = RuntimeManager(
        max_queue_size=64,
        batching_config=BatchingConfig(
            enabled=True,
            max_batch_size=32,
            preferred_batch_sizes=(4, 8, 16, 32),
            max_queue_delay_ms=2.0,
        ),
    )
    rt_r50f16.start()
    try:
        rt_r50f16.load_model(spec_r50f16)
        r50_fp16_row = await _run_closed_loop(
            rt_r50f16,
            spec_r50f16,
            pool_bs1,
            concurrency=32,
            total_requests=64,
            warmup_requests=4,
            tag="r50-fp16-c32",
        )
        print(
            f"  R50 FP16 dyn c=32: {r50_fp16_row['samples_per_sec']:7.1f} sps"
            f"  bs_dist={r50_fp16_row['batch_size_distribution']}"
        )
    finally:
        if rt_r50f16.batch_scheduler is not None:
            await rt_r50f16.batch_scheduler.shutdown()
        rt_r50f16.shutdown()

    results["experiments"] = {
        "resnet18_fp32_sequential": r18_seq,
        "resnet18_fp32_dynamic": r18_dyn,
        "resnet18_fp32_open_loop": r18_open,
        "resnet18_fp32_delay_sweep": r18_delay_sweep,
        "resnet18_fp32_maxbs_sweep": r18_maxbs_sweep,
        "resnet18_fp32_prebatched": r18_prebat,
        "resnet50_fp32_sequential": r50_seq,
        "resnet50_fp32_dynamic": r50_dyn,
        "resnet50_fp32_prebatched": r50_prebat,
        "resnet50_fp16_dynamic_guarded": r50_fp16_row,
    }

    # --- Section 12: Numerical Correctness on Real ImageNetV2 Subset ---
    real_payloads, _labels = _load_imagenet_v2_subset(64)
    if real_payloads:
        print(f"Validating numerical correctness on {len(real_payloads)} real ImageNetV2 images...")
        for arch, prec in (
            ("resnet18", PrecisionKind.FP32),
            ("resnet50", PrecisionKind.FP32),
        ):
            nc = await _validate_numerical_correctness(arch, prec, real_payloads)
            results["numerical_correctness"].append(nc)
            print(
                f"  {arch} {prec.value}: top1_agree={nc['top1_agreement']}"
                f" top5={nc['top5_overlap']} max_err={nc['max_abs_logit_err']}"
                f" violations={nc['tolerance_violations']}"
            )
    else:
        print("ImageNetV2 cache not found; skipping real-image numerical validation.")

    return results


def _cli() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = asyncio.run(main())
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    _cli()
