"""Phase 8.1 revalidation: independent profile accuracy & 5x alternating paired overhead.

1. Independent profiling pass (seed 42, fresh worker) vs validation pass
   (separate fresh worker, seed 1337). Reports raw predicted peak, observed
   peak allocated, reserved, device-free delta, safety-adjusted admission estimate,
   absolute percentage error (APE), and underestimation frequency BEFORE safety margin.
2. Five alternating paired repetitions (OFF/ON, ON/OFF, ...) comparing memory
   management disabled vs enabled on ResNet-18 and ResNet-50 CUDA FP32 (c=16).

Saves raw results to gitignored ``benchmarks/results/phase-08/phase81_revalidation.json``.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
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
from engine.memory import MemoryManagementConfig, bytes_to_mib
from engine.runtime.manager import RuntimeManager

OUT_PATH = Path("benchmarks/results/phase-08/phase81_revalidation.json")


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (p / 100.0) * (len(s) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    return round(s[lo] + (s[hi] - s[lo]) * (idx - lo), 3)


def _spec(arch: str, prec: PrecisionKind, max_bs: int = 32) -> ModelSpec:
    return ModelSpec(
        identity=ModelIdentity(model_id=f"p81-{arch}-{prec.value}", version="1.0.0"),
        architecture=arch,
        input_spec=TensorSpec(name="input", shape=(-1, 3, 224, 224), dtype=TensorDType.FLOAT32),
        output_spec=TensorSpec(name="logits", shape=(-1, 1000), dtype=TensorDType.FLOAT32),
        backend_config=BackendConfig(
            backend=BackendType.PYTORCH,
            device=DeviceKind.CUDA,
            precision=PrecisionPolicy(
                requested=prec, execution_mode=ExecutionMode.STANDARD, allow_tf32=False
            ),
            warmup_iterations=2,
            use_pretrained=False,
            seed=42,
        ),
        min_batch_size=1,
        max_batch_size=max_bs,
    )


def _input_bytes(bs: int, seed: int) -> bytes:
    gen = torch.Generator().manual_seed(seed)
    t = torch.randn((bs, 3, 224, 224), generator=gen, dtype=torch.float32)
    return np.ascontiguousarray(t.numpy(), dtype="<f4").tobytes()


def _run_pass(seed: int) -> dict[tuple[str, str, int], dict[str, Any]]:
    results: dict[tuple[str, str, int], dict[str, Any]] = {}
    configs = (
        ("resnet18", PrecisionKind.FP32, (1, 4, 8, 16, 32)),
        ("resnet18", PrecisionKind.FP16, (1, 4, 8, 16, 32)),
        ("resnet50", PrecisionKind.FP32, (1, 4, 8, 16, 32)),
        ("resnet50", PrecisionKind.FP16, (1, 4, 8, 16)),  # bs=32 excluded per Phase 2.5
    )
    for arch, prec, batch_sizes in configs:
        rt = RuntimeManager(memory_config=MemoryManagementConfig(enabled=True))
        rt.start()
        try:
            sp = _spec(arch, prec)
            base = rt.get_gpu_memory_snapshot(refresh=True, probe_cuda=True)
            base_free = int(base.device_free_bytes or 0)
            rt.load_model(sp)
            for bs in batch_sizes:
                rt.reset_peak_memory()
                rt.infer(
                    InferenceRequest(
                        request_id=f"p81-{seed}-{arch}-{prec.value}-{bs}",
                        model=sp.identity,
                        tensor=TensorPayload(
                            name="input",
                            shape=(bs, 3, 224, 224),
                            dtype=TensorDType.FLOAT32,
                            data=_input_bytes(bs, seed),
                        ),
                    )
                )
                sn = rt.get_gpu_memory_snapshot(refresh=True)
                results[(arch, prec.value, bs)] = {
                    "peak_alloc_bytes": int(sn.allocator_peak_allocated_bytes or 0),
                    "peak_reserved_bytes": int(sn.allocator_peak_reserved_bytes or 0),
                    "device_free_delta_bytes": max(0, base_free - int(sn.device_free_bytes or 0)),
                }
            rt.unload_model(sp.identity)
        finally:
            rt.shutdown()
    return results


def _independent_profile_validation() -> dict[str, Any]:
    print("=== INDEPENDENT PROFILE (seed=42) VS VALIDATION (seed=1337) ===")
    prof = _run_pass(seed=42)
    val = _run_pass(seed=1337)
    rows: list[dict[str, Any]] = []
    under_raw = 0
    under_adj = 0
    apes: list[float] = []
    for key in sorted(prof.keys()):
        arch, prec, bs = key
        raw_pred = prof[key]["peak_alloc_bytes"]
        adj_pred = int(raw_pred * 1.25)
        obs_alloc = val[key]["peak_alloc_bytes"]
        obs_res = val[key]["peak_reserved_bytes"]
        obs_free_delta = val[key]["device_free_delta_bytes"]
        ape = round(100.0 * abs(raw_pred - obs_alloc) / max(1, obs_alloc), 3)
        apes.append(ape)
        if raw_pred < obs_alloc:
            under_raw += 1
        if adj_pred < obs_alloc:
            under_adj += 1
        rows.append(
            {
                "architecture": arch,
                "precision": prec,
                "batch_size": bs,
                "raw_predicted_mib": bytes_to_mib(raw_pred),
                "observed_peak_alloc_mib": bytes_to_mib(obs_alloc),
                "observed_peak_reserved_mib": bytes_to_mib(obs_res),
                "device_free_delta_mib": bytes_to_mib(obs_free_delta),
                "safety_adjusted_1_25x_mib": bytes_to_mib(adj_pred),
                "raw_ape_pct": ape,
                "raw_underestimated": raw_pred < obs_alloc,
                "safety_adjusted_underestimated": adj_pred < obs_alloc,
            }
        )
        print(
            f"  {arch:8s} {prec:4s} bs={bs:2d}: rawPred={bytes_to_mib(raw_pred):6.2f} "
            f"obs={bytes_to_mib(obs_alloc):6.2f} res={bytes_to_mib(obs_res):6.2f} "
            f"freeDelta={bytes_to_mib(obs_free_delta):6.2f} adj={bytes_to_mib(adj_pred):6.2f} "
            f"APE={ape:.3f}%"
        )
    return {
        "count": len(rows),
        "raw_underestimation_count": under_raw,
        "safety_adjusted_underestimation_count": under_adj,
        "mean_ape_pct": round(statistics.mean(apes), 3) if apes else 0.0,
        "max_ape_pct": round(max(apes), 3) if apes else 0.0,
        "rows": rows,
    }


async def _run_overhead_cell(arch: str, enabled: bool, rep: int) -> dict[str, Any]:
    raw = _input_bytes(1, seed=100 + rep)
    rt = RuntimeManager(
        batching_config=BatchingConfig(
            enabled=True,
            max_batch_size=32,
            preferred_batch_sizes=(4, 8, 16, 32),
            max_queue_delay_ms=2.0,
        ),
        memory_config=MemoryManagementConfig(enabled=enabled),
    )
    rt.start()
    try:
        sp = _spec(arch, PrecisionKind.FP32, max_bs=32)
        rt.load_model(sp)
        for w in range(8):
            await rt.async_infer(
                InferenceRequest(
                    request_id=f"w-{arch}-{enabled}-{rep}-{w}",
                    model=sp.identity,
                    tensor=TensorPayload(
                        name="input", shape=(1, 3, 224, 224), dtype=TensorDType.FLOAT32, data=raw
                    ),
                )
            )
        sem = asyncio.Semaphore(16)
        lats: list[float] = []
        n_req = 128
        t0 = time.perf_counter()

        async def _one(
            i: int,
            _sem: asyncio.Semaphore = sem,
            _lats: list[float] = lats,
            _rt: RuntimeManager = rt,
            _sp: ModelSpec = sp,
            _raw: bytes = raw,
        ) -> None:
            async with _sem:
                s0 = time.perf_counter()
                await _rt.async_infer(
                    InferenceRequest(
                        request_id=f"ov-{arch}-{enabled}-{rep}-{i}",
                        model=_sp.identity,
                        tensor=TensorPayload(
                            name="input",
                            shape=(1, 3, 224, 224),
                            dtype=TensorDType.FLOAT32,
                            data=_raw,
                        ),
                    )
                )
                _lats.append((time.perf_counter() - s0) * 1000.0)

        await asyncio.gather(*[_one(i) for i in range(n_req)])
        elapsed = max(1e-6, time.perf_counter() - t0)
        mm = rt.get_memory_management_metrics()
        sn = rt.get_gpu_memory_snapshot(refresh=False)
        return {
            "architecture": arch,
            "repetition": rep,
            "enabled": enabled,
            "rps": round(n_req / elapsed, 2),
            "p50_ms": _pct(lats, 50),
            "p95_ms": _pct(lats, 95),
            "p99_ms": _pct(lats, 99),
            "snapshot_refreshes": mm.snapshot_refresh_count,
            "active_workspace_bytes_after": rt.active_workspace_bytes,
            "alloc_mib": bytes_to_mib(sn.allocator_allocated_bytes),
            "reserved_mib": bytes_to_mib(sn.allocator_reserved_bytes),
        }
    finally:
        rt.shutdown()


async def _paired_overhead() -> dict[str, Any]:
    print("\n=== 5x ALTERNATING PAIRED OVERHEAD (c=16, N=128) ===")
    summary: dict[str, Any] = {}
    for arch in ("resnet18", "resnet50"):
        off_rows: list[dict[str, Any]] = []
        on_rows: list[dict[str, Any]] = []
        for rep in range(1, 6):
            order = (False, True) if rep % 2 == 1 else (True, False)
            for en in order:
                row = await _run_overhead_cell(arch, en, rep)
                if en:
                    on_rows.append(row)
                else:
                    off_rows.append(row)
                print(
                    f"  {arch:8s} rep={rep} enabled={en!s:5s}: "
                    f"rps={row['rps']:6.2f} P50={row['p50_ms']:5.2f}ms "
                    f"P99={row['p99_ms']:6.2f}ms refreshes={row['snapshot_refreshes']} "
                    f"wsAfter={row['active_workspace_bytes_after']}"
                )
        off_rps = [r["rps"] for r in off_rows]
        on_rps = [r["rps"] for r in on_rows]
        med_off = statistics.median(off_rps)
        med_on = statistics.median(on_rps)
        overhead_pct = round(100.0 * (med_off - med_on) / max(1e-6, med_off), 2)
        summary[arch] = {
            "median_off_rps": round(med_off, 2),
            "median_on_rps": round(med_on, 2),
            "median_overhead_pct": overhead_pct,
            "off_rps_min_max": [min(off_rps), max(off_rps)],
            "on_rps_min_max": [min(on_rps), max(on_rps)],
            "median_off_p50_ms": round(statistics.median(r["p50_ms"] for r in off_rows), 3),
            "median_on_p50_ms": round(statistics.median(r["p50_ms"] for r in on_rows), 3),
            "median_off_p99_ms": round(statistics.median(r["p99_ms"] for r in off_rows), 3),
            "median_on_p99_ms": round(statistics.median(r["p99_ms"] for r in on_rows), 3),
            "off_rows": off_rows,
            "on_rows": on_rows,
        }
        print(
            f"  >> {arch} MEDIAN: OFF={med_off:.2f} vs ON={med_on:.2f} rps "
            f"(overhead={overhead_pct:+.2f}%)"
        )
    return summary


async def _run_all() -> dict[str, Any]:
    return {
        "timestamp_utc": datetime.now(tz=UTC).isoformat(),
        "independent_profile_validation": _independent_profile_validation(),
        "paired_overhead_5x": await _paired_overhead(),
    }


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    res = asyncio.run(_run_all())
    OUT_PATH.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 8.1 revalidation to {OUT_PATH}")


if __name__ == "__main__":
    main()
