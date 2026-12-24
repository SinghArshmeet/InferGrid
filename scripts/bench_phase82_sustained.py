"""Phase 8.2 sustained CUDA FP32 paired benchmark (>= 30s per measured config).

Runs matched enabled=False vs enabled=True paired trials for ResNet-18 and ResNet-50
CUDA FP32 at concurrency 16 for 30+ seconds per cell — spanning 6+ snapshot refresh
intervals (memory_snapshot_max_age_ms = 5000 ms) — to measure real steady-state
overhead, refresh frequency, profile hits/misses, workspace accounting, and drift.

Saves raw JSON to gitignored ``benchmarks/results/phase-08/phase82_sustained.json``.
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

OUT_PATH = Path("benchmarks/results/phase-08/phase82_sustained.json")
DURATION_S = 30.0
CONCURRENCY = 16


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (p / 100.0) * (len(s) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    return round(s[lo] + (s[hi] - s[lo]) * (idx - lo), 3)


def _spec(arch: str) -> ModelSpec:
    return ModelSpec(
        identity=ModelIdentity(model_id=f"p82-{arch}-fp32", version="1.0.0"),
        architecture=arch,
        input_spec=TensorSpec(name="input", shape=(-1, 3, 224, 224), dtype=TensorDType.FLOAT32),
        output_spec=TensorSpec(name="logits", shape=(-1, 1000), dtype=TensorDType.FLOAT32),
        backend_config=BackendConfig(
            backend=BackendType.PYTORCH,
            device=DeviceKind.CUDA,
            precision=PrecisionPolicy(
                requested=PrecisionKind.FP32,
                execution_mode=ExecutionMode.STANDARD,
                allow_tf32=False,
            ),
            warmup_iterations=2,
            use_pretrained=False,
            seed=42,
        ),
        min_batch_size=1,
        max_batch_size=32,
    )


def _input_bytes(seed: int = 42) -> bytes:
    gen = torch.Generator().manual_seed(seed)
    t = torch.randn((1, 3, 224, 224), generator=gen, dtype=torch.float32)
    return np.ascontiguousarray(t.numpy(), dtype="<f4").tobytes()


async def _run_sustained_cell(arch: str, enabled: bool, rep: int) -> dict[str, Any]:
    raw = _input_bytes(seed=42 + rep)
    rt = RuntimeManager(
        batching_config=BatchingConfig(
            enabled=True,
            max_batch_size=32,
            preferred_batch_sizes=(4, 8, 16, 32),
            max_queue_delay_ms=2.0,
        ),
        memory_config=MemoryManagementConfig(enabled=enabled, snapshot_max_age_ms=5000.0),
    )
    rt.start()
    try:
        sp = _spec(arch)
        rt.load_model(sp)
        # Warmup requests
        for w in range(16):
            await rt.async_infer(
                InferenceRequest(
                    request_id=f"w-{arch}-{enabled}-{rep}-{w}",
                    model=sp.identity,
                    tensor=TensorPayload(
                        name="input", shape=(1, 3, 224, 224), dtype=TensorDType.FLOAT32, data=raw
                    ),
                )
            )
        snap_before = rt.get_gpu_memory_snapshot(refresh=True)
        alloc_before = int(snap_before.allocator_allocated_bytes or 0)
        res_before = int(snap_before.allocator_reserved_bytes or 0)
        mm_before = rt.get_memory_management_metrics()
        _, hits_before, misses_before = rt.memory_profile_store.stats()

        lats: list[float] = []
        errors = 0
        req_counter = 0
        deadline = time.monotonic() + DURATION_S
        t0 = time.perf_counter()

        async def _worker(wid: int) -> None:
            nonlocal req_counter, errors
            while time.monotonic() < deadline:
                req_counter += 1
                rid = f"s-{arch}-{enabled}-{rep}-{wid}-{req_counter}"
                s0 = time.perf_counter()
                try:
                    await rt.async_infer(
                        InferenceRequest(
                            request_id=rid,
                            model=sp.identity,
                            tensor=TensorPayload(
                                name="input",
                                shape=(1, 3, 224, 224),
                                dtype=TensorDType.FLOAT32,
                                data=raw,
                            ),
                        )
                    )
                    lats.append((time.perf_counter() - s0) * 1000.0)
                except Exception:
                    errors += 1

        await asyncio.gather(*[_worker(w) for w in range(CONCURRENCY)])
        elapsed = max(1e-6, time.perf_counter() - t0)
        snap_after = rt.get_gpu_memory_snapshot(refresh=True)
        mm_after = rt.get_memory_management_metrics()
        p_count, hits_after, misses_after = rt.memory_profile_store.stats()
        bs_metrics = rt.get_batch_scheduler_metrics()
        if rt.batch_scheduler is not None:
            await rt.batch_scheduler.shutdown(timeout_s=5.0)
        return {
            "architecture": arch,
            "repetition": rep,
            "enabled": enabled,
            "duration_s": round(elapsed, 2),
            "requests_ok": len(lats),
            "errors": errors,
            "rps": round(len(lats) / elapsed, 2),
            "p50_ms": _pct(lats, 50),
            "p95_ms": _pct(lats, 95),
            "p99_ms": _pct(lats, 99),
            "snapshot_refreshes": mm_after.snapshot_refresh_count
            - mm_before.snapshot_refresh_count,
            "profile_count": p_count,
            "profile_hits": hits_after - hits_before,
            "profile_misses": misses_after - misses_before,
            "batch_reductions": bs_metrics.memory_batch_reductions if bs_metrics else 0,
            "batch_rejections": bs_metrics.memory_batch_rejections if bs_metrics else 0,
            "active_workspace_bytes_after": rt.active_workspace_bytes,
            "alloc_before_mib": bytes_to_mib(alloc_before),
            "alloc_after_mib": bytes_to_mib(snap_after.allocator_allocated_bytes),
            "reserved_before_mib": bytes_to_mib(res_before),
            "reserved_after_mib": bytes_to_mib(snap_after.allocator_reserved_bytes),
            "alloc_drift_bytes": int(snap_after.allocator_allocated_bytes or 0) - alloc_before,
            "reserved_drift_bytes": int(snap_after.allocator_reserved_bytes or 0) - res_before,
        }
    finally:
        rt.shutdown()


async def _run_all() -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for arch in ("resnet18", "resnet50"):
        off_rows: list[dict[str, Any]] = []
        on_rows: list[dict[str, Any]] = []
        for rep in range(1, 3):  # 2 paired trials x 2 states x 30s = 120s per arch
            order = (False, True) if rep % 2 == 1 else (True, False)
            for en in order:
                row = await _run_sustained_cell(arch, en, rep)
                if en:
                    on_rows.append(row)
                else:
                    off_rows.append(row)
                print(
                    f"  {arch:8s} rep={rep} enabled={en!s:5s} dur={row['duration_s']:.1f}s "
                    f"ok={row['requests_ok']} err={row['errors']} rps={row['rps']:.2f} "
                    f"P50={row['p50_ms']:.2f} P99={row['p99_ms']:.2f} "
                    f"refreshes={row['snapshot_refreshes']} hits={row['profile_hits']} "
                    f"misses={row['profile_misses']} wsAfter={row['active_workspace_bytes_after']} "
                    f"driftB={row['alloc_drift_bytes']}/{row['reserved_drift_bytes']}",
                    flush=True,
                )
        off_rps = [r["rps"] for r in off_rows]
        on_rps = [r["rps"] for r in on_rows]
        med_off = statistics.median(off_rps)
        med_on = statistics.median(on_rps)
        ov_pct = round(100.0 * (med_off - med_on) / max(1e-6, med_off), 2)
        summary[arch] = {
            "median_off_rps": round(med_off, 2),
            "median_on_rps": round(med_on, 2),
            "median_overhead_pct": ov_pct,
            "off_rows": off_rows,
            "on_rows": on_rows,
        }
        print(
            f"  >> {arch} SUSTAINED MEDIAN: OFF={med_off:.2f} vs ON={med_on:.2f} rps "
            f"(overhead={ov_pct:+.2f}%)",
            flush=True,
        )
    return {
        "timestamp_utc": datetime.now(tz=UTC).isoformat(),
        "duration_s_per_cell": DURATION_S,
        "concurrency": CONCURRENCY,
        "snapshot_max_age_ms": 5000.0,
        "architectures": summary,
    }


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    res = asyncio.run(_run_all())
    OUT_PATH.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved Phase 8.2 sustained benchmark to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
