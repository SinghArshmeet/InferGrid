"""Phase 8 reproducible GPU memory benchmarks (Experiments A-G) on RTX 4060 Laptop GPU.

Strict engineering guarantees:
- Uses fixed seed (42), identical artifacts, isolated worker process, and
  controlled peak-memory reset windows between runs.
- Preserves Phase 2.5 numerical eligibility restrictions (ResNet-50 CUDA FP16
  batch size 32 is explicitly excluded rather than run as STANDARD).
- Never deliberately exhausts physical GPU memory; Experiment D uses controlled
  synthetic budgets and Experiment F uses simulated OOM recovery.
- Saves raw measurements to gitignored ``benchmarks/results/phase-08/phase8_memory.json``.
"""

from __future__ import annotations

import asyncio
import json
import struct
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from backend.deployments.admission import (
    CONSERVATIVE_VRAM_ESTIMATES_MIB,
    ResourceAdmissionController,
    estimate_required_memory_mib,
)
from benchmarks.hardware import collect_hardware_environment
from engine.batching.contracts import BatchingConfig
from engine.batching.scheduler import DynamicBatchScheduler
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
from engine.contracts.responses import InferenceResponse, InferenceTiming
from engine.memory import (
    BYTES_PER_MIB,
    MemoryManagementConfig,
    ModelMemoryProfile,
    ModelMemoryProfileKey,
    bytes_to_mib,
)
from engine.memory.telemetry import compute_conservative_fallback_bytes
from engine.runtime.manager import RuntimeManager

OUT_PATH = Path("benchmarks/results/phase-08/phase8_memory.json")
MIB = float(BYTES_PER_MIB)


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (p / 100.0) * (len(s) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    return round(s[lo] + (s[hi] - s[lo]) * (idx - lo), 3)


def _mean(vals: list[float]) -> float:
    return round(sum(vals) / len(vals), 3) if vals else 0.0


def _nvml_util() -> float | None:
    try:
        import pynvml

        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        return float(pynvml.nvmlDeviceGetUtilizationRates(h).gpu)
    except Exception:
        return None


def _make_spec(
    arch: str,
    precision: PrecisionKind,
    max_bs: int,
    *,
    instance_id: str | None = None,
    use_pretrained: bool = False,
    img_size: int = 224,
    num_classes: int = 1000,
) -> ModelSpec:
    return ModelSpec(
        identity=ModelIdentity(
            model_id=f"p8-{arch}-{precision.value}", version="1.0.0", instance_id=instance_id
        ),
        architecture=arch,
        input_spec=TensorSpec(
            name="input", shape=(-1, 3, img_size, img_size), dtype=TensorDType.FLOAT32
        ),
        output_spec=TensorSpec(name="logits", shape=(-1, num_classes), dtype=TensorDType.FLOAT32),
        backend_config=BackendConfig(
            backend=BackendType.PYTORCH,
            device=DeviceKind.CUDA,
            precision=PrecisionPolicy(
                requested=precision,
                execution_mode=ExecutionMode.STANDARD,
                allow_tf32=False,
            ),
            warmup_iterations=1,
            use_pretrained=use_pretrained,
            seed=42,
        ),
        min_batch_size=1,
        max_batch_size=max_bs,
    )


def _make_input_bytes(bs: int, img_size: int = 224, seed: int = 42) -> bytes:
    gen = torch.Generator().manual_seed(seed)
    t = torch.randn((bs, 3, img_size, img_size), generator=gen, dtype=torch.float32)
    return np.ascontiguousarray(t.numpy(), dtype="<f4").tobytes()


def _exp_a_scaling() -> list[dict[str, Any]]:
    """Measure isolated load, warmup, inference peak, workspace & unload memory."""
    print("\n=== EXP A: Memory Scaling (ResNet-18/50, FP32/FP16, BS=1..32) ===")
    rows: list[dict[str, Any]] = []
    configs = (
        ("resnet18", PrecisionKind.FP32, (1, 2, 4, 8, 16, 32)),
        ("resnet18", PrecisionKind.FP16, (1, 2, 4, 8, 16, 32)),
        ("resnet50", PrecisionKind.FP32, (1, 2, 4, 8, 16, 32)),
        # Phase 2.5 preserved restriction: ResNet-50 CUDA FP16 BS=32 FAILED combined_v1.
        ("resnet50", PrecisionKind.FP16, (1, 2, 4, 8, 16)),
    )
    for arch, prec, batch_sizes in configs:
        rt = RuntimeManager(memory_config=MemoryManagementConfig(enabled=True))
        rt.start()
        try:
            spec = _make_spec(arch, prec, max_bs=32, use_pretrained=False)
            base_snap = rt.get_gpu_memory_snapshot(refresh=True, probe_cuda=True)
            base_alloc = int(base_snap.allocator_allocated_bytes or 0)
            load_status = rt.load_model(spec)
            loaded_snap = rt.get_gpu_memory_snapshot(refresh=True)
            load_alloc = int(loaded_snap.allocator_allocated_bytes or 0)
            load_res = int(loaded_snap.allocator_reserved_bytes or 0)
            warmup_peak_alloc = int(loaded_snap.allocator_peak_allocated_bytes or 0)

            for bs in batch_sizes:
                rt.reset_peak_memory()
                raw = _make_input_bytes(bs, 224, seed=42)
                req = InferenceRequest(
                    request_id=f"expa-{arch}-{prec.value}-bs{bs}",
                    model=spec.identity,
                    tensor=TensorPayload(
                        name="input", shape=(bs, 3, 224, 224), dtype=TensorDType.FLOAT32, data=raw
                    ),
                )
                resp = rt.infer(req)
                after_snap = rt.get_gpu_memory_snapshot(refresh=True)
                peak_alloc = int(after_snap.allocator_peak_allocated_bytes or 0)
                peak_res = int(after_snap.allocator_peak_reserved_bytes or 0)
                post_alloc = int(after_snap.allocator_allocated_bytes or 0)
                inc_ws = max(0, peak_alloc - load_alloc)
                rows.append(
                    {
                        "architecture": arch,
                        "precision": prec.value,
                        "batch_size": bs,
                        "status": "measured",
                        "load_duration_ms": load_status.load_duration_ms,
                        "exec_ms": round(resp.timing.model_exec_ms, 3),
                        "baseline_alloc_mib": bytes_to_mib(base_alloc),
                        "load_alloc_mib": bytes_to_mib(load_alloc),
                        "load_reserved_mib": bytes_to_mib(load_res),
                        "warmup_peak_alloc_mib": bytes_to_mib(warmup_peak_alloc),
                        "peak_infer_alloc_mib": bytes_to_mib(peak_alloc),
                        "peak_infer_reserved_mib": bytes_to_mib(peak_res),
                        "incremental_workspace_mib": bytes_to_mib(inc_ws),
                        "post_infer_alloc_mib": bytes_to_mib(post_alloc),
                        "device_free_mib": bytes_to_mib(after_snap.device_free_bytes),
                        "device_total_mib": bytes_to_mib(after_snap.device_total_bytes),
                        "inactive_split_mib": bytes_to_mib(after_snap.inactive_split_bytes),
                        "external_used_mib": bytes_to_mib(after_snap.external_used_bytes),
                        "alloc_retries": after_snap.allocation_retries,
                    }
                )
                print(
                    f"  {arch:8s} {prec.value:4s} bs={bs:2d}: load={bytes_to_mib(load_alloc):6.2f} "
                    f"peakAlloc={bytes_to_mib(peak_alloc):7.2f} "
                    f"peakRes={bytes_to_mib(peak_res):7.2f} "
                    f"ws={bytes_to_mib(inc_ws):6.2f} "
                    f"free={bytes_to_mib(after_snap.device_free_bytes):7.2f} MiB"
                )
            rt.unload_model(spec.identity)
            unload_snap = rt.get_gpu_memory_snapshot(refresh=True)
            for row in rows:
                if row["architecture"] == arch and row["precision"] == prec.value:
                    row["post_unload_alloc_mib"] = bytes_to_mib(
                        unload_snap.allocator_allocated_bytes
                    )
                    row["post_unload_reserved_mib"] = bytes_to_mib(
                        unload_snap.allocator_reserved_bytes
                    )
        finally:
            rt.shutdown()

    # Record preserved Phase 2.5 exclusion explicitly.
    rows.append(
        {
            "architecture": "resnet50",
            "precision": "fp16",
            "batch_size": 32,
            "status": "excluded_combined_v1_fail",
            "note": "Preserved Phase 2.5 combined_v1 failure; excluded from STANDARD mode.",
        }
    )
    return rows


def _exp_b_residency() -> list[dict[str, Any]]:
    """Measure incremental VRAM as tiny_conv, resnet18, and resnet50 co-reside."""
    print("\n=== EXP B: Multiple Resident Models ===")
    rt = RuntimeManager(memory_config=MemoryManagementConfig(enabled=True))
    rt.start()
    rows: list[dict[str, Any]] = []
    try:
        s0 = rt.get_gpu_memory_snapshot(refresh=True, probe_cuda=True)
        rows.append(
            {
                "step": "0_empty_worker",
                "resident_count": 0,
                "alloc_mib": bytes_to_mib(s0.allocator_allocated_bytes),
                "reserved_mib": bytes_to_mib(s0.allocator_reserved_bytes),
                "device_free_mib": bytes_to_mib(s0.device_free_bytes),
                "incremental_alloc_mib": 0.0,
            }
        )
        prev_alloc = int(s0.allocator_allocated_bytes or 0)
        specs = (
            (
                "1_plus_tiny_conv",
                _make_spec("tiny_conv", PrecisionKind.FP32, 4, img_size=16, num_classes=10),
            ),
            ("2_plus_resnet18", _make_spec("resnet18", PrecisionKind.FP32, 8)),
            ("3_plus_resnet50", _make_spec("resnet50", PrecisionKind.FP32, 8)),
        )
        for idx, (label, sp) in enumerate(specs, start=1):
            rt.load_model(sp)
            sn = rt.get_gpu_memory_snapshot(refresh=True)
            cur_alloc = int(sn.allocator_allocated_bytes or 0)
            rows.append(
                {
                    "step": label,
                    "resident_count": idx,
                    "alloc_mib": bytes_to_mib(cur_alloc),
                    "reserved_mib": bytes_to_mib(sn.allocator_reserved_bytes),
                    "device_free_mib": bytes_to_mib(sn.device_free_bytes),
                    "incremental_alloc_mib": bytes_to_mib(max(0, cur_alloc - prev_alloc)),
                }
            )
            print(
                f"  {label:18s}: alloc={bytes_to_mib(cur_alloc):6.2f} "
                f"inc={bytes_to_mib(max(0, cur_alloc - prev_alloc)):6.2f} "
                f"res={bytes_to_mib(sn.allocator_reserved_bytes):6.2f} "
                f"free={bytes_to_mib(sn.device_free_bytes):7.2f} MiB"
            )
            prev_alloc = cur_alloc
    finally:
        rt.shutdown()
    return rows


def _exp_c_estimation(exp_a_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compare conservative static estimates vs measured isolated peaks (with 1.25x safety)."""
    print("\n=== EXP C: Static vs Measured Profile Estimation ===")
    rows: list[dict[str, Any]] = []
    weight_bytes = {"resnet18": 44 * BYTES_PER_MIB, "resnet50": 98 * BYTES_PER_MIB}
    for r in exp_a_rows:
        if r.get("status") != "measured":
            continue
        arch, prec, bs = r["architecture"], r["precision"], int(r["batch_size"])
        if bs not in (1, 8, 16, 32):
            continue
        static_b = compute_conservative_fallback_bytes(
            architecture=arch,
            device_type="cuda",
            precision=prec,
            artifact_size_bytes=weight_bytes[arch],
            max_batch_size=bs,
        )
        measured_peak_b = round(float(r["peak_infer_alloc_mib"]) * MIB)
        profile = ModelMemoryProfile(
            key=ModelMemoryProfileKey(
                architecture=arch,
                artifact_sha256=None,
                backend="pytorch",
                backend_version="local",
                device_type="cuda",
                device_hardware_identity="rtx4060",
                gpu_architecture="sm_89",
                precision=prec,
                input_shape=(bs, 3, 224, 224),
                input_dtype="float32",
                batch_size=bs,
            ),
            baseline_allocated_bytes=0,
            model_load_allocated_bytes=round(float(r["load_alloc_mib"]) * MIB),
            model_load_reserved_bytes=round(float(r["load_reserved_mib"]) * MIB),
            warmup_peak_allocated_bytes=round(float(r["warmup_peak_alloc_mib"]) * MIB),
            peak_inference_allocated_bytes=measured_peak_b,
            peak_inference_reserved_bytes=round(float(r["peak_infer_reserved_mib"]) * MIB),
            incremental_batch_workspace_bytes=round(float(r["incremental_workspace_mib"]) * MIB),
            post_inference_allocated_bytes=round(float(r["post_infer_alloc_mib"]) * MIB),
            post_unload_allocated_bytes=0,
            post_unload_reserved_bytes=0,
            measured_at_ns=time.monotonic_ns(),
        )
        prof_est_b = profile.recommended_load_bytes(safety_multiplier=1.25)
        rows.append(
            {
                "architecture": arch,
                "precision": prec,
                "batch_size": bs,
                "measured_peak_mib": bytes_to_mib(measured_peak_b),
                "static_estimate_mib": bytes_to_mib(static_b),
                "profile_estimate_mib": bytes_to_mib(prof_est_b),
                "static_error_mib": round(bytes_to_mib(static_b - measured_peak_b) or 0.0, 2),
                "profile_error_mib": round(bytes_to_mib(prof_est_b - measured_peak_b) or 0.0, 2),
                "static_vs_measured_ratio": round(static_b / max(1, measured_peak_b), 2),
                "profile_vs_measured_ratio": round(prof_est_b / max(1, measured_peak_b), 2),
                "static_baseline_const_mib": CONSERVATIVE_VRAM_ESTIMATES_MIB.get((arch, prec)),
                "admission_floor_checked_mib": estimate_required_memory_mib(
                    architecture=arch,
                    device_type="cuda",
                    precision=prec,
                    artifact_size_bytes=weight_bytes[arch],
                    max_batch_size=bs,
                    override_mib=1.0,
                ),
            }
        )
        print(
            f"  {arch:8s} {prec:4s} bs={bs:2d}: meas={bytes_to_mib(measured_peak_b):6.1f} "
            f"static={bytes_to_mib(static_b):7.1f} ({static_b / max(1, measured_peak_b):.2f}x) "
            f"prof={bytes_to_mib(prof_est_b):6.1f} "
            f"({prof_est_b / max(1, measured_peak_b):.2f}x) MiB"
        )
    return rows


async def _exp_d_synthetic_budget_batching() -> list[dict[str, Any]]:
    """Controlled simulated synthetic memory budgets demonstrating dynamic batch reductions."""
    print("\n=== EXP D: Memory-Aware Batching (Simulated Synthetic Memory Budgets) ===")
    spec = _make_spec("resnet18", PrecisionKind.FP32, max_bs=16, use_pretrained=False)
    raw = _make_input_bytes(1, 224, seed=42)
    rows: list[dict[str, Any]] = []
    # Simulated per-sample workspace cost = 30 MiB (linear model for deterministic budget sweeps).
    ws_per_sample_mib = 30.0
    for budget_mib in (64, 128, 256, 512):
        executed_bs: list[int] = []

        async def _sim_exec(
            batch_req: InferenceRequest,
            _sp: ModelSpec,
            _to: float | None,
            *,
            on_execution_complete: Any = None,
            _eb: list[int] = executed_bs,
        ) -> InferenceResponse:
            bs = int(batch_req.tensor.shape[0])
            _eb.append(bs)
            # Simulate realistic slight sub-linear batch execution time.
            await asyncio.sleep(0.002 + 0.0005 * bs)
            out = TensorPayload(
                name="logits",
                shape=(bs, 1000),
                dtype=TensorDType.FLOAT32,
                data=struct.pack(f"<{bs * 1000}f", *([0.1] * (bs * 1000))),
            )
            return InferenceResponse(
                request_id=batch_req.request_id,
                model=batch_req.model,
                backend="pytorch",
                device="cuda",
                precision=PrecisionKind.FP32,
                output=out,
                timing=InferenceTiming(admission_timestamp_ns=0, model_exec_ms=2.0 + 0.5 * bs),
            )

        def _budget(
            _k: Any,
            _s: ModelSpec,
            bs: int,
            _nb: int,
            _cap: int = budget_mib,
        ) -> tuple[bool, str]:
            need = ws_per_sample_mib * bs
            return (need <= _cap, f"need {need} MiB > synthetic budget {_cap} MiB")

        sched = DynamicBatchScheduler(
            BatchingConfig(
                enabled=True,
                max_batch_size=16,
                preferred_batch_sizes=(4, 8, 16),
                max_queue_delay_ms=10.0,
            ),
            _sim_exec,
            memory_budget_check=_budget,
        )
        sched.start()
        t0 = time.perf_counter()
        try:
            tasks = [
                asyncio.create_task(
                    sched.submit(
                        InferenceRequest(
                            request_id=f"sim-{budget_mib}-{i}",
                            model=spec.identity,
                            tensor=TensorPayload(
                                name="input",
                                shape=(1, 3, 224, 224),
                                dtype=TensorDType.FLOAT32,
                                data=raw,
                            ),
                        ),
                        spec,
                        timeout_s=5.0,
                    )
                )
                for i in range(64)
            ]
            await asyncio.gather(*tasks)
            elapsed_s = max(1e-6, time.perf_counter() - t0)
            m = sched.metrics()
            rows.append(
                {
                    "simulated_budget_mib": budget_mib,
                    "simulated_budget": True,
                    "requests_completed": 64,
                    "max_observed_batch": max(executed_bs),
                    "mean_effective_batch": round(sum(executed_bs) / len(executed_bs), 2),
                    "batch_reductions": m.memory_batch_reductions,
                    "throughput_rps": round(64 / elapsed_s, 2),
                    "latency_p50_ms": m.request_latency_ms_p50,
                    "latency_p99_ms": m.request_latency_ms_p99,
                }
            )
            print(
                f"  budget={budget_mib:3d} MiB (simulated): maxBS={max(executed_bs):2d} "
                f"avgBS={rows[-1]['mean_effective_batch']:4.2f} red={m.memory_batch_reductions:2d} "
                f"rps={rows[-1]['throughput_rps']:6.1f}"
            )
        finally:
            await sched.shutdown()
    return rows


def _exp_e_cycles() -> dict[str, list[dict[str, Any]]]:
    """20 controlled load/warmup/infer/unload cycles for tiny_conv and resnet18."""
    print("\n=== EXP E: 20 Load/Warmup/Infer/Unload Cycles ===")
    out: dict[str, list[dict[str, Any]]] = {}
    for arch, img_sz, num_cls in (("tiny_conv", 16, 10), ("resnet18", 224, 1000)):
        rt = RuntimeManager(memory_config=MemoryManagementConfig(enabled=True))
        rt.start()
        cyc_rows: list[dict[str, Any]] = []
        raw = _make_input_bytes(1, img_sz, seed=42)
        try:
            spec = _make_spec(arch, PrecisionKind.FP32, 4, img_size=img_sz, num_classes=num_cls)
            for i in range(20):
                rt.load_model(spec)
                rt.infer(
                    InferenceRequest(
                        request_id=f"cyc-{arch}-{i}",
                        model=spec.identity,
                        tensor=TensorPayload(
                            name="input",
                            shape=(1, 3, img_sz, img_sz),
                            dtype=TensorDType.FLOAT32,
                            data=raw,
                        ),
                    )
                )
                sn_in = rt.get_gpu_memory_snapshot(refresh=True)
                rt.unload_model(spec.identity)
                sn_out = rt.get_gpu_memory_snapshot(refresh=True)
                cyc_rows.append(
                    {
                        "cycle": i + 1,
                        "post_infer_alloc_mib": bytes_to_mib(sn_in.allocator_allocated_bytes),
                        "post_infer_reserved_mib": bytes_to_mib(sn_in.allocator_reserved_bytes),
                        "post_unload_alloc_mib": bytes_to_mib(sn_out.allocator_allocated_bytes),
                        "post_unload_reserved_mib": bytes_to_mib(sn_out.allocator_reserved_bytes),
                        "device_free_mib": bytes_to_mib(sn_out.device_free_bytes),
                    }
                )
            print(
                f"  {arch:8s}: cycle1 unload alloc={cyc_rows[0]['post_unload_alloc_mib']} "
                f"-> cycle20 unload alloc={cyc_rows[-1]['post_unload_alloc_mib']} MiB "
                f"(res {cyc_rows[0]['post_unload_reserved_mib']} -> "
                f"{cyc_rows[-1]['post_unload_reserved_mib']} MiB)"
            )
        finally:
            rt.shutdown()
        out[arch] = cyc_rows
    return out


async def _exp_f_simulated_oom() -> dict[str, Any]:
    """Deterministic simulated OOM recovery verification without exhausting physical GPU."""
    print("\n=== EXP F: Simulated OOM Recovery & Admission Check ===")
    ctrl = ResourceAdmissionController(
        memory_config=MemoryManagementConfig(
            enabled=True, gpu_headroom_bytes=512 * BYTES_PER_MIB, eviction_enabled=False
        )
    )
    rt = RuntimeManager(memory_config=MemoryManagementConfig(enabled=True))
    rt.start()
    try:
        spec = _make_spec("tiny_conv", PrecisionKind.FP32, 4, img_size=16, num_classes=10)
        rt.load_model(spec)
        snap = rt.get_gpu_memory_snapshot(refresh=True)
        # Simulated impossible load request (larger than total VRAM) rejected cleanly.
        dec, res = await ctrl.admit_with_snapshot(
            owner_id="sim-oom",
            snapshot=snap,
            required_bytes=(snap.device_total_bytes or 8192 * BYTES_PER_MIB) + 1024 * BYTES_PER_MIB,
            worker_generation=rt.worker_generation,
            require_telemetry=True,
        )
        # Existing tiny_conv stays healthy and serves accurate inference.
        raw = _make_input_bytes(1, 16, seed=42)
        resp = rt.infer(
            InferenceRequest(
                request_id="post-sim-oom-ok",
                model=spec.identity,
                tensor=TensorPayload(
                    name="input", shape=(1, 3, 16, 16), dtype=TensorDType.FLOAT32, data=raw
                ),
            )
        )
        health = rt.health_check()
        result = {
            "simulated": True,
            "impossible_request_admitted": dec.admitted,
            "reservation_created": res is not None,
            "rejection_reason": dec.reason,
            "existing_model_still_healthy": resp.output.shape == (1, 10),
            "worker_status_after": health.status,
            "worker_alive_after": health.worker_alive,
        }
        print(f"  {result}")
        return result
    finally:
        rt.shutdown()


async def _exp_g_overhead() -> list[dict[str, Any]]:
    """Compare ResNet-18 CUDA FP32 throughput/latency with memory_management disabled vs enabled."""
    print("\n=== EXP G: Memory Management Enabled vs Disabled Overhead ===")
    rows: list[dict[str, Any]] = []
    raw = _make_input_bytes(1, 224, seed=42)
    ref_out: np.ndarray[Any, Any] | None = None

    for enabled in (False, True):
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
            spec = _make_spec("resnet18", PrecisionKind.FP32, 32, use_pretrained=False)
            rt.load_model(spec)
            # Warmup
            for w in range(4):
                wresp = await rt.async_infer(
                    InferenceRequest(
                        request_id=f"w-{enabled}-{w}",
                        model=spec.identity,
                        tensor=TensorPayload(
                            name="input",
                            shape=(1, 3, 224, 224),
                            dtype=TensorDType.FLOAT32,
                            data=raw,
                        ),
                    )
                )
                if ref_out is None:
                    ref_out = np.frombuffer(wresp.output.data, dtype="<f4").copy()

            for c in (1, 8, 16):
                n_req = 64 if c == 1 else 128
                sem = asyncio.Semaphore(c)
                lats: list[float] = []
                utils: list[float] = []
                top1_ok = 0
                max_err = 0.0
                stop_ev = asyncio.Event()

                async def _poll(_ev: asyncio.Event = stop_ev, _u: list[float] = utils) -> None:
                    while not _ev.is_set():
                        u = _nvml_util()
                        if u is not None:
                            _u.append(u)
                        await asyncio.sleep(0.05)

                poller = asyncio.create_task(_poll())
                t0 = time.perf_counter()

                async def _one(
                    i: int,
                    _sem: asyncio.Semaphore = sem,
                    _lats: list[float] = lats,
                    _rt: RuntimeManager = rt,
                    _enabled: bool = enabled,
                    _c: int = c,
                    _spec: ModelSpec = spec,
                    _ref: np.ndarray[Any, Any] | None = ref_out,
                ) -> None:
                    nonlocal top1_ok, max_err
                    async with _sem:
                        s0 = time.perf_counter()
                        r = await _rt.async_infer(
                            InferenceRequest(
                                request_id=f"g-{_enabled}-{_c}-{i}",
                                model=_spec.identity,
                                tensor=TensorPayload(
                                    name="input",
                                    shape=(1, 3, 224, 224),
                                    dtype=TensorDType.FLOAT32,
                                    data=raw,
                                ),
                            )
                        )
                        _lats.append((time.perf_counter() - s0) * 1000.0)
                        arr = np.frombuffer(r.output.data, dtype="<f4")
                        if _ref is not None:
                            if int(np.argmax(arr)) == int(np.argmax(_ref)):
                                top1_ok += 1
                            max_err = max(max_err, float(np.max(np.abs(arr - _ref))))

                await asyncio.gather(*[_one(i) for i in range(n_req)])
                elapsed_s = max(1e-6, time.perf_counter() - t0)
                stop_ev.set()
                await poller

                row = {
                    "memory_management_enabled": enabled,
                    "concurrency": c,
                    "requests": n_req,
                    "throughput_rps": round(n_req / elapsed_s, 2),
                    "latency_p50_ms": _pct(lats, 50),
                    "latency_p95_ms": _pct(lats, 95),
                    "latency_p99_ms": _pct(lats, 99),
                    "gpu_util_mean_pct": _mean(utils) if utils else None,
                    "top1_agreement": round(top1_ok / n_req, 4),
                    "max_abs_logit_err": float(f"{max_err:.3e}"),
                }
                rows.append(row)
                print(
                    f"  enabled={enabled!s:5s} c={c:2d}: rps={row['throughput_rps']:6.2f} "
                    f"P50={row['latency_p50_ms']:5.2f}ms P99={row['latency_p99_ms']:6.2f}ms "
                    f"gpu%={row['gpu_util_mean_pct']} agree={row['top1_agreement']}"
                )
        finally:
            rt.shutdown()
    return rows


async def _run_all() -> dict[str, Any]:
    hw = asdict(collect_hardware_environment())
    exp_a = _exp_a_scaling()
    exp_b = _exp_b_residency()
    exp_c = _exp_c_estimation(exp_a)
    exp_d = await _exp_d_synthetic_budget_batching()
    exp_e = _exp_e_cycles()
    exp_f = await _exp_f_simulated_oom()
    exp_g = await _exp_g_overhead()
    return {
        "timestamp_utc": datetime.now(tz=UTC).isoformat(),
        "hardware": hw,
        "experiment_a_scaling": exp_a,
        "experiment_b_residency": exp_b,
        "experiment_c_estimation": exp_c,
        "experiment_d_synthetic_budget_batching": exp_d,
        "experiment_e_cycles": exp_e,
        "experiment_f_simulated_oom": exp_f,
        "experiment_g_overhead": exp_g,
    }


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    res = asyncio.run(_run_all())
    OUT_PATH.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 8 results to {OUT_PATH}")


if __name__ == "__main__":
    main()
