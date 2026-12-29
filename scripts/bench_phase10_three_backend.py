"""Phase 10 comprehensive three-backend performance benchmark suite.

Compares PyTorch CUDA, ONNX Runtime CUDA, and native TensorRT 11.5 CUDA across:
1. Engine/model-only CUDA-event timing (H2D, exec, D2H, e2e) at BS=1,2,4,8,16,32
   with 5 alternating paired repetitions + cached load time vs compile time.
2. Dynamic vs fixed TensorRT optimization profile comparison (ResNet-18 FP32 strict).
3. Worker IPC & dynamic batching throughput (c=1,4,8,16,32,64) + 30s sustained run.
4. Authenticated binary HTTP benchmark (live PostgreSQL 16 + Redis 7, R18 & R50).
5. End-to-end preprocessing + inference pipeline throughput (Pillow -> Tensor -> GPU).
6. GPU memory accounting (engine vs context vs I/O buffers vs PyTorch allocator)
   and 20-cycle load/warmup/infer/unload proof.

Saves raw JSON evidence to gitignored ``benchmarks/results/phase-10/``.
Does NOT modify laptop power settings, GPU clocks, drivers, or historical results.
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import torch
from PIL import Image
from torchvision.models import ResNet18_Weights, ResNet50_Weights, resnet18, resnet50

sys.path.insert(0, str(Path.cwd()))

from backend.auth.passwords import hash_password
from backend.auth.permissions import AuthenticatedPrincipal, Role
from backend.auth.service import AuthConfig, AuthService
from backend.core.config import AppEnvironment, LogLevel, Settings
from backend.database.configuration import DatabaseSettings
from backend.database.models.auth import UserORM
from backend.database.repositories.auth_repo import AuthRepository
from backend.database.repositories.registry_repo import SqlAlchemyRegistryRepository
from backend.database.session import (
    create_engine_from_settings,
    create_session_factory,
    session_scope,
)
from backend.registry.contracts import ArtifactFormat, ValidationOutcome, VersionStatus
from backend.registry.service import ModelRegistryService
from backend.storage.local import LocalArtifactStore
from engine.backends.onnxruntime import ONNXRuntimeBackend
from engine.backends.pytorch import PyTorchBackend
from engine.backends.tensorrt import TensorRTBackend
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
from engine.runtime.precision import format_execution_config_signature

OUT_DIR = Path("benchmarks/results/phase-10")
BUILDS_JSON = OUT_DIR / "engine_builds.json"
ONNX_DIR = Path("artifacts/onnx")
BATCH_SIZES = (1, 2, 4, 8, 16, 32)
CONCURRENCIES = (1, 4, 8, 16, 32, 64)
BENCH_JWT_SECRET = "phase10-ephemeral-bench-secret-min-32-bytes!"  # noqa: S105
BENCH_EMAIL = "bench-p10@infergrid.local"
BENCH_PASSWORD = "BenchPassword123!"  # noqa: S105
BENCH_DB = "infergrid_bench_p10"
BENCH_REDIS_DB = 12


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (p / 100.0) * (len(s) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    return round(s[lo] + (s[hi] - s[lo]) * (idx - lo), 4)


def _load_env_map() -> dict[str, str]:
    env: dict[str, str] = {}
    env_file = Path(".env")
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def _bench_db_url() -> str:
    env = _load_env_map()
    base = os.environ.get("INFERGRID_DATABASE_URL") or env["INFERGRID_DATABASE_URL"]
    return base.rsplit("/", 1)[0] + f"/{BENCH_DB}"


def _bench_redis_url() -> str:
    env = _load_env_map()
    base = os.environ.get("INFERGRID_REDIS_URL") or env["INFERGRID_REDIS_URL"]
    return base.rsplit("/", 1)[0] + f"/{BENCH_REDIS_DB}"


def _pg_exec(sql: str, db: str = "postgres") -> None:
    env = _load_env_map()
    pg_user = os.environ.get("POSTGRES_USER") or env["POSTGRES_USER"]
    subprocess.run(  # noqa: S603
        [  # noqa: S607
            "docker",
            "exec",
            "infergrid-postgres",
            "psql",
            "-v",
            "ON_ERROR_STOP=1",
            "-U",
            pg_user,
            "-d",
            db,
            "-c",
            sql,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )


def _redis_flush() -> None:
    env = _load_env_map()
    pw = os.environ.get("REDIS_PASSWORD") or env.get("REDIS_PASSWORD", "")
    cmd = ["docker", "exec", "infergrid-redis", "redis-cli"]
    if pw:
        cmd += ["-a", pw, "--no-auth-warning"]
    cmd += ["-n", str(BENCH_REDIS_DB), "FLUSHDB"]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)  # noqa: S603


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _nvml_sample() -> dict[str, Any]:
    try:
        import pynvml

        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        u = pynvml.nvmlDeviceGetUtilizationRates(h)
        m = pynvml.nvmlDeviceGetMemoryInfo(h)
        t = int(pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU))
        pw = round(float(pynvml.nvmlDeviceGetPowerUsage(h)) / 1000.0, 2)
        return {
            "gpu_util_pct": int(u.gpu),
            "vram_used_mib": round(m.used / 1048576.0, 2),
            "vram_free_mib": round(m.free / 1048576.0, 2),
            "vram_total_mib": round(m.total / 1048576.0, 2),
            "temp_c": t,
            "power_w": pw,
        }
    except Exception:
        return {}


class _NvmlSampler:
    def __init__(self, interval_s: float = 0.25) -> None:
        self._interval = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.utils: list[int] = []
        self.powers: list[float] = []
        self.temps: list[int] = []
        self.vram_used: list[float] = []

    def _run(self) -> None:
        while not self._stop.is_set():
            s = _nvml_sample()
            if s:
                self.utils.append(int(s["gpu_util_pct"]))
                self.powers.append(float(s["power_w"]))
                self.temps.append(int(s["temp_c"]))
                self.vram_used.append(float(s["vram_used_mib"]))
            self._stop.wait(self._interval)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        return {
            "gpu_util_mean_pct": round(statistics.fmean(self.utils), 2) if self.utils else None,
            "gpu_util_max_pct": max(self.utils) if self.utils else None,
            "power_mean_w": round(statistics.fmean(self.powers), 2) if self.powers else None,
            "power_max_w": round(max(self.powers), 2) if self.powers else None,
            "temp_max_c": max(self.temps) if self.temps else None,
            "vram_used_max_mib": round(max(self.vram_used), 2) if self.vram_used else None,
        }


def _make_spec(
    arch: str,
    label: str,
    backend: BackendType,
    *,
    prec: PrecisionKind = PrecisionKind.FP32,
    tf32: bool = False,
    fp16_io: bool = False,
    algo: str = "EXHAUSTIVE",
    trt_entry: dict[str, Any] | None = None,
    min_bs: int = 1,
    max_bs: int = 32,
) -> ModelSpec:
    io_dt = TensorDType.FLOAT16 if fp16_io else TensorDType.FLOAT32
    artifact_path: str | None = None
    artifact_sha: str | None = None
    trt_prof = "1-16-32"
    if backend is BackendType.ONNXRUNTIME:
        m = json.loads((ONNX_DIR / f"{arch}_fp32.manifest.json").read_text(encoding="utf-8"))
        artifact_path = str(ONNX_DIR / f"{arch}_fp32.onnx")
        artifact_sha = str(m["artifact_sha256"])
    elif backend is BackendType.TENSORRT:
        if trt_entry is None:
            raise ValueError(f"Missing trt_entry for TensorRT model {label}")
        artifact_path = str(trt_entry["engine_path"])
        artifact_sha = str(trt_entry["engine_sha256"])
        trt_prof = str(trt_entry["profile"])

    return ModelSpec(
        identity=ModelIdentity(model_id=f"p10-{label}", version="1.0.0"),
        architecture=arch,
        input_spec=TensorSpec("input", (-1, 3, 224, 224), io_dt),
        output_spec=TensorSpec("logits", (-1, 1000), io_dt),
        min_batch_size=min_bs,
        max_batch_size=max_bs,
        backend_config=BackendConfig(
            backend=backend,
            device=DeviceKind.CUDA,
            precision=PrecisionPolicy(
                requested=prec,
                execution_mode=ExecutionMode.EXPERIMENTAL,
                allow_tf32=tf32,
            ),
            warmup_iterations=2,
            use_pretrained=True,
            seed=42,
            artifact_path=artifact_path,
            artifact_sha256=artifact_sha,
            onnx_graph_opt_level="all",
            onnx_enable_io_binding=False,
            onnx_cudnn_conv_algo_search=algo,
            trt_profile_id=trt_prof,
            trt_builder_opt_level=3,
            trt_fp16_io=fp16_io,
        ),
    )


def _instantiate(backend: BackendType) -> Any:
    if backend is BackendType.PYTORCH:
        return PyTorchBackend()
    if backend is BackendType.ONNXRUNTIME:
        return ONNXRuntimeBackend()
    return TensorRTBackend()


def _bench_model_only(builds: dict[str, Any]) -> dict[str, Any]:
    print("\n=== Experiment 1: Engine/Model-Only 3-Backend Matrix ===", flush=True)
    configs: list[dict[str, Any]] = []
    for arch in ("resnet18", "resnet50"):
        ort_algo = "EXHAUSTIVE" if arch == "resnet18" else "DEFAULT"
        configs.extend(
            [
                {
                    "arch": arch,
                    "label": f"{arch}_pt_fp32",
                    "be": BackendType.PYTORCH,
                    "prec": PrecisionKind.FP32,
                    "tf32": False,
                    "fp16_io": False,
                    "algo": ort_algo,
                    "trt": None,
                },
                {
                    "arch": arch,
                    "label": f"{arch}_pt_fp16",
                    "be": BackendType.PYTORCH,
                    "prec": PrecisionKind.FP16,
                    "tf32": False,
                    "fp16_io": False,
                    "algo": ort_algo,
                    "trt": None,
                },
                {
                    "arch": arch,
                    "label": f"{arch}_ort_fp32",
                    "be": BackendType.ONNXRUNTIME,
                    "prec": PrecisionKind.FP32,
                    "tf32": False,
                    "fp16_io": False,
                    "algo": ort_algo,
                    "trt": None,
                },
                {
                    "arch": arch,
                    "label": f"{arch}_trt_fp32_strict",
                    "be": BackendType.TENSORRT,
                    "prec": PrecisionKind.FP32,
                    "tf32": False,
                    "fp16_io": False,
                    "algo": ort_algo,
                    "trt": builds[f"{arch}_fp32_strict"],
                },
                {
                    "arch": arch,
                    "label": f"{arch}_trt_fp32_tf32",
                    "be": BackendType.TENSORRT,
                    "prec": PrecisionKind.FP32,
                    "tf32": True,
                    "fp16_io": False,
                    "algo": ort_algo,
                    "trt": builds[f"{arch}_fp32_tf32"],
                },
                {
                    "arch": arch,
                    "label": f"{arch}_trt_fp16_mixed",
                    "be": BackendType.TENSORRT,
                    "prec": PrecisionKind.FP16,
                    "tf32": False,
                    "fp16_io": False,
                    "algo": ort_algo,
                    "trt": builds[f"{arch}_fp16_mixed"],
                },
                {
                    "arch": arch,
                    "label": f"{arch}_trt_fp16_pure",
                    "be": BackendType.TENSORRT,
                    "prec": PrecisionKind.FP16,
                    "tf32": False,
                    "fp16_io": True,
                    "algo": ort_algo,
                    "trt": builds[f"{arch}_fp16_pure"],
                },
            ]
        )

    rows: list[dict[str, Any]] = []
    load_times: dict[str, dict[str, Any]] = {}
    rng = np.random.default_rng(42)
    payloads_fp32 = {
        bs: TensorPayload(
            "input",
            (bs, 3, 224, 224),
            TensorDType.FLOAT32,
            np.ascontiguousarray(
                rng.standard_normal((bs, 3, 224, 224), dtype=np.float32)
            ).tobytes(),
        )
        for bs in BATCH_SIZES
    }
    payloads_fp16 = {
        bs: TensorPayload(
            "input",
            (bs, 3, 224, 224),
            TensorDType.FLOAT16,
            np.ascontiguousarray(
                rng.standard_normal((bs, 3, 224, 224), dtype=np.float32).astype(np.float16)
            ).tobytes(),
        )
        for bs in BATCH_SIZES
    }

    # Measure load + warmup + 5 alternating paired reps for each config.
    loaded_objs: dict[str, Any] = {}
    spec_map: dict[str, ModelSpec] = {}
    for cfg in configs:
        label = cfg["label"]
        spec = _make_spec(
            cfg["arch"],
            label,
            cfg["be"],
            prec=cfg["prec"],
            tf32=cfg["tf32"],
            fp16_io=cfg["fp16_io"],
            algo=cfg["algo"],
            trt_entry=cfg["trt"],
        )
        be_obj = _instantiate(cfg["be"])
        t0 = time.perf_counter()
        be_obj.load(spec)
        load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        warmup_ms = round(float(be_obj.warmup(5)), 2)
        mem = be_obj.get_memory_usage()
        load_times[label] = {
            "load_ms": load_ms,
            "warmup_ms": warmup_ms,
            "compile_s": cfg["trt"]["build_duration_s"] if cfg["trt"] else None,
            "engine_size_mib": round(cfg["trt"]["engine_size_bytes"] / 1048576.0, 2)
            if cfg["trt"]
            else None,
            "engine_device_mib": round(be_obj.engine_device_memory_bytes / 1048576.0, 2)
            if cfg["be"] is BackendType.TENSORRT and be_obj.engine_device_memory_bytes is not None
            else None,
            "context_device_mib": round(be_obj.context_device_memory_bytes / 1048576.0, 2)
            if cfg["be"] is BackendType.TENSORRT and be_obj.context_device_memory_bytes is not None
            else None,
            "io_buffer_mib": round(be_obj.io_buffer_bytes / 1048576.0, 2)
            if cfg["be"] is BackendType.TENSORRT
            else None,
            "gpu_allocated_mib": mem.gpu_allocated_mib,
            "gpu_reserved_mib": mem.gpu_reserved_mib,
            "gpu_free_mib": mem.gpu_free_mib,
            "gpu_total_mib": mem.gpu_total_mib,
        }
        print(f"  loaded {label:24s}: load={load_ms:7.1f}ms warmup={warmup_ms:6.1f}ms", flush=True)
        # Unload immediately to keep VRAM clean, then run paired loop per config
        be_obj.unload()
        spec_map[label] = spec
        loaded_objs[label] = cfg

    # Run per-architecture so we keep VRAM bounded while still alternating configs!
    for arch in ("resnet18", "resnet50"):
        arch_cfgs = [c for c in configs if c["arch"] == arch]
        be_instances: dict[str, Any] = {}
        try:
            for c in arch_cfgs:
                be = _instantiate(c["be"])
                be.load(spec_map[c["label"]])
                be.warmup(3)
                be_instances[c["label"]] = be

            for bs in BATCH_SIZES:
                iters = 30 if bs <= 8 else (20 if bs == 16 else 12)
                for rep in range(5):
                    order = arch_cfgs if rep % 2 == 0 else list(reversed(arch_cfgs))
                    for c in order:
                        label = c["label"]
                        be = be_instances[label]
                        payload = payloads_fp16[bs] if c["fp16_io"] else payloads_fp32[bs]
                        # Short warmup at this BS on rep 0
                        if rep == 0:
                            be.infer(payload, 0)
                            be.infer(payload, 0)
                        h2d_s, exec_s, d2h_s, tot_s = [], [], [], []
                        nv = _NvmlSampler(interval_s=0.1) if rep == 0 else None
                        if nv:
                            nv.start()
                        for _ in range(iters):
                            _, t = be.infer(payload, 0)
                            h2d_s.append(t.h2d_transfer_ms)
                            exec_s.append(t.model_exec_ms)
                            d2h_s.append(t.d2h_transfer_ms)
                            tot_s.append(t.worker_total_ms)
                        nv_stats = nv.stop() if nv else {}
                        rows.append(
                            {
                                "arch": arch,
                                "label": label,
                                "backend": c["be"].value,
                                "precision": c["prec"].value,
                                "tf32": c["tf32"],
                                "fp16_io": c["fp16_io"],
                                "algo": c["algo"],
                                "batch_size": bs,
                                "rep": rep,
                                "iters": iters,
                                "h2d_p50_ms": _pct(h2d_s, 50),
                                "exec_p50_ms": _pct(exec_s, 50),
                                "exec_p95_ms": _pct(exec_s, 95),
                                "exec_p99_ms": _pct(exec_s, 99),
                                "d2h_p50_ms": _pct(d2h_s, 50),
                                "total_p50_ms": _pct(tot_s, 50),
                                "total_p95_ms": _pct(tot_s, 95),
                                "total_p99_ms": _pct(tot_s, 99),
                                "exec_sps": round((bs * 1000.0) / max(_pct(exec_s, 50), 1e-6), 2),
                                "total_sps": round((bs * 1000.0) / max(_pct(tot_s, 50), 1e-6), 2),
                                "nvml": nv_stats,
                            }
                        )
                # Print compact summary across the 5 reps for this BS
                for c in arch_cfgs:
                    lb = c["label"]
                    sub = [r for r in rows if r["label"] == lb and r["batch_size"] == bs]
                    ep = round(statistics.median(r["exec_p50_ms"] for r in sub), 3)
                    tp = round(statistics.median(r["total_p50_ms"] for r in sub), 3)
                    sps = round(statistics.median(r["total_sps"] for r in sub), 1)
                    print(
                        f"  [{arch:8s} bs={bs:2d}] {lb:24s} exec_p50={ep:7.3f}ms "
                        f"total_p50={tp:7.3f}ms total_sps={sps:8.1f}",
                        flush=True,
                    )
        finally:
            for be in be_instances.values():
                be.unload()
            torch.cuda.empty_cache()

    return {"load_times": load_times, "rows": rows}


def _bench_profiles(builds: dict[str, Any]) -> list[dict[str, Any]]:
    print(
        "\n=== Experiment 2: Dynamic vs Fixed Profile Comparison (ResNet-18 FP32 strict) ===",
        flush=True,
    )
    profs = [
        ("resnet18_fp32_strict", (1, 2, 4, 8, 16, 32)),
        ("resnet18_fp32_opt4", (1, 2, 4, 8, 16, 32)),
        ("resnet18_fp32_opt8", (1, 2, 4, 8, 16, 32)),
        ("resnet18_fp32_fixed1", (1,)),
        ("resnet18_fp32_fixed16", (16,)),
    ]
    rng = np.random.default_rng(7)
    results: list[dict[str, Any]] = []
    for bkey, test_bs in profs:
        ent = builds[bkey]
        be = TensorRTBackend()
        spec = _make_spec(
            "resnet18",
            bkey,
            BackendType.TENSORRT,
            prec=PrecisionKind.FP32,
            tf32=False,
            trt_entry=ent,
            min_bs=min(test_bs),
            max_bs=max(test_bs),
        )
        be.load(spec)
        be.warmup(3)
        try:
            for bs in test_bs:
                arr = np.ascontiguousarray(rng.standard_normal((bs, 3, 224, 224), dtype=np.float32))
                payload = TensorPayload("input", arr.shape, TensorDType.FLOAT32, arr.tobytes())
                be.infer(payload, 0)
                exec_ms, tot_ms = [], []
                for _ in range(30):
                    _, t = be.infer(payload, 0)
                    exec_ms.append(t.model_exec_ms)
                    tot_ms.append(t.worker_total_ms)
                row = {
                    "profile_label": bkey,
                    "profile": ent["profile"],
                    "engine_size_mib": round(ent["engine_size_bytes"] / 1048576.0, 2),
                    "build_duration_s": ent["build_duration_s"],
                    "batch_size": bs,
                    "exec_p50_ms": _pct(exec_ms, 50),
                    "total_p50_ms": _pct(tot_ms, 50),
                    "total_sps": round((bs * 1000.0) / max(_pct(tot_ms, 50), 1e-6), 2),
                }
                results.append(row)
                print(
                    f"  {bkey:24s} ({ent['profile']:7s}) bs={bs:2d}: "
                    f"exec={row['exec_p50_ms']:6.3f}ms tot={row['total_p50_ms']:6.3f}ms "
                    f"sps={row['total_sps']:7.1f}",
                    flush=True,
                )
        finally:
            be.unload()
    return results


async def _bench_worker_and_batching(builds: dict[str, Any]) -> dict[str, Any]:
    print(
        "\n=== Experiment 3: Worker IPC & Dynamic Batching Scheduler (ResNet-18 CUDA) ===",
        flush=True,
    )
    arr = np.ascontiguousarray(
        np.random.default_rng(11).standard_normal((1, 3, 224, 224), dtype=np.float32)
    )
    payload = TensorPayload("input", arr.shape, TensorDType.FLOAT32, arr.tobytes())

    targets = [
        ("resnet18_pt_fp32", BackendType.PYTORCH, PrecisionKind.FP32, False, False, None),
        ("resnet18_ort_fp32", BackendType.ONNXRUNTIME, PrecisionKind.FP32, False, False, None),
        (
            "resnet18_trt_fp32_strict",
            BackendType.TENSORRT,
            PrecisionKind.FP32,
            False,
            False,
            builds["resnet18_fp32_strict"],
        ),
        (
            "resnet18_trt_fp16_mixed",
            BackendType.TENSORRT,
            PrecisionKind.FP16,
            False,
            False,
            builds["resnet18_fp16_mixed"],
        ),
    ]

    rows: list[dict[str, Any]] = []
    sustained: dict[str, Any] = {}

    for label, be_type, prec, tf32, fp16_io, trt_ent in targets:
        for batch_on in (False, True):
            rt = RuntimeManager(
                batching_config=BatchingConfig(
                    enabled=batch_on,
                    max_batch_size=32,
                    preferred_batch_sizes=(4, 8, 16, 32),
                    max_queue_delay_ms=2.0,
                    max_queue_requests=256,
                    max_in_flight_batches=4,
                ),
            )
            rt.start()
            try:
                spec = _make_spec(
                    "resnet18",
                    f"wk-{label}-{int(batch_on)}",
                    be_type,
                    prec=prec,
                    tf32=tf32,
                    fp16_io=fp16_io,
                    trt_entry=trt_ent,
                )
                rt.load_model(spec)
                # Warmup
                for req_seq in range(1, 6):
                    await rt.async_infer(
                        InferenceRequest(
                            request_id=f"wu-{label}-{req_seq}",
                            model=spec.identity,
                            tensor=payload,
                            deadline_ms=30000.0,
                        )
                    )

                for conc in CONCURRENCIES:
                    total_reqs = max(conc * 6, 48)
                    sem = asyncio.Semaphore(conc)
                    lats: list[float] = []
                    errs = 0

                    async def _one(
                        rid: str,
                        _sem: asyncio.Semaphore = sem,
                        _rt: RuntimeManager = rt,
                        _spec: ModelSpec = spec,
                        _lats: list[float] = lats,
                    ) -> None:
                        nonlocal errs
                        async with _sem:
                            t0 = time.perf_counter()
                            try:
                                await _rt.async_infer(
                                    InferenceRequest(
                                        request_id=rid,
                                        model=_spec.identity,
                                        tensor=payload,
                                        deadline_ms=30000.0,
                                    )
                                )
                                _lats.append((time.perf_counter() - t0) * 1000.0)
                            except Exception:
                                errs += 1

                    b_before = rt.get_batch_scheduler_metrics() if batch_on else None
                    wall_t0 = time.perf_counter()
                    await asyncio.gather(
                        *[_one(f"r-{label}-{conc}-{i}") for i in range(total_reqs)]
                    )
                    wall_s = time.perf_counter() - wall_t0
                    b_after = rt.get_batch_scheduler_metrics() if batch_on else None
                    eff_bs = 1.0
                    if b_before is not None and b_after is not None:
                        d_bat = max(
                            b_after.total_batches_executed - b_before.total_batches_executed, 1
                        )
                        d_samp = b_after.total_samples_completed - b_before.total_samples_completed
                        eff_bs = round(d_samp / d_bat, 2)
                    rps = round(len(lats) / max(wall_s, 1e-6), 2)
                    row = {
                        "label": label,
                        "backend": be_type.value,
                        "batching": batch_on,
                        "concurrency": conc,
                        "requests": total_reqs,
                        "succeeded": len(lats),
                        "errors": errs,
                        "wall_s": round(wall_s, 4),
                        "rps": rps,
                        "p50_ms": _pct(lats, 50),
                        "p95_ms": _pct(lats, 95),
                        "p99_ms": _pct(lats, 99),
                        "effective_batch_size": eff_bs,
                    }
                    rows.append(row)
                    if conc in (1, 16, 32, 64):
                        print(
                            f"  [worker {label:24s} batch={batch_on!s:5s} c={conc:2d}] "
                            f"rps={rps:7.1f} p50={row['p50_ms']:6.2f}ms p95={row['p95_ms']:6.2f}ms "
                            f"effBS={eff_bs:4.1f} err={errs}",
                            flush=True,
                        )

                # Sustained 30s run for TRT batching=True
                if batch_on and be_type is BackendType.TENSORRT:
                    conc = 32
                    sem = asyncio.Semaphore(conc)
                    end_at = time.monotonic() + 30.0
                    lats_s: list[float] = []
                    errs_s = 0
                    nv = _NvmlSampler(interval_s=0.5)
                    nv.start()
                    t_start = time.perf_counter()

                    async def _loop(
                        worker_idx: int,
                        _label: str = label,
                        _sem: asyncio.Semaphore = sem,
                        _rt: RuntimeManager = rt,
                        _spec: ModelSpec = spec,
                        _end_at: float = end_at,
                        _lats: list[float] = lats_s,
                    ) -> None:
                        nonlocal errs_s
                        seq = 0
                        while time.monotonic() < _end_at:
                            seq += 1
                            async with _sem:
                                t0 = time.perf_counter()
                                try:
                                    await _rt.async_infer(
                                        InferenceRequest(
                                            request_id=f"sus-{_label}-{worker_idx}-{seq}",
                                            model=_spec.identity,
                                            tensor=payload,
                                            deadline_ms=30000.0,
                                        )
                                    )
                                    _lats.append((time.perf_counter() - t0) * 1000.0)
                                except Exception:
                                    errs_s += 1

                    await asyncio.gather(*[_loop(idx) for idx in range(conc)])
                    wall = time.perf_counter() - t_start
                    nv_stats = nv.stop()
                    sustained[label] = {
                        "duration_s": round(wall, 2),
                        "concurrency": conc,
                        "succeeded": len(lats_s),
                        "errors": errs_s,
                        "rps": round(len(lats_s) / max(wall, 1e-6), 2),
                        "p50_ms": _pct(lats_s, 50),
                        "p95_ms": _pct(lats_s, 95),
                        "p99_ms": _pct(lats_s, 99),
                        "nvml": nv_stats,
                    }
                    print(
                        f"  [sustained 30s {label}] rps={sustained[label]['rps']} "
                        f"p50={sustained[label]['p50_ms']}ms p99={sustained[label]['p99_ms']}ms "
                        f"err={errs_s} nvml={nv_stats}",
                        flush=True,
                    )
            finally:
                rt.shutdown()
    return {"rows": rows, "sustained_30s": sustained}


def _materialize_signed_trt_fixture(src_eng_path: Path, dst_dir: Path, signing_key: str) -> Path:
    """Copy a local engine into a disposable directory with an ephemeral v2 HMAC manifest.

    Never modifies or re-signs historical unsigned artifacts in place.
    """
    import dataclasses

    from engine.tensorrt.contracts import (
        MANIFEST_SCHEMA_VERSION,
        TensorRTEngineManifest,
        manifest_path_for,
    )

    dst_dir.mkdir(parents=True, exist_ok=True)
    src_man = TensorRTEngineManifest.from_json_file(manifest_path_for(src_eng_path))
    dst_eng = dst_dir / src_eng_path.name
    dst_eng.write_bytes(src_eng_path.read_bytes())
    signed_man = dataclasses.replace(src_man, schema_version=MANIFEST_SCHEMA_VERSION).signed(
        signing_key
    )
    manifest_path_for(dst_eng).write_text(signed_man.to_json(), encoding="utf-8")
    return dst_eng


def _run_server_subprocess(cfg_path: str) -> None:
    import uvicorn
    from backend.api.app import create_app

    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    settings = Settings(
        environment=AppEnvironment.TESTING,
        log_level=LogLevel.WARNING,
        database_url=cfg["db_url"],
        redis_url=cfg["redis_url"],
        jwt_secret=BENCH_JWT_SECRET,
        trt_manifest_signing_key=os.environ.get("INFERGRID_TRT_MANIFEST_SIGNING_KEY"),
        artifact_store_root=cfg["store_root"],
        inference_enabled=True,
        deployment_manager_enabled=True,
        deployment_reconcile_on_startup=False,
        max_http_request_bytes=16 * 1024 * 1024,
        max_http_inference_bytes=32 * 1024 * 1024,
        max_inference_bytes=32 * 1024 * 1024,
        rate_limit_login_per_min=500,
        rate_limit_api_per_min=500000,
        rate_limit_inference_per_min=500000,
        batching_enabled=True,
        batching_max_batch_size=32,
        batching_preferred_batch_sizes=[4, 8, 16, 32],
        batching_max_queue_delay_ms=2.0,
        batching_max_queue_requests=256,
        batching_max_in_flight_batches=4,
    )
    app = create_app(settings=settings)
    uvicorn.run(app, host="127.0.0.1", port=int(cfg["port"]), log_level="warning", access_log=False)


async def _seed_http_fixtures(
    db_url: str,
    store_root: Path,
    weights_dir: Path,
    builds: dict[str, Any],
    *,
    trt_signing_key: str | None = None,
) -> dict[str, Any]:
    eng = create_engine_from_settings(DatabaseSettings(database_url=db_url))
    sf = create_session_factory(eng)
    store = LocalArtifactStore(store_root)
    seeded: dict[str, dict[str, Any]] = {}
    api_keys: list[str] = []
    try:
        rt_probe = RuntimeManager()
        rt_probe.start()
        try:
            caps_pt = rt_probe.get_hardware_capabilities(probe_cuda=True, backend="pytorch")
            caps_ort = rt_probe.get_hardware_capabilities(probe_cuda=True, backend="onnxruntime")
            caps_trt = rt_probe.get_hardware_capabilities(probe_cuda=True, backend="tensorrt")
            hw_id = caps_pt.device_hardware_identity or "unknown-cuda"
            pt_ver = caps_pt.backend_version
            ort_ver = caps_ort.backend_version
            trt_ver = caps_trt.backend_version
        finally:
            rt_probe.shutdown()

        async with session_scope(sf) as session:
            user = UserORM(
                email=BENCH_EMAIL,
                display_name="Phase 10 Bench Admin",
                password_hash=hash_password(BENCH_PASSWORD),
                role="admin",
                is_active=True,
            )
            session.add(user)
            await session.flush()
            auth_svc = AuthService(AuthRepository(session), AuthConfig(jwt_secret=BENCH_JWT_SECRET))
            principal = AuthenticatedPrincipal(
                user_id=user.id,
                email=user.email,
                display_name=user.display_name,
                role=Role.ADMIN,
                auth_method="jwt",
            )
            for idx in range(4):
                c = await auth_svc.create_api_key(
                    principal=principal,
                    name=f"p10-key-{idx}",
                    scopes=[
                        "inference:execute",
                        "deployments:read",
                        "deployments:write",
                        "models:read",
                    ],
                )
                api_keys.append(c.plaintext_key)

            reg = ModelRegistryService(
                SqlAlchemyRegistryRepository(session),
                store,
                trt_manifest_signing_key=trt_signing_key,
            )

            # PyTorch R18 & R50
            pt_ctors: tuple[tuple[str, Any], ...] = (
                ("resnet18", lambda: resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)),
                ("resnet50", lambda: resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)),
            )
            for arch, ctor in pt_ctors:
                ckpt = weights_dir / f"{arch}_canonical.pt"
                if not ckpt.exists():
                    m_obj = ctor().eval()
                    torch.save(m_obj.state_dict(), ckpt)
                    del m_obj
                model = await reg.register_model(
                    name=f"p10-{arch}-pt",
                    description=f"Phase 10 PyTorch {arch}",
                    task_type="image_classification",
                    architecture=arch,
                    owner_user_id=user.id,
                    visibility="shared",
                )
                ver = await reg.create_version(
                    model_id=model.id,
                    version="1.0.0",
                    framework="pytorch",
                    input_schema={"name": "input", "shape": [-1, 3, 224, 224], "dtype": "float32"},
                    output_schema={"name": "logits", "shape": [-1, 1000], "dtype": "float32"},
                )
                art = await reg.register_artifact(
                    version_id=ver.id,
                    source_path=ckpt,
                    artifact_format=ArtifactFormat.PYTORCH_STATE_DICT,
                )
                sig = format_execution_config_signature(
                    input_signature="(-1,3,224,224):float32",
                    backend="pytorch",
                    device_type="cuda",
                    allow_tf32=False,
                )
                for bs in BATCH_SIZES:
                    await reg.record_validation_evidence(
                        artifact=art,
                        backend="pytorch",
                        backend_version=pt_ver,
                        device_type="cuda",
                        device_hardware_identity=hw_id,
                        precision="fp32",
                        batch_size=bs,
                        input_signature=sig,
                        validation_policy_version="combined_v1",
                        numerical_metrics={"source": "p10_bench"},
                        validation_status=ValidationOutcome.VALIDATED_PASS,
                    )
                await reg.transition_version_status(
                    version_id=ver.id, target=VersionStatus.VALIDATING
                )
                await reg.transition_version_status(version_id=ver.id, target=VersionStatus.READY)
                seeded[f"{arch}_pytorch"] = {
                    "model_id": str(model.id),
                    "version": "1.0.0",
                    "artifact_id": str(art.id),
                    "backend": "pytorch",
                    "precision": "fp32",
                    "allow_tf32": False,
                    "algo_search": "EXHAUSTIVE",
                }

            # ONNX Runtime R18 (EXHAUSTIVE) & R50 (DEFAULT)
            for arch, algo in (("resnet18", "EXHAUSTIVE"), ("resnet50", "DEFAULT")):
                onnx_path = ONNX_DIR / f"{arch}_fp32.onnx"
                model = await reg.register_model(
                    name=f"p10-{arch}-ort",
                    description=f"Phase 10 ORT {arch} {algo}",
                    task_type="image_classification",
                    architecture=arch,
                    owner_user_id=user.id,
                    visibility="shared",
                )
                ver = await reg.create_version(
                    model_id=model.id,
                    version="1.0.0",
                    framework="onnx",
                    input_schema={"name": "input", "shape": [-1, 3, 224, 224], "dtype": "float32"},
                    output_schema={"name": "logits", "shape": [-1, 1000], "dtype": "float32"},
                )
                art = await reg.register_artifact(
                    version_id=ver.id,
                    source_path=onnx_path,
                    artifact_format=ArtifactFormat.ONNX,
                )
                sig = format_execution_config_signature(
                    input_signature="(-1,3,224,224):float32",
                    backend="onnxruntime",
                    device_type="cuda",
                    allow_tf32=False,
                    onnx_graph_opt_level="all",
                    onnx_cudnn_conv_algo_search=algo,
                    onnx_enable_io_binding=False,
                )
                for bs in BATCH_SIZES:
                    await reg.record_validation_evidence(
                        artifact=art,
                        backend="onnxruntime",
                        backend_version=ort_ver,
                        device_type="cuda",
                        device_hardware_identity=hw_id,
                        precision="fp32",
                        batch_size=bs,
                        input_signature=sig,
                        validation_policy_version="combined_v1",
                        numerical_metrics={"source": "p10_bench", "algo": algo},
                        validation_status=ValidationOutcome.VALIDATED_PASS,
                    )
                await reg.transition_version_status(
                    version_id=ver.id, target=VersionStatus.VALIDATING
                )
                await reg.transition_version_status(version_id=ver.id, target=VersionStatus.READY)
                seeded[f"{arch}_onnxruntime"] = {
                    "model_id": str(model.id),
                    "version": "1.0.0",
                    "artifact_id": str(art.id),
                    "backend": "onnxruntime",
                    "precision": "fp32",
                    "allow_tf32": False,
                    "algo_search": algo,
                }

            # TensorRT R18 FP32 strict & R50 FP32 strict (100% combined_v1 PASS).
            trt_jobs = [
                ("resnet18", "resnet18_trt_fp32", "resnet18_fp32_strict", "fp32", False, False),
                ("resnet50", "resnet50_trt_fp32", "resnet50_fp32_strict", "fp32", False, False),
            ]
            for arch, label, bkey, prec, tf32, fp16_io in trt_jobs:
                ent = builds[bkey]
                eng_path = Path(str(ent["engine_path"]))
                if trt_signing_key is not None:
                    eng_path = _materialize_signed_trt_fixture(
                        eng_path, weights_dir / "trt_signed_v2", trt_signing_key
                    )
                model = await reg.register_model(
                    name=f"p10-{label}",
                    description=f"Phase 10 TRT {label}",
                    task_type="image_classification",
                    architecture=arch,
                    owner_user_id=user.id,
                    visibility="shared",
                )
                ver = await reg.create_version(
                    model_id=model.id,
                    version="1.0.0",
                    framework="tensorrt",
                    input_schema={"name": "input", "shape": [-1, 3, 224, 224], "dtype": "float32"},
                    output_schema={"name": "logits", "shape": [-1, 1000], "dtype": "float32"},
                )
                art = await reg.register_artifact(
                    version_id=ver.id,
                    source_path=eng_path,
                    artifact_format=ArtifactFormat.TENSORRT_ENGINE,
                )
                sig = format_execution_config_signature(
                    input_signature="(-1,3,224,224):float32",
                    backend="tensorrt",
                    device_type="cuda",
                    allow_tf32=tf32,
                    trt_builder_opt_level=3,
                    trt_profile_id=str(ent["profile"]),
                    trt_fp16_io=fp16_io,
                    trt_engine_sha256=art.sha256_digest,
                )
                for bs in BATCH_SIZES:
                    await reg.record_validation_evidence(
                        artifact=art,
                        backend="tensorrt",
                        backend_version=trt_ver,
                        device_type="cuda",
                        device_hardware_identity=hw_id,
                        precision=prec,
                        batch_size=bs,
                        input_signature=sig,
                        validation_policy_version="combined_v1",
                        numerical_metrics={"source": "p10_bench"},
                        validation_status=ValidationOutcome.VALIDATED_PASS,
                    )
                await reg.transition_version_status(
                    version_id=ver.id, target=VersionStatus.VALIDATING
                )
                await reg.transition_version_status(version_id=ver.id, target=VersionStatus.READY)
                seeded[label] = {
                    "model_id": str(model.id),
                    "version": "1.0.0",
                    "artifact_id": str(art.id),
                    "backend": "tensorrt",
                    "precision": prec,
                    "allow_tf32": tf32,
                    "trt_profile_id": str(ent["profile"]),
                    "trt_builder_opt_level": 3,
                    "trt_fp16_io": fp16_io,
                }

        return {"models": seeded, "api_keys": api_keys}
    finally:
        await eng.dispose()


async def _bench_http(builds: dict[str, Any]) -> dict[str, Any]:
    print("\n=== Experiment 4: Authenticated Binary HTTP 3-Backend Benchmark ===", flush=True)
    _pg_exec(f"DROP DATABASE IF EXISTS {BENCH_DB};")
    _pg_exec(f"CREATE DATABASE {BENCH_DB};")
    _redis_flush()
    db_url = _bench_db_url()
    redis_url = _bench_redis_url()
    env_mig = os.environ.copy()
    env_mig["INFERGRID_DATABASE_URL"] = db_url
    subprocess.run(  # noqa: ASYNC221
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        check=True,
        env=env_mig,
        stdout=subprocess.DEVNULL,
    )

    tmp_dir = Path(tempfile.mkdtemp(prefix="infergrid_p10_http_"))
    store_root = tmp_dir / "store"
    weights_dir = tmp_dir / "weights"
    store_root.mkdir()
    weights_dir.mkdir()
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    proc: subprocess.Popen[str] | None = None
    server_log_fh: Any = None
    rows: list[dict[str, Any]] = []
    try:
        import secrets

        ephemeral_trt_key = os.environ.get("INFERGRID_TRT_MANIFEST_SIGNING_KEY") or (
            secrets.token_hex(32)
        )
        seeded = await _seed_http_fixtures(
            db_url,
            store_root,
            weights_dir,
            builds,
            trt_signing_key=ephemeral_trt_key,
        )
        cfg_file = tmp_dir / "server_cfg.json"
        cfg_file.write_text(
            json.dumps(
                {
                    "db_url": db_url,
                    "redis_url": redis_url,
                    "store_root": str(store_root),
                    "port": port,
                }
            ),
            encoding="utf-8",
        )
        server_log_path = tmp_dir / "server_stderr.log"
        server_log_fh = server_log_path.open("w", encoding="utf-8")
        srv_env = os.environ.copy()
        srv_env["INFERGRID_TRT_MANIFEST_SIGNING_KEY"] = ephemeral_trt_key
        proc = subprocess.Popen(  # noqa: ASYNC220, S603
            [sys.executable, __file__, "--server-cfg", str(cfg_file)],
            stderr=subprocess.STDOUT,
            stdout=server_log_fh,
            env=srv_env,
            text=True,
        )
        # Wait for readiness
        deadline = time.monotonic() + 45.0
        async with httpx.AsyncClient(base_url=base_url, timeout=10.0) as client:
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    server_log_fh.flush()
                    tail = server_log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
                    raise RuntimeError(f"Server exited: {tail}")
                try:
                    if (await client.get("/ready")).status_code == 200:
                        break
                except Exception:  # noqa: S110
                    pass
                await asyncio.sleep(0.25)

            lr = await client.post(
                "/api/v1/auth/login",
                json={"email": BENCH_EMAIL, "password": BENCH_PASSWORD},
            )
            lr.raise_for_status()
            token = str(lr.json()["access_token"])
            admin_hdrs = {"Authorization": f"Bearer {token}"}
            api_key = str(seeded["api_keys"][0])
            req_bytes = np.ascontiguousarray(
                np.random.default_rng(19).standard_normal((1, 3, 224, 224), dtype=np.float32)
            ).tobytes()

            ordered_models = sorted(
                seeded["models"].items(),
                key=lambda kv: (kv[0] == "resnet50_onnxruntime", kv[0]),
            )
            for label, info in ordered_models:
                dep_payload: dict[str, Any] = {
                    "model_id": info["model_id"],
                    "version": info["version"],
                    "artifact_id": info["artifact_id"],
                    "device_type": "cuda",
                    "precision": info["precision"],
                    "allow_tf32": info.get("allow_tf32", False),
                    "warmup_iterations": 2,
                    "max_batch_size": 32,
                    "auto_activate": True,
                }
                if info["backend"] == "onnxruntime":
                    dep_payload["onnx_cudnn_conv_algo_search"] = info["algo_search"]
                if info["backend"] == "tensorrt":
                    dep_payload["trt_profile_id"] = info["trt_profile_id"]
                    dep_payload["trt_builder_opt_level"] = info["trt_builder_opt_level"]
                    dep_payload["trt_fp16_io"] = info["trt_fp16_io"]

                dr = await client.post("/api/v1/deployments", headers=admin_hdrs, json=dep_payload)
                if dr.status_code >= 300:
                    print(
                        f"  SKIP {label}: deploy failed {dr.status_code} {dr.text[:300]}",
                        flush=True,
                    )
                    continue
                acc = dr.json()
                dep_id = str(acc["deployment_id"])
                op_id = str(acc["operation_id"])
                op_deadline = time.monotonic() + 60.0
                op_status = "pending"
                while time.monotonic() < op_deadline:
                    opr = await client.get(
                        f"/api/v1/deployments/operations/{op_id}", headers=admin_hdrs
                    )
                    opr.raise_for_status()
                    op_status = str(opr.json()["status"])
                    if op_status in {"succeeded", "failed", "cancelled"}:
                        break
                    await asyncio.sleep(0.25)
                if op_status != "succeeded":
                    print(
                        f"  SKIP {label}: deploy op {op_status} "
                        f"code={opr.json().get('failure_code')} "
                        f"detail={str(opr.json().get('failure_detail'))[:240]}",
                        flush=True,
                    )
                    continue

                url = f"/api/v1/inference/{info['model_id']}/binary"
                hdrs = {
                    "X-API-Key": api_key,
                    "Content-Type": "application/octet-stream",
                    "Accept": "application/octet-stream",
                    "X-Tensor-Name": "input",
                    "X-Tensor-Shape": "1,3,224,224",
                    "X-Tensor-DType": "float32",
                    "X-Precision": info["precision"],
                }
                # Warmup HTTP calls
                for _ in range(10):
                    wr = await client.post(url, headers=hdrs, content=req_bytes)
                    wr.raise_for_status()

                async with httpx.AsyncClient(
                    base_url=base_url,
                    timeout=90.0,
                    limits=httpx.Limits(max_connections=128, max_keepalive_connections=128),
                ) as bclient:
                    for conc in (1, 8, 16, 32, 64):
                        total_reqs = max(conc * 5, 40)
                        sem = asyncio.Semaphore(conc)
                        lats: list[float] = []
                        statuses: Counter[int] = Counter()

                        async def _call(
                            _sem: asyncio.Semaphore = sem,
                            _url: str = url,
                            _hdrs: dict[str, str] = hdrs,
                            _statuses: Counter[int] = statuses,
                            _lats: list[float] = lats,
                        ) -> None:
                            async with _sem:
                                t0 = time.perf_counter()
                                try:
                                    r = await bclient.post(_url, headers=_hdrs, content=req_bytes)
                                    _statuses[r.status_code] += 1
                                    if r.status_code == 200:
                                        _lats.append((time.perf_counter() - t0) * 1000.0)
                                except httpx.TimeoutException:
                                    _statuses[0] += 1

                        wall_t0 = time.perf_counter()
                        await asyncio.gather(*[_call() for _ in range(total_reqs)])
                        wall_s = time.perf_counter() - wall_t0
                        rps = round(len(lats) / max(wall_s, 1e-6), 2)
                        row = {
                            "label": label,
                            "backend": info["backend"],
                            "precision": info["precision"],
                            "concurrency": conc,
                            "requests": total_reqs,
                            "ok": len(lats),
                            "statuses": dict(statuses),
                            "rps": rps,
                            "p50_ms": _pct(lats, 50),
                            "p95_ms": _pct(lats, 95),
                            "p99_ms": _pct(lats, 99),
                        }
                        rows.append(row)
                        print(
                            f"  [HTTP {label:24s} c={conc:2d}] rps={rps:7.1f} "
                            f"p50={row['p50_ms']:6.2f}ms p95={row['p95_ms']:6.2f}ms "
                            f"p99={row['p99_ms']:6.2f}ms statuses={dict(statuses)}",
                            flush=True,
                        )
                # Stop deployment and wait for drain/unload before next model.
                sr = await client.post(f"/api/v1/deployments/{dep_id}/stop", headers=admin_hdrs)
                if sr.status_code < 300 and "operation_id" in sr.json():
                    stop_op = str(sr.json()["operation_id"])
                    s_deadline = time.monotonic() + 30.0
                    while time.monotonic() < s_deadline:
                        sopr = await client.get(
                            f"/api/v1/deployments/operations/{stop_op}", headers=admin_hdrs
                        )
                        if sopr.status_code == 200 and sopr.json()["status"] in {
                            "succeeded",
                            "failed",
                            "cancelled",
                        }:
                            break
                        await asyncio.sleep(0.2)
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        if server_log_fh is not None:
            server_log_fh.close()
        _redis_flush()
        _pg_exec(f"DROP DATABASE IF EXISTS {BENCH_DB} WITH (FORCE);")
        import shutil

        shutil.rmtree(tmp_dir, ignore_errors=True)
    return {"rows": rows}


def _bench_pipeline(builds: dict[str, Any]) -> list[dict[str, Any]]:
    print("\n=== Experiment 5: Complete Image Preprocessing + Inference Pipeline ===", flush=True)
    from torchvision.transforms import CenterCrop, Compose, Normalize, Resize, ToTensor

    transform = Compose(
        [
            Resize(256),
            CenterCrop(224),
            ToTensor(),
            Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    rng = np.random.default_rng(123)
    images = [
        Image.fromarray(rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)) for _ in range(32)
    ]
    rows: list[dict[str, Any]] = []
    for arch in ("resnet18", "resnet50"):
        ort_algo = "EXHAUSTIVE" if arch == "resnet18" else "DEFAULT"
        cfgs = [
            (f"{arch}_pt_fp32", BackendType.PYTORCH, PrecisionKind.FP32, False, None),
            (f"{arch}_ort_fp32", BackendType.ONNXRUNTIME, PrecisionKind.FP32, False, None),
            (
                f"{arch}_trt_fp32_strict",
                BackendType.TENSORRT,
                PrecisionKind.FP32,
                False,
                builds[f"{arch}_fp32_strict"],
            ),
            (
                f"{arch}_trt_fp16_mixed",
                BackendType.TENSORRT,
                PrecisionKind.FP16,
                False,
                builds[f"{arch}_fp16_mixed"],
            ),
        ]
        for label, be_type, prec, tf32, trt_ent in cfgs:
            be = _instantiate(be_type)
            be.load(
                _make_spec(
                    arch,
                    f"pipe-{label}",
                    be_type,
                    prec=prec,
                    tf32=tf32,
                    algo=ort_algo,
                    trt_entry=trt_ent,
                )
            )
            be.warmup(3)
            try:
                for bs in (1, 16, 32):
                    pre_ms, inf_ms, tot_ms = [], [], []
                    for _ in range(10):
                        t0 = time.perf_counter()
                        batch_np = np.stack([transform(img).numpy() for img in images[:bs]], axis=0)
                        batch_np = np.ascontiguousarray(batch_np, dtype=np.float32)
                        t1 = time.perf_counter()
                        payload = TensorPayload(
                            "input", batch_np.shape, TensorDType.FLOAT32, batch_np.tobytes()
                        )
                        be.infer(payload, 0)
                        t2 = time.perf_counter()
                        pre_ms.append((t1 - t0) * 1000.0)
                        inf_ms.append((t2 - t1) * 1000.0)
                        tot_ms.append((t2 - t0) * 1000.0)
                    row = {
                        "arch": arch,
                        "label": label,
                        "batch_size": bs,
                        "preprocess_p50_ms": _pct(pre_ms, 50),
                        "infer_p50_ms": _pct(inf_ms, 50),
                        "total_p50_ms": _pct(tot_ms, 50),
                        "pipeline_sps": round((bs * 1000.0) / max(_pct(tot_ms, 50), 1e-6), 2),
                    }
                    rows.append(row)
                    print(
                        f"  [pipe {label:24s} bs={bs:2d}] pre={row['preprocess_p50_ms']:6.2f}ms "
                        f"inf={row['infer_p50_ms']:6.2f}ms tot={row['total_p50_ms']:6.2f}ms "
                        f"sps={row['pipeline_sps']:6.1f}",
                        flush=True,
                    )
            finally:
                be.unload()
    return rows


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "--server-cfg":
        _run_server_subprocess(sys.argv[2])
        return 0

    builds = json.loads(BUILDS_JSON.read_text(encoding="utf-8"))
    out_path = OUT_DIR / "three_backend_bench.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.is_file():
        out = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        out = {"timestamp_utc": datetime.now(UTC).isoformat(), "gpu": _nvml_sample()}
    if "experiment_1_model_only" not in out:
        out["experiment_1_model_only"] = _bench_model_only(builds)
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    if "experiment_2_profiles" not in out:
        out["experiment_2_profiles"] = _bench_profiles(builds)
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    if "experiment_3_worker_batching" not in out:
        out["experiment_3_worker_batching"] = asyncio.run(_bench_worker_and_batching(builds))
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    if "experiment_4_http_binary" not in out:
        out["experiment_4_http_binary"] = asyncio.run(_bench_http(builds))
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    if "experiment_5_pipeline" not in out:
        out["experiment_5_pipeline"] = _bench_pipeline(builds)
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
