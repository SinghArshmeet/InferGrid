"""Phase 9.5 reproducible authenticated HTTP & DB performance benchmark suite.

Measures end-to-end ``POST /api/v1/inference/{model_id}/binary`` against live
PostgreSQL 16, Redis 7, isolated GPU worker, and dynamic batching scheduler.
Supports both baseline and optimized modes with identical inputs, warmup,
alternating paired repetitions, closed-loop & open-loop (coordinated-omission-
resistant) offered load, single-key vs multi-key vs JWT auth comparisons,
connection pool sweeps, and sustained >=30s stability runs.
"""

from __future__ import annotations

import argparse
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
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import torch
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
from benchmarks.hardware import collect_hardware_environment
from engine.runtime.manager import RuntimeManager
from torchvision.models import ResNet18_Weights, ResNet50_Weights, resnet18, resnet50

ONNX_DIR = Path("artifacts/onnx")
BENCH_JWT_SECRET = "phase95-ephemeral-bench-secret-min-32-bytes!"  # noqa: S105
BENCH_EMAIL = "bench-p95@infergrid.local"
BENCH_PASSWORD = "BenchPassword123!"  # noqa: S105
BENCH_DB = "infergrid_bench_p95"
BENCH_REDIS_DB = 12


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


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (p / 100.0) * (len(s) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    return round(s[lo] + (s[hi] - s[lo]) * (idx - lo), 4)


def _nvml_sample() -> dict[str, float | int | None]:
    try:
        import pynvml

        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        u = pynvml.nvmlDeviceGetUtilizationRates(h)
        m = pynvml.nvmlDeviceGetMemoryInfo(h)
        t = int(pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU))
        pw = round(float(pynvml.nvmlDeviceGetPowerUsage(h)) / 1000.0, 2)
        return {
            "gpu_util_pct": float(u.gpu),
            "vram_used_mib": round(float(m.used) / 1048576.0, 2),
            "vram_free_mib": round(float(m.free) / 1048576.0, 2),
            "vram_total_mib": round(float(m.total) / 1048576.0, 2),
            "temp_c": t,
            "power_w": pw,
        }
    except Exception:
        return {
            "gpu_util_pct": None,
            "vram_used_mib": None,
            "vram_free_mib": None,
            "vram_total_mib": None,
            "temp_c": None,
            "power_w": None,
        }


class _SystemMonitor:
    """Lightweight background sampler for server CPU%, RSS, GPU util%, and VRAM."""

    def __init__(self, pid: int, interval_s: float = 0.2) -> None:
        self._pid = pid
        self._interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._gpu_utils: list[float] = []
        self._vram_used: list[float] = []
        self._rss_mib: list[float] = []
        self._cpu_pct: list[float] = []
        self._prev_ticks: tuple[int, float] | None = None

    def _read_proc(self) -> tuple[float | None, float | None]:
        try:
            stat = Path(f"/proc/{self._pid}/stat").read_text(encoding="utf-8").split()
            utime, stime = int(stat[13]), int(stat[14])
            rss_pages = int(stat[23])
            rss_mib = (rss_pages * os.sysconf("SC_PAGE_SIZE")) / (1024 * 1024)
            now = time.monotonic()
            cpu_pct: float | None = None
            total_ticks = utime + stime
            if self._prev_ticks is not None:
                prev_t, prev_ts = self._prev_ticks
                dt = now - prev_ts
                if dt > 0:
                    hz = os.sysconf("SC_CLK_TCK")
                    cpu_pct = ((total_ticks - prev_t) / hz / dt) * 100.0
            self._prev_ticks = (total_ticks, now)
            return cpu_pct, rss_mib
        except Exception:
            return None, None

    def _loop(self) -> None:
        while not self._stop.is_set():
            g = _nvml_sample()
            if g["gpu_util_pct"] is not None:
                self._gpu_utils.append(float(g["gpu_util_pct"]))
            if g["vram_used_mib"] is not None:
                self._vram_used.append(float(g["vram_used_mib"]))
            cpu_pct, rss = self._read_proc()
            if cpu_pct is not None:
                self._cpu_pct.append(cpu_pct)
            if rss is not None:
                self._rss_mib.append(rss)
            self._stop.wait(self._interval_s)

    def start(self) -> None:
        self._read_proc()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        return {
            "gpu_util_mean_pct": round(statistics.fmean(self._gpu_utils), 2)
            if self._gpu_utils
            else None,
            "gpu_util_max_pct": round(max(self._gpu_utils), 2) if self._gpu_utils else None,
            "vram_used_max_mib": round(max(self._vram_used), 2) if self._vram_used else None,
            "server_cpu_mean_pct": round(statistics.fmean(self._cpu_pct), 2)
            if self._cpu_pct
            else None,
            "server_rss_max_mib": round(max(self._rss_mib), 2) if self._rss_mib else None,
        }


def _run_server_subprocess(cfg_path: str) -> None:
    """Isolated Uvicorn server subprocess with bench-only profiler snapshot routes."""
    import uvicorn
    from backend.api.app import create_app
    from fastapi.responses import JSONResponse

    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    # Pool tuning flows via INFERGRID_DB_* env vars already set by parent launcher.
    settings_kwargs: dict[str, Any] = {
        "environment": AppEnvironment.TESTING,
        "log_level": LogLevel.WARNING,
        "database_url": cfg["db_url"],
        "redis_url": cfg["redis_url"],
        "jwt_secret": BENCH_JWT_SECRET,
        "artifact_store_root": cfg["store_root"],
        "inference_enabled": True,
        "deployment_manager_enabled": True,
        "deployment_reconcile_on_startup": False,
        "max_http_request_bytes": 16 * 1024 * 1024,
        "max_http_inference_bytes": 32 * 1024 * 1024,
        "max_inference_bytes": 32 * 1024 * 1024,
        "rate_limit_login_per_min": 500,
        "rate_limit_api_per_min": 500000,
        "rate_limit_inference_per_min": 500000,
        "batching_enabled": bool(cfg["batching_enabled"]),
        "batching_max_batch_size": 32,
        "batching_preferred_batch_sizes": [4, 8, 16, 32],
        "batching_max_queue_delay_ms": float(cfg["delay_ms"]),
        "batching_max_queue_requests": 256,
        "batching_max_in_flight_batches": 4,
        "request_profiling_enabled": bool(cfg.get("profiling_enabled", True)),
    }
    # Optional optimization flags (only passed when supported by current codebase).
    for opt_k, opt_v in cfg.get("extra_settings", {}).items():
        if opt_k in Settings.model_fields:
            settings_kwargs[opt_k] = opt_v
    settings = Settings(**settings_kwargs)
    app = create_app(settings=settings)

    @app.post("/_bench/reset")
    async def _reset() -> JSONResponse:
        diag = getattr(app.state, "db_pool_diagnostics", None)
        if diag is not None:
            diag.reset()
        prof = getattr(app.state, "request_profiler", None)
        if prof is not None:
            prof.reset()
        lag = getattr(app.state, "event_loop_lag_monitor", None)
        if lag is not None:
            lag.reset()
        return JSONResponse({"ok": True})

    @app.get("/_bench/stats")
    async def _stats() -> JSONResponse:
        diag = getattr(app.state, "db_pool_diagnostics", None)
        prof = getattr(app.state, "request_profiler", None)
        lag = getattr(app.state, "event_loop_lag_monitor", None)
        meta_cache = getattr(app.state, "inference_metadata_cache", None)
        return JSONResponse(
            {
                "pool": diag.snapshot() if diag is not None else {},
                "profiler": prof.snapshot(path_contains="/inference/") if prof is not None else {},
                "event_loop_lag": lag.snapshot() if lag is not None else {},
                "metadata_cache": meta_cache.metrics() if meta_cache is not None else None,
            }
        )

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=int(cfg["port"]),
        log_level="warning",
        access_log=False,
    )


async def _seed_fixtures(
    db_url: str,
    store_root: Path,
    weights_dir: Path,
) -> dict[str, Any]:
    eng = create_engine_from_settings(DatabaseSettings(database_url=db_url))
    sf = create_session_factory(eng)
    store = LocalArtifactStore(store_root)
    seeded_models: dict[str, dict[str, Any]] = {}
    api_keys: list[str] = []
    try:
        rt_probe = RuntimeManager()
        rt_probe.start()
        try:
            caps_pt = rt_probe.get_hardware_capabilities(probe_cuda=True, backend="pytorch")
            caps_ort = rt_probe.get_hardware_capabilities(probe_cuda=True, backend="onnxruntime")
            hw_id = caps_pt.device_hardware_identity or "unknown-cuda"
            pt_ver = caps_pt.backend_version
            ort_ver = caps_ort.backend_version
        finally:
            rt_probe.shutdown()

        async with session_scope(sf) as session:
            user = UserORM(
                email=BENCH_EMAIL,
                display_name="Phase 9.5 Bench Admin",
                password_hash=hash_password(BENCH_PASSWORD),
                role="admin",
                is_active=True,
            )
            session.add(user)
            await session.flush()

            auth_svc = AuthService(
                AuthRepository(session),
                AuthConfig(jwt_secret=BENCH_JWT_SECRET),
            )
            principal = AuthenticatedPrincipal(
                user_id=user.id,
                email=user.email,
                display_name=user.display_name,
                role=Role.ADMIN,
                auth_method="jwt",
            )
            for idx in range(8):
                created = await auth_svc.create_api_key(
                    principal=principal,
                    name=f"bench-key-{idx}",
                    scopes=[
                        "inference:execute",
                        "deployments:read",
                        "deployments:write",
                        "models:read",
                    ],
                )
                api_keys.append(created.plaintext_key)

            reg = ModelRegistryService(SqlAlchemyRegistryRepository(session), store)

            # 1) PyTorch models (R18 + R50)
            for arch, ctor in (
                ("resnet18", lambda: resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)),
                ("resnet50", lambda: resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)),
            ):
                ckpt = weights_dir / f"{arch}_canonical.pt"
                if not ckpt.exists():
                    m_obj = ctor().eval()
                    torch.save(m_obj.state_dict(), ckpt)
                    del m_obj
                model = await reg.register_model(
                    name=f"p95-{arch}-pt",
                    description=f"Phase 9.5 PyTorch {arch}",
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
                for bs in (1, 2, 4, 8, 16, 32):
                    await reg.record_validation_evidence(
                        artifact=art,
                        backend="pytorch",
                        backend_version=pt_ver,
                        device_type="cuda",
                        device_hardware_identity=hw_id,
                        precision="fp32",
                        batch_size=bs,
                        input_signature="(-1,3,224,224):float32",
                        validation_policy_version="combined_v1",
                        numerical_metrics={"source": "p95_bench"},
                        validation_status=ValidationOutcome.VALIDATED_PASS,
                    )
                await reg.transition_version_status(
                    version_id=ver.id, target=VersionStatus.VALIDATING
                )
                await reg.transition_version_status(version_id=ver.id, target=VersionStatus.READY)
                seeded_models[f"{arch}_pytorch"] = {
                    "model_id": str(model.id),
                    "version": "1.0.0",
                    "artifact_id": str(art.id),
                    "artifact_sha256": art.sha256_digest,
                    "algo_search": "EXHAUSTIVE",
                }

            # 2) ORT models: R18 (EXHAUSTIVE) + R50 (DEFAULT — validated in Phase 9.1!)
            for arch, label, algo, passing_bs in (
                ("resnet18", "resnet18_onnxruntime", "EXHAUSTIVE", (1, 2, 4, 8, 16, 32)),
                ("resnet50", "resnet50_onnxruntime_default", "DEFAULT", (1, 2, 4, 8, 16, 32)),
            ):
                onnx_path = ONNX_DIR / f"{arch}_fp32.onnx"
                if not onnx_path.exists():
                    continue
                model = await reg.register_model(
                    name=f"p95-{arch}-ort-{algo.lower()}",
                    description=f"Phase 9.5 ORT {arch} {algo}",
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
                sig = f"(-1,3,224,224):float32|tf32=0|opt=all|algo={algo}|iobind=0"
                for bs in passing_bs:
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
                        numerical_metrics={"source": "p95_bench", "algo_search": algo},
                        validation_status=ValidationOutcome.VALIDATED_PASS,
                    )
                await reg.transition_version_status(
                    version_id=ver.id, target=VersionStatus.VALIDATING
                )
                await reg.transition_version_status(version_id=ver.id, target=VersionStatus.READY)
                seeded_models[label] = {
                    "model_id": str(model.id),
                    "version": "1.0.0",
                    "artifact_id": str(art.id),
                    "artifact_sha256": art.sha256_digest,
                    "algo_search": algo,
                }

        return {
            "models": seeded_models,
            "api_keys": api_keys,
            "hw_id": hw_id,
            "pt_version": pt_ver,
            "ort_version": ort_ver,
        }
    finally:
        await eng.dispose()


async def _wait_server(
    base_url: str,
    proc: subprocess.Popen[str] | None = None,
    timeout_s: float = 45.0,
) -> None:
    deadline = time.monotonic() + timeout_s
    async with httpx.AsyncClient(base_url=base_url, timeout=5.0) as client:
        while time.monotonic() < deadline:
            if proc is not None and proc.poll() is not None:
                err = proc.stderr.read() if proc.stderr is not None else ""
                raise RuntimeError(f"Server exited early (rc={proc.returncode}):\n{err[-3000:]}")
            try:
                r = await client.get("/ready")
                if r.status_code == 200:
                    return
            except Exception:  # noqa: S110
                pass
            await asyncio.sleep(0.25)
    raise RuntimeError(f"Server at {base_url} failed to become ready within {timeout_s}s.")


async def _login(client: httpx.AsyncClient) -> str:
    r = await client.post(
        "/api/v1/auth/login",
        json={"email": BENCH_EMAIL, "password": BENCH_PASSWORD},
    )
    r.raise_for_status()
    return str(r.json()["access_token"])


async def _deploy_model(
    client: httpx.AsyncClient,
    jwt_token: str,
    info: dict[str, Any],
) -> str:
    r = await client.post(
        "/api/v1/deployments",
        headers={"Authorization": f"Bearer {jwt_token}"},
        json={
            "model_id": info["model_id"],
            "version": info["version"],
            "artifact_id": info["artifact_id"],
            "device_type": "cuda",
            "precision": "fp32",
            "max_batch_size": 32,
            "warmup_iterations": 2,
            "auto_activate": True,
            "validation_batch_size": 1,
        },
    )
    r.raise_for_status()
    op_id = r.json()["operation_id"]
    dep_id = str(r.json()["deployment_id"])
    deadline = time.monotonic() + 180.0
    while time.monotonic() < deadline:
        st = await client.get(
            f"/api/v1/deployments/operations/{op_id}",
            headers={"Authorization": f"Bearer {jwt_token}"},
        )
        st.raise_for_status()
        status_val = st.json()["status"]
        if status_val == "succeeded":
            return dep_id
        if status_val in {"failed", "cancelled"}:
            raise RuntimeError(f"Deploy failed: {st.json()}")
        await asyncio.sleep(0.25)
    raise RuntimeError(f"Deploy timed out for {info['model_id']}")


async def _stop_deployment(client: httpx.AsyncClient, jwt_token: str, dep_id: str) -> None:
    r = await client.post(
        f"/api/v1/deployments/{dep_id}/stop",
        headers={"Authorization": f"Bearer {jwt_token}"},
        json={"drain_timeout_s": 10.0},
    )
    if r.status_code not in {200, 202}:
        return
    op_id = r.json()["operation_id"]
    deadline = time.monotonic() + 60.0
    while time.monotonic() < deadline:
        st = await client.get(
            f"/api/v1/deployments/operations/{op_id}",
            headers={"Authorization": f"Bearer {jwt_token}"},
        )
        if st.status_code == 200 and st.json()["status"] in {"succeeded", "failed", "cancelled"}:
            return
        await asyncio.sleep(0.2)


async def _run_closed_loop(
    client: httpx.AsyncClient,
    *,
    server_pid: int,
    model_id: str,
    raw_bytes: bytes,
    auth_headers_pool: list[dict[str, str]],
    concurrency: int,
    total_requests: int,
    warmup_requests: int,
) -> dict[str, Any]:
    base_hdr = {
        "Content-Type": "application/octet-stream",
        "Accept": "application/octet-stream",
        "X-Tensor-Shape": "1,3,224,224",
        "X-Tensor-DType": "float32",
        "X-Tensor-Byte-Order": "little",
    }

    limits = httpx.Limits(max_connections=300, max_keepalive_connections=200)
    # Optional multi-client dispatch avoids single-client httpx loop contention on 602 KB POSTs.
    num_clients = 4
    clients = [
        httpx.AsyncClient(base_url=str(client.base_url), timeout=60.0, limits=limits)
        for _ in range(num_clients)
    ]

    async def _one(idx: int) -> tuple[bool, int, float, int]:
        hdr = {**base_hdr, **auth_headers_pool[idx % len(auth_headers_pool)]}
        t0 = time.perf_counter()
        try:
            resp = await clients[idx % num_clients].post(
                f"/api/v1/inference/{model_id}/binary",
                content=raw_bytes,
                headers=hdr,
            )
            ms = (time.perf_counter() - t0) * 1000.0
            bs = int(resp.headers.get("x-batch-size", "0") or 0)
            return resp.status_code == 200, resp.status_code, ms, bs
        except Exception:
            ms = (time.perf_counter() - t0) * 1000.0
            return False, 0, ms, 0

    try:
        # Separate warmup phase
        if warmup_requests > 0:
            sem_w = asyncio.Semaphore(min(concurrency, warmup_requests))

            async def _w(i: int) -> None:
                async with sem_w:
                    await _one(i)

            await asyncio.gather(*(_w(i) for i in range(warmup_requests)))

        await client.post("/_bench/reset")
        mon = _SystemMonitor(server_pid)
        mon.start()

        sem = asyncio.Semaphore(concurrency)
        lats: list[float] = []
        batch_sizes: list[int] = []
        status_counts: Counter[int] = Counter()
        ok = 0

        t_start = time.perf_counter()

        async def _worker(i: int) -> None:
            nonlocal ok
            async with sem:
                is_ok, code, ms, bs = await _one(i)
                lats.append(ms)
                status_counts[code] += 1
                if is_ok:
                    ok += 1
                    if bs > 0:
                        batch_sizes.append(bs)

        await asyncio.gather(*(_worker(i) for i in range(total_requests)))
        elapsed_s = time.perf_counter() - t_start
        sys_stats = mon.stop()
    finally:
        for cl in clients:
            await cl.aclose()
    srv = (await client.get("/_bench/stats")).json()

    err = sum(v for k, v in status_counts.items() if k not in {200, 429, 503})
    rej = status_counts.get(429, 0) + status_counts.get(503, 0)
    bs_hist = Counter(batch_sizes)
    return {
        "mode": "closed_loop",
        "concurrency": concurrency,
        "total_requests": total_requests,
        "ok": ok,
        "errors": err,
        "rejections": rej,
        "status_counts": {str(k): v for k, v in sorted(status_counts.items())},
        "elapsed_s": round(elapsed_s, 4),
        "rps": round(ok / elapsed_s, 3) if elapsed_s > 0 else 0.0,
        "goodput_rps": round(ok / elapsed_s, 3) if elapsed_s > 0 else 0.0,
        "total_attempted_rps": round(total_requests / elapsed_s, 3) if elapsed_s > 0 else 0.0,
        "p50_ms": _pct(lats, 50.0),
        "p95_ms": _pct(lats, 95.0),
        "p99_ms": _pct(lats, 99.0),
        "mean_ms": round(statistics.fmean(lats), 4) if lats else 0.0,
        "max_ms": round(max(lats), 4) if lats else 0.0,
        "avg_bs": round(statistics.fmean(batch_sizes), 3) if batch_sizes else 0.0,
        "bs_histogram": {str(k): v for k, v in sorted(bs_hist.items())},
        "system": sys_stats,
        "server": srv,
    }


async def _run_open_loop(
    client: httpx.AsyncClient,
    *,
    server_pid: int,
    model_id: str,
    raw_bytes: bytes,
    auth_headers_pool: list[dict[str, str]],
    offered_rps: float,
    duration_s: float,
    max_in_flight: int = 256,
) -> dict[str, Any]:
    """Open-loop fixed-schedule launcher avoiding coordinated omission."""
    base_hdr = {
        "Content-Type": "application/octet-stream",
        "Accept": "application/octet-stream",
        "X-Tensor-Shape": "1,3,224,224",
        "X-Tensor-DType": "float32",
        "X-Tensor-Byte-Order": "little",
    }
    await client.post("/_bench/reset")
    mon = _SystemMonitor(server_pid)
    mon.start()

    lats_ok: list[float] = []
    batch_sizes: list[int] = []
    status_counts: Counter[int] = Counter()
    dropped = 0
    in_flight = 0
    tasks: list[asyncio.Task[None]] = []
    total_target = int(offered_rps * duration_s)
    interval_s = 1.0 / offered_rps
    t0 = time.perf_counter()

    async def _send(idx: int, scheduled_ts: float) -> None:
        nonlocal in_flight
        in_flight += 1
        hdr = {**base_hdr, **auth_headers_pool[idx % len(auth_headers_pool)]}
        try:
            resp = await client.post(
                f"/api/v1/inference/{model_id}/binary",
                content=raw_bytes,
                headers=hdr,
            )
            # Latency measured from scheduled launch time (eliminates coordinated omission).
            ms = (time.perf_counter() - scheduled_ts) * 1000.0
            status_counts[resp.status_code] += 1
            if resp.status_code == 200:
                lats_ok.append(ms)
                bs = int(resp.headers.get("x-batch-size", "0") or 0)
                if bs > 0:
                    batch_sizes.append(bs)
        except Exception:
            status_counts[0] += 1
        finally:
            in_flight -= 1

    for i in range(total_target):
        sched = t0 + i * interval_s
        wait = sched - time.perf_counter()
        if wait > 0:
            await asyncio.sleep(wait)
        if in_flight >= max_in_flight:
            dropped += 1
            continue
        tasks.append(asyncio.create_task(_send(i, sched)))

    if tasks:
        await asyncio.gather(*tasks)
    elapsed_s = time.perf_counter() - t0
    sys_stats = mon.stop()
    srv = (await client.get("/_bench/stats")).json()

    ok = status_counts.get(200, 0)
    err = sum(v for k, v in status_counts.items() if k not in {200, 429, 503})
    rej = status_counts.get(429, 0) + status_counts.get(503, 0)
    return {
        "mode": "open_loop",
        "offered_rps": offered_rps,
        "duration_s": duration_s,
        "elapsed_s": round(elapsed_s, 4),
        "scheduled": total_target,
        "dropped_client_cap": dropped,
        "ok": ok,
        "errors": err,
        "rejections": rej,
        "status_counts": {str(k): v for k, v in sorted(status_counts.items())},
        "goodput_rps": round(ok / elapsed_s, 3) if elapsed_s > 0 else 0.0,
        "p50_ms": _pct(lats_ok, 50.0),
        "p95_ms": _pct(lats_ok, 95.0),
        "p99_ms": _pct(lats_ok, 99.0),
        "max_ms": round(max(lats_ok), 4) if lats_ok else 0.0,
        "avg_bs": round(statistics.fmean(batch_sizes), 3) if batch_sizes else 0.0,
        "system": sys_stats,
        "server": srv,
    }


async def _run_sustained(
    client: httpx.AsyncClient,
    *,
    server_pid: int,
    model_id: str,
    raw_bytes: bytes,
    auth_headers_pool: list[dict[str, str]],
    concurrency: int,
    duration_s: float,
) -> dict[str, Any]:
    base_hdr = {
        "Content-Type": "application/octet-stream",
        "Accept": "application/octet-stream",
        "X-Tensor-Shape": "1,3,224,224",
        "X-Tensor-DType": "float32",
        "X-Tensor-Byte-Order": "little",
    }
    await client.post("/_bench/reset")
    mon = _SystemMonitor(server_pid)
    mon.start()

    lats: list[float] = []
    batch_sizes: list[int] = []
    status_counts: Counter[int] = Counter()
    idx_box = [0]
    t0 = time.perf_counter()
    deadline = t0 + duration_s

    async def _loop() -> None:
        while time.perf_counter() < deadline:
            i = idx_box[0]
            idx_box[0] += 1
            hdr = {**base_hdr, **auth_headers_pool[i % len(auth_headers_pool)]}
            ts = time.perf_counter()
            try:
                resp = await client.post(
                    f"/api/v1/inference/{model_id}/binary",
                    content=raw_bytes,
                    headers=hdr,
                )
                ms = (time.perf_counter() - ts) * 1000.0
                status_counts[resp.status_code] += 1
                if resp.status_code == 200:
                    lats.append(ms)
                    bs = int(resp.headers.get("x-batch-size", "0") or 0)
                    if bs > 0:
                        batch_sizes.append(bs)
            except Exception:
                status_counts[0] += 1

    await asyncio.gather(*(_loop() for _ in range(concurrency)))
    elapsed_s = time.perf_counter() - t0
    sys_stats = mon.stop()
    srv = (await client.get("/_bench/stats")).json()
    ok = status_counts.get(200, 0)
    err = sum(v for k, v in status_counts.items() if k not in {200, 429, 503})
    rej = status_counts.get(429, 0) + status_counts.get(503, 0)
    return {
        "mode": "sustained",
        "concurrency": concurrency,
        "duration_s": duration_s,
        "elapsed_s": round(elapsed_s, 4),
        "total_requests": sum(status_counts.values()),
        "ok": ok,
        "errors": err,
        "rejections": rej,
        "status_counts": {str(k): v for k, v in sorted(status_counts.items())},
        "goodput_rps": round(ok / elapsed_s, 3) if elapsed_s > 0 else 0.0,
        "p50_ms": _pct(lats, 50.0),
        "p95_ms": _pct(lats, 95.0),
        "p99_ms": _pct(lats, 99.0),
        "max_ms": round(max(lats), 4) if lats else 0.0,
        "avg_bs": round(statistics.fmean(batch_sizes), 3) if batch_sizes else 0.0,
        "system": sys_stats,
        "server": srv,
    }


def _launch_server(
    *,
    db_url: str,
    redis_url: str,
    store_root: Path,
    pool_size: int,
    max_overflow: int,
    pool_timeout_s: float = 30.0,
    delay_ms: float = 2.0,
    batching_enabled: bool = True,
    extra_settings: dict[str, Any] | None = None,
) -> tuple[subprocess.Popen[str], str, Path]:
    port = _free_port()
    cfg_path = store_root.parent / f"srv_{port}.json"
    cfg_path.write_text(
        json.dumps(
            {
                "db_url": db_url,
                "redis_url": redis_url,
                "store_root": str(store_root),
                "port": port,
                "delay_ms": delay_ms,
                "batching_enabled": batching_enabled,
                "profiling_enabled": True,
                "extra_settings": extra_settings or {},
            }
        ),
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["INFERGRID_DB_POOL_SIZE"] = str(pool_size)
    env["INFERGRID_DB_MAX_OVERFLOW"] = str(max_overflow)
    env["INFERGRID_DB_POOL_TIMEOUT_S"] = str(pool_timeout_s)
    if extra_settings and "db_pool_pre_ping" in extra_settings:
        env["INFERGRID_DB_POOL_PRE_PING"] = (
            "true" if extra_settings["db_pool_pre_ping"] else "false"
        )
    log_file = store_root.parent / f"srv_{port}.log"
    log_fh = open(log_file, "w", encoding="utf-8")  # noqa: SIM115
    proc = subprocess.Popen(  # noqa: S603
        [sys.executable, __file__, "--serve-config", str(cfg_path)],
        env=env,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        text=True,
    )
    proc._ig_log_path = str(log_file)
    proc._ig_log_fh = log_fh
    return proc, f"http://127.0.0.1:{port}", cfg_path


def _stop_server(proc: subprocess.Popen[str], cfg_path: Path) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)
    log_fh = getattr(proc, "_ig_log_fh", None)
    if log_fh is not None:
        log_fh.close()
    log_path_str = getattr(proc, "_ig_log_path", None)
    if log_path_str:
        lp = Path(log_path_str)
        if lp.exists():
            txt = lp.read_text(encoding="utf-8")
            if txt.strip():
                print(f"[SERVER LOG]\n{txt[-3000:]}", flush=True)
            lp.unlink(missing_ok=True)
    cfg_path.unlink(missing_ok=True)


async def _bench_suite(
    *,
    label: str,
    models: dict[str, dict[str, Any]],
    api_keys: list[str],
    db_url: str,
    redis_url: str,
    store_root: Path,
    concurrencies: tuple[int, ...],
    reps: int,
    include_auth_compare: bool,
    include_open_loop: bool,
    open_loop_rates: tuple[float, ...],
    sustained_s: float,
    pool_configs: list[tuple[int, int]],
    model_subset: list[str] | None,
    extra_settings: dict[str, Any] | None,
) -> dict[str, Any]:
    rng = np.random.default_rng(42)
    sample_tensor = rng.standard_normal((1, 3, 224, 224), dtype=np.float32)
    raw_bytes = sample_tensor.tobytes()

    target_models = [k for k in models if (model_subset is None or k in model_subset)]
    output: dict[str, Any] = {
        "label": label,
        "generated_at": datetime.now(tz=UTC).isoformat(),
        "hardware": asdict(collect_hardware_environment()),
        "pool_configs_tested": [{"pool_size": p, "max_overflow": o} for p, o in pool_configs],
        "extra_settings": extra_settings or {},
        "closed_loop": [],
        "auth_mode_compare": [],
        "pool_sweep": [],
        "open_loop": [],
        "sustained": [],
    }

    # Main run uses first pool_config
    base_ps, base_mo = pool_configs[0]
    proc, base_url, cfg_path = _launch_server(
        db_url=db_url,
        redis_url=redis_url,
        store_root=store_root,
        pool_size=base_ps,
        max_overflow=base_mo,
        extra_settings=extra_settings,
    )
    try:
        await _wait_server(base_url, proc=proc)
        limits = httpx.Limits(max_connections=300, max_keepalive_connections=200)
        async with httpx.AsyncClient(base_url=base_url, timeout=60.0, limits=limits) as client:
            jwt_tok = await _login(client)
            jwt_hdrs = [{"Authorization": f"Bearer {jwt_tok}"}]
            single_key_hdrs = [{"X-API-Key": api_keys[0]}]
            multi_key_hdrs = [{"X-API-Key": k} for k in api_keys]

            for m_key in target_models:
                info = models[m_key]
                print(f"[{label}] Deploying {m_key} (pool {base_ps}+{base_mo})...", flush=True)
                dep_id = await _deploy_model(client, jwt_tok, info)
                try:
                    for c in concurrencies:
                        n_req = max(64, min(320, c * 8))
                        for rep in range(reps):
                            res = await _run_closed_loop(
                                client,
                                server_pid=proc.pid,
                                model_id=info["model_id"],
                                raw_bytes=raw_bytes,
                                auth_headers_pool=single_key_hdrs,
                                concurrency=c,
                                total_requests=n_req,
                                warmup_requests=max(8, c),
                            )
                            res["model"] = m_key
                            res["auth_mode"] = "single_api_key"
                            res["pool_size"] = base_ps
                            res["max_overflow"] = base_mo
                            res["rep"] = rep
                            output["closed_loop"].append(res)
                            srv_p = res["server"].get("profiler", {})
                            db_p95 = res["server"].get("pool", {}).get("acquire_p95_ms", 0.0)
                            sql_m = srv_p.get("sql_queries_per_req_mean", 0)
                            print(
                                f"  {m_key:28s} c={c:2d} r={rep} rps={res['rps']:7.2f} "
                                f"p50={res['p50_ms']:7.2f} p99={res['p99_ms']:7.2f} "
                                f"dbP95={db_p95:7.3f} sql={sql_m:5.2f} bs={res['avg_bs']:4.2f} "
                                f"err={res['errors']} rej={res['rejections']}",
                                flush=True,
                            )

                    # Auth mode comparison on resnet18_pytorch
                    if include_auth_compare and m_key == "resnet18_pytorch":
                        for auth_label, hdrs in (
                            ("jwt", jwt_hdrs),
                            ("single_api_key", single_key_hdrs),
                            ("multi_api_key_8", multi_key_hdrs),
                        ):
                            for c in (32, 64):
                                for rep in range(min(3, reps)):
                                    res = await _run_closed_loop(
                                        client,
                                        server_pid=proc.pid,
                                        model_id=info["model_id"],
                                        raw_bytes=raw_bytes,
                                        auth_headers_pool=hdrs,
                                        concurrency=c,
                                        total_requests=256,
                                        warmup_requests=32,
                                    )
                                    res["model"] = m_key
                                    res["auth_mode"] = auth_label
                                    res["pool_size"] = base_ps
                                    res["max_overflow"] = base_mo
                                    res["rep"] = rep
                                    output["auth_mode_compare"].append(res)
                                    db_p95 = (
                                        res["server"].get("pool", {}).get("acquire_p95_ms", 0.0)
                                    )
                                    print(
                                        f"  [AUTH] {auth_label:16s} c={c:2d} r={rep} "
                                        f"rps={res['rps']:7.2f} p99={res['p99_ms']:7.2f} "
                                        f"dbP95={db_p95:7.3f}",
                                        flush=True,
                                    )

                    # Open-loop offered load on resnet18_pytorch
                    if include_open_loop and m_key == "resnet18_pytorch":
                        for rate in open_loop_rates:
                            ol = await _run_open_loop(
                                client,
                                server_pid=proc.pid,
                                model_id=info["model_id"],
                                raw_bytes=raw_bytes,
                                auth_headers_pool=multi_key_hdrs,
                                offered_rps=rate,
                                duration_s=8.0,
                            )
                            ol["model"] = m_key
                            ol["pool_size"] = base_ps
                            ol["max_overflow"] = base_mo
                            output["open_loop"].append(ol)
                            print(
                                f"  [OPEN] rate={rate:5.0f} goodput={ol['goodput_rps']:7.2f} "
                                f"p50={ol['p50_ms']:7.2f} p99={ol['p99_ms']:7.2f} "
                                f"err={ol['errors']} rej={ol['rejections']} "
                                f"drop={ol['dropped_client_cap']}",
                                flush=True,
                            )

                    # Sustained run on resnet18_pytorch
                    if sustained_s > 0 and m_key == "resnet18_pytorch":
                        sus = await _run_sustained(
                            client,
                            server_pid=proc.pid,
                            model_id=info["model_id"],
                            raw_bytes=raw_bytes,
                            auth_headers_pool=multi_key_hdrs,
                            concurrency=32,
                            duration_s=sustained_s,
                        )
                        sus["model"] = m_key
                        sus["pool_size"] = base_ps
                        sus["max_overflow"] = base_mo
                        output["sustained"].append(sus)
                        print(
                            f"  [SUSTAINED {sustained_s:.0f}s] goodput={sus['goodput_rps']:7.2f} "
                            f"p50={sus['p50_ms']:7.2f} p99={sus['p99_ms']:7.2f} "
                            f"err={sus['errors']} rej={sus['rejections']}",
                            flush=True,
                        )
                finally:
                    await _stop_deployment(client, jwt_tok, dep_id)
    finally:
        if proc.stderr is not None and proc.poll() is not None:
            err_tail = proc.stderr.read()
            if err_tail:
                print(f"[SERVER STDERR]\n{err_tail[-3000:]}", flush=True)
        _stop_server(proc, cfg_path)

    # Additional pool sweep configs on resnet18_pytorch (if provided)
    if len(pool_configs) > 1 and "resnet18_pytorch" in models:
        info = models["resnet18_pytorch"]
        for ps, mo in pool_configs:
            print(f"[{label}] Pool sweep {ps}+{mo} on resnet18_pytorch...", flush=True)
            p_proc, p_url, p_cfg = _launch_server(
                db_url=db_url,
                redis_url=redis_url,
                store_root=store_root,
                pool_size=ps,
                max_overflow=mo,
                extra_settings=extra_settings,
            )
            try:
                await _wait_server(p_url, proc=p_proc)
                limits = httpx.Limits(max_connections=300, max_keepalive_connections=200)
                async with httpx.AsyncClient(base_url=p_url, timeout=60.0, limits=limits) as client:
                    jwt_tok = await _login(client)
                    dep_id = await _deploy_model(client, jwt_tok, info)
                    try:
                        for c in (16, 32, 64):
                            for rep in range(2):
                                res = await _run_closed_loop(
                                    client,
                                    server_pid=p_proc.pid,
                                    model_id=info["model_id"],
                                    raw_bytes=raw_bytes,
                                    auth_headers_pool=[{"X-API-Key": k} for k in api_keys],
                                    concurrency=c,
                                    total_requests=256,
                                    warmup_requests=32,
                                )
                                res["model"] = "resnet18_pytorch"
                                res["auth_mode"] = "multi_api_key_8"
                                res["pool_size"] = ps
                                res["max_overflow"] = mo
                                res["rep"] = rep
                                output["pool_sweep"].append(res)
                                db_p95 = res["server"].get("pool", {}).get("acquire_p95_ms", 0.0)
                                peak_c = res["server"].get("pool", {}).get("peak_checked_out", 0)
                                print(
                                    f"  [POOL {ps}+{mo}] c={c:2d} r={rep} rps={res['rps']:7.2f} "
                                    f"p99={res['p99_ms']:7.2f} dbP95={db_p95:7.3f} peak={peak_c}",
                                    flush=True,
                                )
                    finally:
                        await _stop_deployment(client, jwt_tok, dep_id)
            finally:
                _stop_server(p_proc, p_cfg)

    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--serve-config", default=None)
    parser.add_argument("--label", default="baseline")
    parser.add_argument("--out", default="benchmarks/results/phase-09-5/baseline.json")
    parser.add_argument("--concurrencies", default="1,2,4,8,16,32,64")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--models", default="")
    parser.add_argument("--auth-compare", action="store_true")
    parser.add_argument("--open-loop", action="store_true")
    parser.add_argument("--open-loop-rates", default="25,50,100,150,200,250,300")
    parser.add_argument("--sustained-s", type=float, default=0.0)
    parser.add_argument("--pools", default="5+10")
    parser.add_argument("--extra-settings-json", default="{}")
    args = parser.parse_args()

    if args.serve_config:
        _run_server_subprocess(args.serve_config)
        return

    concurrencies = tuple(int(x.strip()) for x in args.concurrencies.split(",") if x.strip())
    open_rates = tuple(float(x.strip()) for x in args.open_loop_rates.split(",") if x.strip())
    pool_configs = [
        (int(p.split("+")[0]), int(p.split("+")[1])) for p in args.pools.split(",") if p.strip()
    ]
    model_subset = [x.strip() for x in args.models.split(",") if x.strip()] or None
    extra_settings = json.loads(args.extra_settings_json)

    db_url = _bench_db_url()
    redis_url = _bench_redis_url()
    _pg_exec(f'DROP DATABASE IF EXISTS "{BENCH_DB}" WITH (FORCE)')
    _pg_exec(f'CREATE DATABASE "{BENCH_DB}"')
    _redis_flush()

    tmp_dir = Path(tempfile.mkdtemp(prefix="infergrid_p95_"))
    store_root = tmp_dir / "artifacts"
    weights_dir = tmp_dir / "weights"
    store_root.mkdir(parents=True, exist_ok=True)
    weights_dir.mkdir(parents=True, exist_ok=True)

    try:
        env = os.environ.copy()
        env["INFERGRID_DATABASE_URL"] = db_url
        subprocess.run(
            [sys.executable, "-m", "alembic", "upgrade", "head"],
            check=True,
            env=env,
        )
        seeded = asyncio.run(_seed_fixtures(db_url, store_root, weights_dir))
        result = asyncio.run(
            _bench_suite(
                label=args.label,
                models=seeded["models"],
                api_keys=seeded["api_keys"],
                db_url=db_url,
                redis_url=redis_url,
                store_root=store_root,
                concurrencies=concurrencies,
                reps=args.reps,
                include_auth_compare=args.auth_compare,
                include_open_loop=args.open_loop,
                open_loop_rates=open_rates,
                sustained_s=args.sustained_s,
                pool_configs=pool_configs,
                model_subset=model_subset,
                extra_settings=extra_settings,
            )
        )
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Saved {out_path}", flush=True)
        # Print stage breakdown for highest concurrency closed-loop row per model
        seen_m: set[str] = set()
        for row in sorted(result["closed_loop"], key=lambda r: (r["model"], -r["concurrency"])):
            m = row["model"]
            if m in seen_m:
                continue
            seen_m.add(m)
            stages = row.get("server", {}).get("profiler", {}).get("stages", {})
            print(
                f"\n=== Stage breakdown: {m} c={row['concurrency']} rps={row['rps']} ===",
                flush=True,
            )
            for sname, svals in sorted(stages.items(), key=lambda kv: -kv[1]["p50_ms"]):
                print(
                    f"  {sname:28s} mean={svals['mean_ms']:8.3f} p50={svals['p50_ms']:8.3f} "
                    f"p95={svals['p95_ms']:8.3f} p99={svals['p99_ms']:8.3f}",
                    flush=True,
                )
    finally:
        import shutil

        shutil.rmtree(tmp_dir, ignore_errors=True)
        _redis_flush()
        _pg_exec(f'DROP DATABASE IF EXISTS "{BENCH_DB}" WITH (FORCE)')


if __name__ == "__main__":
    main()
