"""Phase 10.1 controlled A/B root-cause reproduction for ResNet-50 ORT HTTP 504/429.

Compares identical `resnet50_onnxruntime` (cudnn_conv_algo_search=DEFAULT) deployments
under:
  - Case A: undrained ``stderr=subprocess.PIPE`` (exact Phase 10 harness condition)
  - Case B: ``stderr`` redirected to a regular log file (matching Phase 9.5 harness)
Also compares `resnet18_onnxruntime` (EXHAUSTIVE), `resnet18_trt_fp32`, and
`resnet50_trt_fp32` under identical Case B conditions, plus records:
  - Exact HTTP error JSON bodies (distinguishing Redis 429 vs QUEUE_FULL 429 vs 504)
  - Exact stderr bytes & ORT `UpdateState` warning counts
  - Dynamic batching metrics & GPU VRAM/utilization
  - Baseline Phase 9.5 comparison context (R50 ORT DEFAULT was excluded from Phase 9.5)
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import socket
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
from engine.runtime.manager import RuntimeManager
from engine.runtime.precision import format_execution_config_signature

OUT_PATH = Path("benchmarks/results/phase-10/phase101_rca.json")
BUILDS_JSON = Path("benchmarks/results/phase-10/engine_builds.json")
ONNX_DIR = Path("artifacts/onnx")
BENCH_JWT_SECRET = "phase101-ephemeral-bench-secret-min-32-bytes"  # noqa: S105
BENCH_EMAIL = "bench-p101@infergrid.local"
BENCH_PASSWORD = "BenchPassword123!"  # noqa: S105
BENCH_DB = "infergrid_bench_p101"
BENCH_REDIS_DB = 11
CONCURRENCIES = (1, 8, 16, 32, 64)


def _load_env_key(key: str) -> str:
    for line in Path(".env").read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith(f"{key}="):
            return s.split("=", 1)[1].strip().strip('"').strip("'")
    return os.environ[key]


def _pg_exec(sql: str) -> None:
    subprocess.run(  # noqa: S603
        [  # noqa: S607
            "docker",
            "exec",
            "infergrid-postgres",
            "psql",
            "-v",
            "ON_ERROR_STOP=1",
            "-U",
            _load_env_key("POSTGRES_USER"),
            "-d",
            "postgres",
            "-c",
            sql,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )


def _redis_flush() -> None:
    pw = _load_env_key("REDIS_PASSWORD")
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


def _nvml_sample() -> dict[str, Any]:
    try:
        import pynvml

        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        u = pynvml.nvmlDeviceGetUtilizationRates(h)
        m = pynvml.nvmlDeviceGetMemoryInfo(h)
        return {
            "gpu_util_pct": int(u.gpu),
            "vram_used_mib": round(m.used / 1048576.0, 2),
            "vram_free_mib": round(m.free / 1048576.0, 2),
        }
    except Exception:
        return {}


class _NvmlSampler:
    def __init__(self) -> None:
        self._stop = threading.Event()
        self._t: threading.Thread | None = None
        self.utils: list[int] = []
        self.vram: list[float] = []

    def _run(self) -> None:
        while not self._stop.is_set():
            s = _nvml_sample()
            if s:
                self.utils.append(int(s["gpu_util_pct"]))
                self.vram.append(float(s["vram_used_mib"]))
            self._stop.wait(0.2)

    def start(self) -> None:
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._t is not None:
            self._t.join(timeout=2.0)
        return {
            "gpu_util_mean_pct": round(sum(self.utils) / len(self.utils), 2)
            if self.utils
            else None,
            "gpu_util_max_pct": max(self.utils) if self.utils else None,
            "vram_used_max_mib": round(max(self.vram), 2) if self.vram else None,
        }


def _serve(cfg_path: str) -> None:
    import uvicorn
    from backend.api.app import create_app
    from fastapi.responses import JSONResponse

    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    settings = Settings(
        environment=AppEnvironment.TESTING,
        log_level=LogLevel.WARNING,
        database_url=cfg["db_url"],
        redis_url=cfg["redis_url"],
        jwt_secret=BENCH_JWT_SECRET,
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

    @app.get("/_rca/batch_metrics")
    async def _bm() -> JSONResponse:
        rt = getattr(app.state, "runtime_manager", None)
        bm = rt.get_batch_scheduler_metrics() if rt is not None else None
        return JSONResponse(
            {
                "total_batches_executed": bm.total_batches_executed if bm else 0,
                "total_samples_completed": bm.total_samples_completed if bm else 0,
                "batch_size_histogram": dict(bm.batch_size_histogram)
                if bm and hasattr(bm, "batch_size_histogram")
                else {},
                "queue_full_rejections": getattr(bm, "queue_full_rejections", None),
                "total_timeouts": getattr(bm, "total_timeouts", None),
                "mean_batch_size": getattr(bm, "mean_batch_size", None),
                "max_queue_depth_seen": getattr(bm, "max_queue_depth_seen", None),
            }
        )

    uvicorn.run(app, host="127.0.0.1", port=int(cfg["port"]), log_level="warning", access_log=False)


async def _seed(db_url: str, store_root: Path, builds: dict[str, Any]) -> dict[str, Any]:
    eng = create_engine_from_settings(DatabaseSettings(database_url=db_url))
    sf = create_session_factory(eng)
    store = LocalArtifactStore(store_root)
    models: dict[str, dict[str, Any]] = {}
    try:
        rt = RuntimeManager()
        rt.start()
        try:
            caps_pt = rt.get_hardware_capabilities(probe_cuda=True, backend="pytorch")
            caps_ort = rt.get_hardware_capabilities(probe_cuda=True, backend="onnxruntime")
            caps_trt = rt.get_hardware_capabilities(probe_cuda=True, backend="tensorrt")
            hw_id = caps_pt.device_hardware_identity or "unknown-cuda"
            ort_ver = caps_ort.backend_version
            trt_ver = caps_trt.backend_version
        finally:
            rt.shutdown()

        async with session_scope(sf) as session:
            user = UserORM(
                email=BENCH_EMAIL,
                display_name="Phase 10.1 RCA Admin",
                password_hash=hash_password(BENCH_PASSWORD),
                role="admin",
                is_active=True,
            )
            session.add(user)
            await session.flush()
            auth = AuthService(AuthRepository(session), AuthConfig(jwt_secret=BENCH_JWT_SECRET))
            principal = AuthenticatedPrincipal(
                user_id=user.id,
                email=user.email,
                display_name=user.display_name,
                role=Role.ADMIN,
                auth_method="jwt",
            )
            api_key = (
                await auth.create_api_key(
                    principal=principal,
                    name="rca-key",
                    scopes=[
                        "inference:execute",
                        "deployments:read",
                        "deployments:write",
                        "models:read",
                    ],
                )
            ).plaintext_key
            reg = ModelRegistryService(SqlAlchemyRegistryRepository(session), store)

            for arch, label, algo in (
                ("resnet50", "resnet50_ort_default", "DEFAULT"),
                ("resnet18", "resnet18_ort_exhaustive", "EXHAUSTIVE"),
            ):
                m = await reg.register_model(
                    name=f"rca-{label}",
                    description=f"RCA {label}",
                    task_type="image_classification",
                    architecture=arch,
                    owner_user_id=user.id,
                    visibility="shared",
                )
                v = await reg.create_version(
                    model_id=m.id,
                    version="1.0.0",
                    framework="onnx",
                    input_schema={"name": "input", "shape": [-1, 3, 224, 224], "dtype": "float32"},
                    output_schema={"name": "logits", "shape": [-1, 1000], "dtype": "float32"},
                )
                art = await reg.register_artifact(
                    version_id=v.id,
                    source_path=ONNX_DIR / f"{arch}_fp32.onnx",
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
                for bs in (1, 2, 4, 8, 16, 32):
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
                        numerical_metrics={"source": "p101_rca", "algo": algo},
                        validation_status=ValidationOutcome.VALIDATED_PASS,
                    )
                await reg.transition_version_status(
                    version_id=v.id, target=VersionStatus.VALIDATING
                )
                await reg.transition_version_status(version_id=v.id, target=VersionStatus.READY)
                models[label] = {
                    "model_id": str(m.id),
                    "version": "1.0.0",
                    "artifact_id": str(art.id),
                    "backend": "onnxruntime",
                    "algo_search": algo,
                }

            for arch, label, bkey in (
                ("resnet50", "resnet50_trt_fp32", "resnet50_fp32_strict"),
                ("resnet18", "resnet18_trt_fp32", "resnet18_fp32_strict"),
            ):
                ent = builds[bkey]
                m = await reg.register_model(
                    name=f"rca-{label}",
                    description=f"RCA {label}",
                    task_type="image_classification",
                    architecture=arch,
                    owner_user_id=user.id,
                    visibility="shared",
                )
                v = await reg.create_version(
                    model_id=m.id,
                    version="1.0.0",
                    framework="tensorrt",
                    input_schema={"name": "input", "shape": [-1, 3, 224, 224], "dtype": "float32"},
                    output_schema={"name": "logits", "shape": [-1, 1000], "dtype": "float32"},
                )
                art = await reg.register_artifact(
                    version_id=v.id,
                    source_path=Path(str(ent["engine_path"])),
                    artifact_format=ArtifactFormat.TENSORRT_ENGINE,
                )
                sig = format_execution_config_signature(
                    input_signature="(-1,3,224,224):float32",
                    backend="tensorrt",
                    device_type="cuda",
                    allow_tf32=False,
                    trt_builder_opt_level=3,
                    trt_profile_id=str(ent["profile"]),
                    trt_fp16_io=False,
                    trt_engine_sha256=art.sha256_digest,
                )
                for bs in (1, 2, 4, 8, 16, 32):
                    await reg.record_validation_evidence(
                        artifact=art,
                        backend="tensorrt",
                        backend_version=trt_ver,
                        device_type="cuda",
                        device_hardware_identity=hw_id,
                        precision="fp32",
                        batch_size=bs,
                        input_signature=sig,
                        validation_policy_version="combined_v1",
                        numerical_metrics={"source": "p101_rca"},
                        validation_status=ValidationOutcome.VALIDATED_PASS,
                    )
                await reg.transition_version_status(
                    version_id=v.id, target=VersionStatus.VALIDATING
                )
                await reg.transition_version_status(version_id=v.id, target=VersionStatus.READY)
                models[label] = {
                    "model_id": str(m.id),
                    "version": "1.0.0",
                    "artifact_id": str(art.id),
                    "backend": "tensorrt",
                    "trt_profile_id": str(ent["profile"]),
                }

        return {"models": models, "api_key": api_key}
    finally:
        await eng.dispose()


async def _run_case(
    *,
    case_name: str,
    model_info: dict[str, Any],
    api_key: str,
    db_url: str,
    redis_url: str,
    store_root: Path,
    use_undrained_pipe: bool,
    concurrencies: tuple[int, ...],
    tmp_dir: Path,
) -> dict[str, Any]:
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    cfg_file = tmp_dir / f"cfg_{case_name}.json"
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
    log_path = tmp_dir / f"stderr_{case_name}.log"
    log_fh = None
    if use_undrained_pipe:
        proc = subprocess.Popen(  # noqa: ASYNC220, S603
            [sys.executable, __file__, "--serve-cfg", str(cfg_file)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
    else:
        log_fh = log_path.open("w", encoding="utf-8")
        proc = subprocess.Popen(  # noqa: ASYNC220, S603
            [sys.executable, __file__, "--serve-cfg", str(cfg_file)],
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            text=True,
        )

    rows: list[dict[str, Any]] = []
    err_samples: dict[int, str] = {}
    req_bytes = np.ascontiguousarray(
        np.random.default_rng(19).standard_normal((1, 3, 224, 224), dtype=np.float32)
    ).tobytes()
    try:
        async with httpx.AsyncClient(base_url=base_url, timeout=60.0) as client:
            deadline = time.monotonic() + 45.0
            while time.monotonic() < deadline:
                try:
                    if (await client.get("/ready")).status_code == 200:
                        break
                except Exception:  # noqa: S110
                    pass
                await asyncio.sleep(0.2)

            lr = await client.post(
                "/api/v1/auth/login",
                json={"email": BENCH_EMAIL, "password": BENCH_PASSWORD},
            )
            lr.raise_for_status()
            admin_hdrs = {"Authorization": f"Bearer {lr.json()['access_token']}"}
            dep_payload: dict[str, Any] = {
                "model_id": model_info["model_id"],
                "version": model_info["version"],
                "artifact_id": model_info["artifact_id"],
                "device_type": "cuda",
                "precision": "fp32",
                "allow_tf32": False,
                "warmup_iterations": 2,
                "max_batch_size": 32,
                "auto_activate": True,
            }
            if model_info["backend"] == "onnxruntime":
                dep_payload["onnx_cudnn_conv_algo_search"] = model_info["algo_search"]
            if model_info["backend"] == "tensorrt":
                dep_payload["trt_profile_id"] = model_info["trt_profile_id"]
                dep_payload["trt_builder_opt_level"] = 3
                dep_payload["trt_fp16_io"] = False

            dr = await client.post("/api/v1/deployments", headers=admin_hdrs, json=dep_payload)
            dr.raise_for_status()
            op_id = dr.json()["operation_id"]
            op_dl = time.monotonic() + 60.0
            while time.monotonic() < op_dl:
                opr = await client.get(
                    f"/api/v1/deployments/operations/{op_id}", headers=admin_hdrs
                )
                opr.raise_for_status()
                if opr.json()["status"] in {"succeeded", "failed", "cancelled"}:
                    break
                await asyncio.sleep(0.2)

            url = f"/api/v1/inference/{model_info['model_id']}/binary"
            hdrs = {
                "X-API-Key": api_key,
                "Content-Type": "application/octet-stream",
                "Accept": "application/octet-stream",
                "X-Tensor-Name": "input",
                "X-Tensor-Shape": "1,3,224,224",
                "X-Tensor-DType": "float32",
                "X-Precision": "fp32",
            }
            for _ in range(5):
                wr = await client.post(url, headers=hdrs, content=req_bytes)
                wr.raise_for_status()

            async with httpx.AsyncClient(
                base_url=base_url,
                timeout=45.0,
                limits=httpx.Limits(max_connections=128, max_keepalive_connections=128),
            ) as bclient:
                for conc in concurrencies:
                    total_reqs = max(conc * 5, 40)
                    sem = asyncio.Semaphore(conc)
                    lats: list[float] = []
                    statuses: Counter[int] = Counter()
                    nv = _NvmlSampler()
                    nv.start()

                    async def _one(
                        _sem: asyncio.Semaphore = sem,
                        _statuses: Counter[int] = statuses,
                        _lats: list[float] = lats,
                        _url: str = url,
                        _hdrs: dict[str, str] = hdrs,
                    ) -> None:
                        async with _sem:
                            t0 = time.perf_counter()
                            try:
                                r = await bclient.post(_url, headers=_hdrs, content=req_bytes)
                                _statuses[r.status_code] += 1
                                if r.status_code == 200:
                                    _lats.append((time.perf_counter() - t0) * 1000.0)
                                elif r.status_code not in err_samples:
                                    err_samples[r.status_code] = r.text[:300]
                            except httpx.TimeoutException:
                                _statuses[0] += 1

                    wt0 = time.perf_counter()
                    await asyncio.gather(*[_one() for _ in range(total_reqs)])
                    wall_s = time.perf_counter() - wt0
                    nv_stats = nv.stop()
                    bm: dict[str, Any] = {}
                    try:
                        bmr = await client.get("/_rca/batch_metrics", timeout=5.0)
                        if bmr.status_code == 200:
                            bm = bmr.json()
                    except Exception:  # noqa: S110
                        pass
                    rps = round(len(lats) / max(wall_s, 1e-6), 2)
                    row = {
                        "case": case_name,
                        "concurrency": conc,
                        "requests": total_reqs,
                        "ok": len(lats),
                        "statuses": dict(statuses),
                        "rps": rps,
                        "p50_ms": _pct(lats, 50),
                        "p95_ms": _pct(lats, 95),
                        "p99_ms": _pct(lats, 99),
                        "nvml": nv_stats,
                        "batch_metrics": bm,
                    }
                    rows.append(row)
                    print(
                        f"  [{case_name:30s} c={conc:2d}] rps={rps:6.1f} "
                        f"p50={row['p50_ms']:6.2f}ms "
                        f"p95={row['p95_ms']:6.2f}ms st={dict(statuses)} "
                        f"hist={bm.get('batch_size_histogram')}",
                        flush=True,
                    )
    finally:
        stderr_bytes = 0
        update_state_lines = 0
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=8.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
        if use_undrained_pipe and proc.stderr is not None:
            raw_err = proc.stderr.read()
            stderr_bytes = len(raw_err.encode("utf-8"))
            update_state_lines = raw_err.count("UpdateState")
        elif log_fh is not None:
            log_fh.close()
            raw_err = log_path.read_text(encoding="utf-8", errors="replace")
            stderr_bytes = len(raw_err.encode("utf-8"))
            update_state_lines = raw_err.count("UpdateState")

    return {
        "case": case_name,
        "use_undrained_pipe": use_undrained_pipe,
        "stderr_bytes": stderr_bytes,
        "update_state_lines": update_state_lines,
        "error_samples": {str(k): v for k, v in err_samples.items()},
        "rows": rows,
    }


async def _amain(builds: dict[str, Any]) -> dict[str, Any]:
    base_db = _load_env_key("INFERGRID_DATABASE_URL")
    base_rd = _load_env_key("INFERGRID_REDIS_URL")
    db_url = base_db.rsplit("/", 1)[0] + f"/{BENCH_DB}"
    redis_url = base_rd.rsplit("/", 1)[0] + f"/{BENCH_REDIS_DB}"
    _pg_exec(f"DROP DATABASE IF EXISTS {BENCH_DB} WITH (FORCE);")
    _pg_exec(f"CREATE DATABASE {BENCH_DB};")
    _redis_flush()
    env_mig = os.environ.copy()
    env_mig["INFERGRID_DATABASE_URL"] = db_url
    subprocess.run(  # noqa: ASYNC221
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        check=True,
        env=env_mig,
        stdout=subprocess.DEVNULL,
    )

    tmp_dir = Path(tempfile.mkdtemp(prefix="infergrid_p101_rca_"))
    store_root = tmp_dir / "store"
    store_root.mkdir()
    try:
        seeded = await _seed(db_url, store_root, builds)
        results: dict[str, Any] = {"timestamp_utc": datetime.now(UTC).isoformat(), "cases": {}}
        # Case A: reproduce undrained stderr=PIPE deadlock on R50 ORT DEFAULT (c=1, 8 only!)
        print("\n=== Case A: R50 ORT DEFAULT with UNDRAINED stderr=PIPE ===", flush=True)
        results["cases"]["r50_ort_default_undrained_pipe"] = await _run_case(
            case_name="r50_ort_default_undrained_pipe",
            model_info=seeded["models"]["resnet50_ort_default"],
            api_key=seeded["api_key"],
            db_url=db_url,
            redis_url=redis_url,
            store_root=store_root,
            use_undrained_pipe=True,
            concurrencies=(1, 8),
            tmp_dir=tmp_dir,
        )
        # Case B: exact same R50 ORT DEFAULT with stderr -> regular log file (c=1,8,16,32,64)
        for label in (
            "resnet50_ort_default",
            "resnet18_ort_exhaustive",
            "resnet50_trt_fp32",
            "resnet18_trt_fp32",
        ):
            print(f"\n=== Case B: {label} with stderr -> log file ===", flush=True)
            results["cases"][f"{label}_logfile"] = await _run_case(
                case_name=f"{label}_logfile",
                model_info=seeded["models"][label],
                api_key=seeded["api_key"],
                db_url=db_url,
                redis_url=redis_url,
                store_root=store_root,
                use_undrained_pipe=False,
                concurrencies=CONCURRENCIES,
                tmp_dir=tmp_dir,
            )
        return results
    finally:
        _redis_flush()
        _pg_exec(f"DROP DATABASE IF EXISTS {BENCH_DB} WITH (FORCE);")
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "--serve-cfg":
        _serve(sys.argv[2])
        return 0
    builds = json.loads(BUILDS_JSON.read_text(encoding="utf-8"))
    results = asyncio.run(_amain(builds))
    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_PATH}", flush=True)
    for k, v in results["cases"].items():
        print(
            f"  SUMMARY {k:32s}: stderr_bytes={v['stderr_bytes']:7d} "
            f"UpdateState={v['update_state_lines']:4d} err_samples={v['error_samples']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
