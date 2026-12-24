"""Phase 9.1 comprehensive empirical validation & benchmark suite.

Runs four reproducible, evidence-backed experiments and writes raw JSON to
gitignored ``benchmarks/results/phase-09/phase91_validation.json``:

1. Authenticated binary HTTP benchmark (``POST /api/v1/inference/{model_id}/binary``)
   with live PostgreSQL 16, Redis 7, JWT auth, RBAC, and isolated benchmark-only
   rate limits (production defaults in ``backend/core/config.py`` remain unchanged).
   - Models: ``resnet18`` PyTorch CUDA FP32, ``resnet18`` ORT CUDA FP32,
     ``resnet50`` PyTorch CUDA FP32, plus live HTTP 409 eligibility check proving
     ``resnet50`` ORT CUDA ``EXHAUSTIVE`` is rejected at BS=1,2 under ``STANDARD``.
   - Concurrencies: 1, 2, 4, 8, 16, 32, 64 with 3 alternating paired trials each.
   - Captures RPS, images/s, P50/P95/P99, OK/err/timeout/reject, effective BS
     distribution, queue wait, worker IPC, GPU exec, DB pool acquire latency,
     GPU utilization, and device-wide VRAM.

2. Dynamic batching regression breakdown (ResNet-50 + ResNet-18 control):
   - 5 alternating paired repetitions at c=16, N=256 comparing PyTorch CUDA,
     ORT CUDA (standard ``session.run``), and ORT CUDA (I/O binding).
   - Separates queue wait, effective BS, input prep, H2D, model exec, D2H,
     output prep, worker total, runtime total, and IPC/host overhead.

3. GPU memory lifecycle & admission audit:
   - 20 controlled load / warmup / infer / unload cycles for ``resnet18`` ORT CUDA
     and 5 cycles for ``resnet50`` ORT CUDA inside a live isolated worker.
   - Concurrent PyTorch + ORT residency in one worker verifying zero PyTorch
     allocator misattribution to ORT.
   - Conservative fallback estimate & backend-specific profile-key check.
   - Worker crash recovery verification with ORT CUDA reload + inference.

Does NOT weaken tolerances, auth, RBAC, or production rate limits.
"""

from __future__ import annotations

import asyncio
import json
import os
import statistics
import subprocess
import sys
import tempfile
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
from backend.core.config import AppEnvironment, LogLevel, Settings
from backend.database.configuration import DatabaseSettings
from backend.database.models.auth import UserORM
from backend.database.repositories.registry_repo import SqlAlchemyRegistryRepository
from backend.database.session import (
    create_engine_from_settings,
    create_session_factory,
    session_scope,
)
from backend.deployments.admission import estimate_required_memory_mib
from backend.registry.contracts import ArtifactFormat, ValidationOutcome, VersionStatus
from backend.registry.service import ModelRegistryService
from backend.storage.local import LocalArtifactStore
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
from engine.memory.contracts import ModelMemoryProfileKey
from engine.memory.telemetry import compute_conservative_fallback_bytes
from engine.runtime.manager import RuntimeManager
from torchvision.models import ResNet18_Weights, ResNet50_Weights, resnet18, resnet50

OUT_PATH = Path("benchmarks/results/phase-09/phase91_validation.json")
ONNX_DIR = Path("artifacts/onnx")
BENCH_JWT_SECRET = "phase91-ephemeral-bench-secret-min-32-bytes!"  # noqa: S105
BENCH_EMAIL = "bench-p91@infergrid.local"
BENCH_PASSWORD = "BenchPassword123!"  # noqa: S105
HTTP_CONCURRENCIES = (1, 2, 4, 8, 16, 32, 64)
HTTP_TRIALS = 3
BATCHING_REPS = 5


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (p / 100.0) * (len(s) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    return round(s[lo] + (s[hi] - s[lo]) * (idx - lo), 4)


def _mean(vals: list[float]) -> float:
    return round(sum(vals) / len(vals), 4) if vals else 0.0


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


def _make_spec(
    arch: str,
    backend: BackendType,
    device: DeviceKind,
    *,
    model_id: str | None = None,
    version: str = "1.0.0",
    io_binding: bool = False,
    algo_search: str = "EXHAUSTIVE",
    warmup: int = 2,
    max_bs: int = 32,
) -> ModelSpec:
    manifest = json.loads((ONNX_DIR / f"{arch}_fp32.manifest.json").read_text(encoding="utf-8"))
    return ModelSpec(
        identity=ModelIdentity(
            model_id=model_id or f"p91-{arch}-{backend.value}-{int(io_binding)}",
            version=version,
        ),
        architecture=arch,
        input_spec=TensorSpec(name="input", shape=(-1, 3, 224, 224), dtype=TensorDType.FLOAT32),
        output_spec=TensorSpec(name="logits", shape=(-1, 1000), dtype=TensorDType.FLOAT32),
        backend_config=BackendConfig(
            backend=backend,
            device=device,
            precision=PrecisionPolicy(
                requested=PrecisionKind.FP32,
                execution_mode=ExecutionMode.EXPERIMENTAL,
                allow_tf32=False,
            ),
            warmup_iterations=warmup,
            use_pretrained=True,
            seed=42,
            artifact_path=(
                str(ONNX_DIR / f"{arch}_fp32.onnx") if backend is BackendType.ONNXRUNTIME else None
            ),
            artifact_sha256=(
                str(manifest["artifact_sha256"]) if backend is BackendType.ONNXRUNTIME else None
            ),
            onnx_graph_opt_level="all",
            onnx_enable_io_binding=io_binding,
            onnx_cudnn_conv_algo_search=algo_search,
        ),
        min_batch_size=1,
        max_batch_size=max_bs,
    )


def _run_server_subprocess(cfg_path: str) -> None:
    """Isolated Uvicorn server subprocess with bench-only DB pool snapshot routes."""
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
        rate_limit_api_per_min=50000,
        rate_limit_inference_per_min=500000,  # isolated benchmark limit only
        batching_enabled=bool(cfg["batching_enabled"]),
        batching_max_batch_size=32,
        batching_preferred_batch_sizes=[4, 8, 16, 32],
        batching_max_queue_delay_ms=float(cfg["delay_ms"]),
        batching_max_queue_requests=256,
        batching_max_in_flight_batches=4,
    )
    app = create_app(settings=settings)

    @app.post("/_bench/pool-reset")
    async def _pool_reset() -> JSONResponse:
        diag = getattr(app.state, "db_pool_diagnostics", None)
        if diag is not None:
            diag.reset()
        return JSONResponse({"ok": True})

    @app.get("/_bench/pool-stats")
    async def _pool_stats() -> JSONResponse:
        diag = getattr(app.state, "db_pool_diagnostics", None)
        return JSONResponse(diag.snapshot() if diag is not None else {})

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=int(cfg["port"]),
        log_level="warning",
        access_log=False,
    )


async def _seed_http_models(
    db_url: str,
    store_root: Path,
    weights_dir: Path,
) -> dict[str, dict[str, Any]]:
    eng = create_engine_from_settings(DatabaseSettings(database_url=db_url))
    sf = create_session_factory(eng)
    store = LocalArtifactStore(store_root)
    seeded: dict[str, dict[str, Any]] = {}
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
                display_name="Phase 9.1 Bench Admin",
                password_hash=hash_password(BENCH_PASSWORD),
                role="admin",
                is_active=True,
            )
            session.add(user)
            await session.flush()

            reg = ModelRegistryService(SqlAlchemyRegistryRepository(session), store)

            # 1) PyTorch models (R18 + R50, all BS=1..32 validated under combined_v1)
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
                    name=f"p91-{arch}-pt",
                    description=f"Phase 9.1 PyTorch {arch}",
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
                        numerical_metrics={"source": "p91_bench"},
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
                    "artifact_sha256": art.sha256_digest,
                    "backend": "pytorch",
                    "backend_version": pt_ver,
                    "arch": arch,
                    "hw_id": hw_id,
                    "standard_bs1_eligible": True,
                }

            # 2) ONNX Runtime models:
            #    - resnet18: ALL BS=1,2,4,8,16,32 VALIDATED_PASS under combined_v1
            #    - resnet50 (EXHAUSTIVE): BS=1,2 VALIDATED_FAIL; BS=4,8,16,32 VALIDATED_PASS!
            for arch, failed_bs in (("resnet18", set()), ("resnet50", {1, 2})):
                onnx_path = ONNX_DIR / f"{arch}_fp32.onnx"
                model = await reg.register_model(
                    name=f"p91-{arch}-ort",
                    description=f"Phase 9.1 ONNX Runtime {arch}",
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
                for bs in (1, 2, 4, 8, 16, 32):
                    outcome = (
                        ValidationOutcome.VALIDATED_FAIL
                        if bs in failed_bs
                        else ValidationOutcome.VALIDATED_PASS
                    )
                    await reg.record_validation_evidence(
                        artifact=art,
                        backend="onnxruntime",
                        backend_version=ort_ver,
                        device_type="cuda",
                        device_hardware_identity=hw_id,
                        precision="fp32",
                        batch_size=bs,
                        input_signature="(-1,3,224,224):float32",
                        validation_policy_version="combined_v1",
                        numerical_metrics={
                            "source": "p91_bench",
                            "note": (
                                "cuDNN FE plan error under EXHAUSTIVE/HEURISTIC "
                                "with use_tf32=0; diagnostic-only."
                                if bs in failed_bs
                                else "0 combined_v1 failures."
                            ),
                        },
                        validation_status=outcome,
                    )
                await reg.transition_version_status(
                    version_id=ver.id, target=VersionStatus.VALIDATING
                )
                await reg.transition_version_status(version_id=ver.id, target=VersionStatus.READY)
                seeded[f"{arch}_onnxruntime"] = {
                    "model_id": str(model.id),
                    "version": "1.0.0",
                    "artifact_id": str(art.id),
                    "artifact_sha256": art.sha256_digest,
                    "backend": "onnxruntime",
                    "backend_version": ort_ver,
                    "arch": arch,
                    "hw_id": hw_id,
                    "standard_bs1_eligible": (1 not in failed_bs),
                }
        return seeded
    finally:
        await eng.dispose()


async def _wait_for_op(
    client: httpx.AsyncClient, auth_hdr: dict[str, str], op_id: str, timeout_s: float = 90.0
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        r = await client.get(f"/api/v1/deployments/operations/{op_id}", headers=auth_hdr)
        r.raise_for_status()
        body = r.json()
        if body["status"] in {"succeeded", "failed", "cancelled"}:
            return dict(body)
        await asyncio.sleep(0.2)
    raise TimeoutError(f"Operation {op_id} did not settle within {timeout_s}s")


async def _run_http_benchmark(
    *,
    db_url: str,
    redis_url: str,
    store_root: Path,
    seeded: dict[str, dict[str, Any]],
    np_inputs: list[np.ndarray[Any, Any]],
    ref_logits: dict[str, list[np.ndarray[Any, Any]]],
    port: int = 18911,
) -> dict[str, Any]:
    print("\n=== 1. AUTHENTICATED BINARY HTTP BENCHMARKS (PG16 + Redis7) ===", flush=True)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(
            {
                "db_url": db_url,
                "redis_url": redis_url,
                "store_root": str(store_root),
                "port": port,
                "batching_enabled": True,
                "delay_ms": 2.0,
            },
            tf,
        )
        cfg_path = tf.name

    cmd = (
        "from scripts.bench_phase91_validation import _run_server_subprocess; "
        f"_run_server_subprocess({cfg_path!r})"
    )
    proc = subprocess.Popen(  # noqa: ASYNC220, S603
        [sys.executable, "-c", cmd],
        env=os.environ.copy(),
    )
    base_url = f"http://127.0.0.1:{port}"
    rows: list[dict[str, Any]] = []
    eligibility_checks: list[dict[str, Any]] = []
    try:
        async with httpx.AsyncClient(base_url=base_url, timeout=120.0) as client:
            for _ in range(100):
                try:
                    hr = await client.get("/health")
                    if hr.status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.25)
            else:
                raise RuntimeError("Uvicorn server did not become live")

            lr = await client.post(
                "/api/v1/auth/login",
                json={"email": BENCH_EMAIL, "password": BENCH_PASSWORD},
            )
            lr.raise_for_status()
            token = lr.json()["access_token"]
            auth_hdr = {"Authorization": f"Bearer {token}"}

            raw_bytes_list = [np.ascontiguousarray(x, dtype="<f4").tobytes() for x in np_inputs]

            # A. Verify ResNet-50 ORT CUDA EXHAUSTIVE is REJECTED at BS=1 (STANDARD admission)
            #    and also verify BS=4 deployment succeeds while HTTP BS=1 returns 409 Conflict!
            r50_ort = seeded["resnet50_onnxruntime"]
            dep_bs1_r = await client.post(
                "/api/v1/deployments",
                headers=auth_hdr,
                json={
                    "model_id": r50_ort["model_id"],
                    "version": r50_ort["version"],
                    "artifact_id": r50_ort["artifact_id"],
                    "artifact_sha256": r50_ort["artifact_sha256"],
                    "device_type": "cuda",
                    "precision": "fp32",
                    "max_batch_size": 32,
                    "validation_batch_size": 1,
                    "warmup_iterations": 1,
                    "auto_activate": True,
                },
            )
            dep_bs1_r.raise_for_status()
            dep_bs1_id = dep_bs1_r.json()["deployment_id"]
            op_bs1 = await _wait_for_op(client, auth_hdr, dep_bs1_r.json()["operation_id"])
            eligibility_checks.append(
                {
                    "check": "resnet50_ort_cuda_exhaustive_deploy_bs1",
                    "expected": "failed (precision_not_validated)",
                    "op_status": op_bs1["status"],
                    "failure_code": op_bs1.get("failure_code"),
                    "failure_detail": op_bs1.get("failure_detail"),
                    "deployment_id": dep_bs1_id,
                }
            )
            print(
                f"  [ELIGIBILITY] R50 ORT deploy BS=1: status={op_bs1['status']} "
                f"code={op_bs1.get('failure_code')}",
                flush=True,
            )

            # Deploy R50 ORT with validation_batch_size=4 (eligible!) and confirm BS=1 HTTP -> 409!
            dep_bs4_r = await client.post(
                "/api/v1/deployments",
                headers=auth_hdr,
                json={
                    "model_id": r50_ort["model_id"],
                    "version": r50_ort["version"],
                    "artifact_id": r50_ort["artifact_id"],
                    "artifact_sha256": r50_ort["artifact_sha256"],
                    "device_type": "cuda",
                    "precision": "fp32",
                    "max_batch_size": 32,
                    "validation_batch_size": 4,
                    "warmup_iterations": 0,
                    "auto_activate": True,
                },
            )
            dep_bs4_r.raise_for_status()
            dep_bs4_id = dep_bs4_r.json()["deployment_id"]
            op_bs4 = await _wait_for_op(client, auth_hdr, dep_bs4_r.json()["operation_id"])
            if op_bs4["status"] == "succeeded":
                http_bs1 = await client.post(
                    f"/api/v1/inference/{r50_ort['model_id']}/binary",
                    headers={
                        **auth_hdr,
                        "Content-Type": "application/octet-stream",
                        "Accept": "application/octet-stream",
                        "X-Tensor-Shape": "1,3,224,224",
                        "X-Tensor-DType": "float32",
                        "X-Tensor-Byte-Order": "little",
                        "X-Deployment-Id": dep_bs4_id,
                    },
                    content=raw_bytes_list[0],
                )
                eligibility_checks.append(
                    {
                        "check": "resnet50_ort_cuda_exhaustive_http_binary_bs1_on_bs4_deploy",
                        "expected_http_status": 409,
                        "actual_http_status": http_bs1.status_code,
                        "detail": (
                            http_bs1.json().get("detail")
                            if http_bs1.headers.get("content-type", "").startswith(
                                "application/json"
                            )
                            else http_bs1.text[:200]
                        ),
                    }
                )
                print(
                    f"  [ELIGIBILITY] R50 ORT HTTP binary BS=1: HTTP {http_bs1.status_code}",
                    flush=True,
                )
                # Also verify BS=4 direct binary request succeeds (200 OK)!
                raw_bs4 = b"".join(raw_bytes_list[:4])
                http_bs4 = await client.post(
                    f"/api/v1/inference/{r50_ort['model_id']}/binary",
                    headers={
                        **auth_hdr,
                        "Content-Type": "application/octet-stream",
                        "Accept": "application/octet-stream",
                        "X-Tensor-Shape": "4,3,224,224",
                        "X-Tensor-DType": "float32",
                        "X-Tensor-Byte-Order": "little",
                        "X-Deployment-Id": dep_bs4_id,
                    },
                    content=raw_bs4,
                )
                eligibility_checks.append(
                    {
                        "check": "resnet50_ort_cuda_exhaustive_http_binary_bs4_on_bs4_deploy",
                        "expected_http_status": 200,
                        "actual_http_status": http_bs4.status_code,
                        "backend_header": http_bs4.headers.get("x-backend"),
                    }
                )
                print(
                    f"  [ELIGIBILITY] R50 ORT HTTP binary BS=4: HTTP {http_bs4.status_code} "
                    f"backend={http_bs4.headers.get('x-backend')}",
                    flush=True,
                )
                await client.post(
                    f"/api/v1/deployments/{dep_bs4_id}/stop", headers=auth_hdr, json={}
                )
                await asyncio.sleep(0.5)
            else:
                eligibility_checks.append(
                    {
                        "check": "resnet50_ort_cuda_exhaustive_deploy_bs4",
                        "op_status": op_bs4["status"],
                        "failure_code": op_bs4.get("failure_code"),
                        "failure_detail": op_bs4.get("failure_detail"),
                    }
                )

            # B. Deploy eligible models for authenticated binary HTTP benchmark:
            #    resnet18 PyTorch, resnet18 ORT, resnet50 PyTorch.
            #    Alternating paired order per concurrency!
            active_deps: dict[str, str] = {}
            for key in ("resnet18_pytorch", "resnet18_onnxruntime", "resnet50_pytorch"):
                info = seeded[key]
                dr = await client.post(
                    "/api/v1/deployments",
                    headers=auth_hdr,
                    json={
                        "model_id": info["model_id"],
                        "version": info["version"],
                        "artifact_id": info["artifact_id"],
                        "artifact_sha256": info["artifact_sha256"],
                        "device_type": "cuda",
                        "precision": "fp32",
                        "max_batch_size": 32,
                        "validation_batch_size": 1,
                        "warmup_iterations": 2,
                        "auto_activate": True,
                    },
                )
                dr.raise_for_status()
                dep_id = dr.json()["deployment_id"]
                op = await _wait_for_op(client, auth_hdr, dr.json()["operation_id"])
                if op["status"] != "succeeded":
                    raise RuntimeError(f"Failed to deploy {key}: {op}")
                active_deps[key] = dep_id
                print(
                    f"  Deployed {key} (backend={info['backend']}, "
                    f"ver={info['backend_version']}, dep={dep_id[:8]})",
                    flush=True,
                )

            # Warmup all 3 deployed endpoints through full HTTP binary pipeline
            for key in ("resnet18_pytorch", "resnet18_onnxruntime", "resnet50_pytorch"):
                info = seeded[key]
                for i in range(6):
                    wr = await client.post(
                        f"/api/v1/inference/{info['model_id']}/binary",
                        headers={
                            **auth_hdr,
                            "Content-Type": "application/octet-stream",
                            "Accept": "application/octet-stream",
                            "X-Tensor-Shape": "1,3,224,224",
                            "X-Tensor-DType": "float32",
                            "X-Tensor-Byte-Order": "little",
                            "X-Deployment-Id": active_deps[key],
                        },
                        content=raw_bytes_list[i % len(raw_bytes_list)],
                    )
                    wr.raise_for_status()

            async def _bench_one_trial(key: str, c: int, trial: int) -> dict[str, Any]:
                info = seeded[key]
                arch = info["arch"]
                n_req = max(32, min(128, c * 4))
                sem = asyncio.Semaphore(c)
                lats: list[float] = []
                q_waits: list[float] = []
                exec_ms: list[float] = []
                worker_ms: list[float] = []
                rt_ms: list[float] = []
                ipc_host_ms: list[float] = []
                batch_sizes: list[int] = []
                errors = 0
                timeouts = 0
                rejected = 0
                top1_hits = 0
                max_err = 0.0
                gpu_utils: list[float] = []
                gpu_mems: list[float] = []

                await client.post("/_bench/pool-reset")
                stop_poll = asyncio.Event()

                async def _poll_gpu() -> None:
                    while not stop_poll.is_set():
                        s = _nvml_sample()
                        if s["gpu_util_pct"] is not None:
                            gpu_utils.append(float(s["gpu_util_pct"]))
                        if s["vram_used_mib"] is not None:
                            gpu_mems.append(float(s["vram_used_mib"]))
                        await asyncio.sleep(0.05)

                poller = asyncio.create_task(_poll_gpu())
                t0 = time.perf_counter()

                async def _one(i: int) -> None:
                    nonlocal errors, timeouts, rejected, top1_hits, max_err
                    idx = i % len(raw_bytes_list)
                    async with sem:
                        ts = time.perf_counter()
                        try:
                            r = await client.post(
                                f"/api/v1/inference/{info['model_id']}/binary",
                                headers={
                                    **auth_hdr,
                                    "Content-Type": "application/octet-stream",
                                    "Accept": "application/octet-stream",
                                    "X-Tensor-Shape": "1,3,224,224",
                                    "X-Tensor-DType": "float32",
                                    "X-Tensor-Byte-Order": "little",
                                    "X-Deployment-Id": active_deps[key],
                                },
                                content=raw_bytes_list[idx],
                            )
                            el = (time.perf_counter() - ts) * 1000.0
                            if r.status_code in {429, 503}:
                                rejected += 1
                                return
                            if r.status_code == 504:
                                timeouts += 1
                                return
                            if r.status_code != 200:
                                errors += 1
                                return
                            out = np.frombuffer(r.content, dtype="<f4")
                            lats.append(el)
                            bs_v = int(r.headers.get("x-batch-size", "1"))
                            qw_v = float(
                                r.headers.get("x-batch-queue-wait-ms")
                                or r.headers.get("x-queue-wait-ms", "0")
                            )
                            ex_v = float(r.headers.get("x-model-exec-ms", "0"))
                            wk_v = float(r.headers.get("x-worker-total-ms", "0"))
                            rt_v = float(r.headers.get("x-runtime-total-ms", "0"))
                            batch_sizes.append(bs_v)
                            q_waits.append(qw_v)
                            exec_ms.append(ex_v)
                            worker_ms.append(wk_v)
                            rt_ms.append(rt_v)
                            ipc_host_ms.append(max(0.0, rt_v - qw_v - wk_v))
                            ref = ref_logits[arch][idx]
                            if int(np.argmax(out)) == int(np.argmax(ref)):
                                top1_hits += 1
                            max_err = max(max_err, float(np.max(np.abs(out - ref))))
                        except httpx.TimeoutException:
                            timeouts += 1
                        except Exception:
                            errors += 1

                await asyncio.gather(*[_one(i) for i in range(n_req)])
                elapsed_s = max(1e-6, time.perf_counter() - t0)
                stop_poll.set()
                await poller

                ps_r = await client.get("/_bench/pool-stats")
                pool_stats = ps_r.json() if ps_r.status_code == 200 else {}
                ok_n = len(lats)
                bs_dist = {str(k): v for k, v in sorted(Counter(batch_sizes).items())}
                row = {
                    "model_key": key,
                    "arch": arch,
                    "backend": info["backend"],
                    "concurrency": c,
                    "trial": trial,
                    "submitted": n_req,
                    "succeeded": ok_n,
                    "errors": errors,
                    "timeouts": timeouts,
                    "rejected": rejected,
                    "rps": round(ok_n / elapsed_s, 2),
                    "images_per_sec": round(ok_n / elapsed_s, 2),
                    "latency_p50_ms": _pct(lats, 50),
                    "latency_p95_ms": _pct(lats, 95),
                    "latency_p99_ms": _pct(lats, 99),
                    "mean_batch_size": _mean([float(b) for b in batch_sizes]),
                    "batch_size_dist": bs_dist,
                    "queue_wait_p50_ms": _pct(q_waits, 50),
                    "model_exec_p50_ms": _pct(exec_ms, 50),
                    "worker_total_p50_ms": _pct(worker_ms, 50),
                    "runtime_total_p50_ms": _pct(rt_ms, 50),
                    "ipc_host_overhead_p50_ms": _pct(ipc_host_ms, 50),
                    "db_pool_acquire_p50_ms": pool_stats.get("acquire_p50_ms"),
                    "db_pool_acquire_p95_ms": pool_stats.get("acquire_p95_ms"),
                    "db_pool_acquire_p99_ms": pool_stats.get("acquire_p99_ms"),
                    "db_pool_hold_p50_ms": pool_stats.get("hold_p50_ms"),
                    "db_pool_hold_p95_ms": pool_stats.get("hold_p95_ms"),
                    "db_pool_peak_checked_out": pool_stats.get("peak_checked_out"),
                    "db_pool_timeouts": pool_stats.get("total_timeouts"),
                    "gpu_util_mean_pct": _mean(gpu_utils) if gpu_utils else None,
                    "vram_used_max_mib": max(gpu_mems) if gpu_mems else None,
                    "top1_agree": round(top1_hits / max(1, ok_n), 4),
                    "max_abs_err": float(f"{max_err:.3e}"),
                }
                print(
                    f"  c={c:2d} t={trial} {key:21s}: {row['rps']:6.2f} rps "
                    f"P50={row['latency_p50_ms']:6.2f}ms P99={row['latency_p99_ms']:6.2f}ms "
                    f"avgBS={row['mean_batch_size']:5.2f} err={errors} rej={rejected} "
                    f"dbP95={row['db_pool_acquire_p95_ms']}ms",
                    flush=True,
                )
                return row

            for c in HTTP_CONCURRENCIES:
                for trial in range(HTTP_TRIALS):
                    # Rotate order across trials to neutralize thermal drift bias
                    order = ["resnet18_pytorch", "resnet18_onnxruntime", "resnet50_pytorch"]
                    if trial % 2 == 1:
                        order = ["resnet18_onnxruntime", "resnet18_pytorch", "resnet50_pytorch"]
                    for key in order:
                        rows.append(await _bench_one_trial(key, c, trial))

            for dep_id in active_deps.values():
                await client.post(f"/api/v1/deployments/{dep_id}/stop", headers=auth_hdr, json={})
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        Path(cfg_path).unlink(missing_ok=True)  # noqa: ASYNC240

    return {
        "rate_limit_config_benchmark_only": {
            "rate_limit_login_per_min": 500,
            "rate_limit_api_per_min": 50000,
            "rate_limit_inference_per_min": 500000,
            "note": "Isolated benchmark subprocess only; production defaults unchanged.",
        },
        "batching_config": {
            "enabled": True,
            "max_batch_size": 32,
            "preferred_batch_sizes": [4, 8, 16, 32],
            "max_queue_delay_ms": 2.0,
            "max_in_flight_batches": 4,
        },
        "eligibility_checks": eligibility_checks,
        "trials": rows,
        "ineligible_note": (
            "resnet50 onnxruntime CUDA EXHAUSTIVE failed combined_v1 at BS=1 and BS=2 "
            "(cuDNN FE plan error with use_tf32=0); STANDARD BS=1 deployment and HTTP "
            "BS=1 requests are explicitly rejected and excluded from STANDARD HTTP claims."
        ),
    }


async def _run_dynamic_batching_investigation() -> dict[str, Any]:
    print("\n=== 2. DYNAMIC BATCHING REGRESSION INVESTIGATION (5x alternating) ===", flush=True)
    bcfg = BatchingConfig(
        enabled=True,
        max_batch_size=32,
        preferred_batch_sizes=(4, 8, 16, 32),
        max_queue_delay_ms=2.0,
        max_queue_requests=256,
        max_in_flight_batches=4,
    )
    n_req = 256
    conc = 16
    results: dict[str, Any] = {}

    for arch in ("resnet50", "resnet18"):
        print(
            f"\n  --- {arch} (c={conc}, N={n_req}, {BATCHING_REPS} alternating reps) ---",
            flush=True,
        )
        gen = torch.Generator().manual_seed(42)
        arr = np.ascontiguousarray(
            torch.randn((1, 3, 224, 224), generator=gen, dtype=torch.float32).numpy(), dtype="<f4"
        )
        pl = TensorPayload(
            name="input", shape=(1, 3, 224, 224), dtype=TensorDType.FLOAT32, data=arr.tobytes()
        )

        modes = (
            ("pytorch_cuda", BackendType.PYTORCH, False),
            ("ort_cuda_std", BackendType.ONNXRUNTIME, False),
            ("ort_cuda_iobind", BackendType.ONNXRUNTIME, True),
        )
        rt = RuntimeManager(batching_config=bcfg)
        rt.start()
        try:
            specs: dict[str, ModelSpec] = {}
            for label, bt, iob in modes:
                sp = _make_spec(
                    arch, bt, DeviceKind.CUDA, model_id=f"db-{arch}-{label}", io_binding=iob
                )
                rt.load_model(sp)
                specs[label] = sp
                # Warmup batched execution path
                await asyncio.gather(
                    *[
                        rt.async_infer(
                            InferenceRequest(
                                request_id=f"w-{arch}-{label}-{i}",
                                model=sp.identity,
                                tensor=pl,
                                execution_mode=ExecutionMode.EXPERIMENTAL,
                            )
                        )
                        for i in range(16)
                    ]
                )

            rep_rows: list[dict[str, Any]] = []
            for rep in range(BATCHING_REPS):
                order = list(modes)
                if rep % 2 == 1:
                    order.reverse()
                for label, _bt, _iob in order:
                    sp = specs[label]
                    sem = asyncio.Semaphore(conc)
                    q_ms: list[float] = []
                    ip_ms: list[float] = []
                    h2d_ms: list[float] = []
                    ex_ms: list[float] = []
                    d2h_ms: list[float] = []
                    op_ms: list[float] = []
                    wk_ms: list[float] = []
                    tot_ms: list[float] = []
                    ipc_ms: list[float] = []
                    bss: list[int] = []
                    batch_seen: dict[str, tuple[int, float, float, float, float, float, float]] = {}

                    t0 = time.perf_counter()

                    async def _one(
                        i: int,
                        _sem: asyncio.Semaphore = sem,
                        _rt: RuntimeManager = rt,
                        _arch: str = arch,
                        _label: str = label,
                        _rep: int = rep,
                        _sp: ModelSpec = sp,
                        _pl: TensorPayload = pl,
                        _q: list[float] = q_ms,
                        _ip: list[float] = ip_ms,
                        _h2d: list[float] = h2d_ms,
                        _ex: list[float] = ex_ms,
                        _d2h: list[float] = d2h_ms,
                        _op: list[float] = op_ms,
                        _wk: list[float] = wk_ms,
                        _tot: list[float] = tot_ms,
                        _ipc: list[float] = ipc_ms,
                        _bss: list[int] = bss,
                        _seen: dict[
                            str, tuple[int, float, float, float, float, float, float]
                        ] = batch_seen,
                    ) -> None:
                        async with _sem:
                            resp = await _rt.async_infer(
                                InferenceRequest(
                                    request_id=f"b-{_arch}-{_label}-{_rep}-{i}",
                                    model=_sp.identity,
                                    tensor=_pl,
                                    execution_mode=ExecutionMode.EXPERIMENTAL,
                                )
                            )
                        tm = resp.timing
                        qw = float(
                            resp.batch_queue_wait_ms
                            if resp.batch_queue_wait_ms is not None
                            else tm.queue_wait_ms
                        )
                        _q.append(qw)
                        _ip.append(tm.input_prep_ms)
                        _h2d.append(tm.h2d_transfer_ms)
                        _ex.append(tm.model_exec_ms)
                        _d2h.append(tm.d2h_transfer_ms)
                        _op.append(tm.output_prep_ms)
                        _wk.append(tm.worker_total_ms)
                        _tot.append(tm.total_ms)
                        _ipc.append(max(0.0, tm.total_ms - qw - tm.worker_total_ms))
                        _bss.append(resp.batch_size)
                        bid = resp.batch_id or f"s-{i}"
                        if bid not in _seen:
                            _seen[bid] = (
                                resp.batch_size,
                                tm.input_prep_ms,
                                tm.h2d_transfer_ms,
                                tm.model_exec_ms,
                                tm.d2h_transfer_ms,
                                tm.output_prep_ms,
                                tm.worker_total_ms,
                            )

                    await asyncio.gather(*[_one(i) for i in range(n_req)])
                    el = max(1e-6, time.perf_counter() - t0)
                    rps = round(n_req / el, 2)
                    b_vals = list(batch_seen.values())
                    row = {
                        "rep": rep,
                        "mode": label,
                        "rps": rps,
                        "batches": len(b_vals),
                        "mean_bs": _mean([float(x) for x in bss]),
                        "bs_dist": {str(k): v for k, v in sorted(Counter(bss).items())},
                        "queue_wait_p50_ms": _pct(q_ms, 50),
                        "batch_input_prep_mean_ms": _mean([x[1] for x in b_vals]),
                        "batch_h2d_mean_ms": _mean([x[2] for x in b_vals]),
                        "batch_exec_mean_ms": _mean([x[3] for x in b_vals]),
                        "batch_d2h_mean_ms": _mean([x[4] for x in b_vals]),
                        "batch_output_prep_mean_ms": _mean([x[5] for x in b_vals]),
                        "batch_worker_total_mean_ms": _mean([x[6] for x in b_vals]),
                        "runtime_total_p50_ms": _pct(tot_ms, 50),
                        "ipc_host_overhead_p50_ms": _pct(ipc_ms, 50),
                    }
                    rep_rows.append(row)
                    print(
                        f"    rep={rep} {label:16s}: {rps:6.2f} rps "
                        f"avgBS={row['mean_bs']:5.2f} q={row['queue_wait_p50_ms']:5.2f} "
                        f"inP={row['batch_input_prep_mean_ms']:4.2f} "
                        f"h2d={row['batch_h2d_mean_ms']:4.2f} "
                        f"exec={row['batch_exec_mean_ms']:5.2f} "
                        f"d2h={row['batch_d2h_mean_ms']:4.2f} "
                        f"wk={row['batch_worker_total_mean_ms']:5.2f} "
                        f"ipc={row['ipc_host_overhead_p50_ms']:5.2f}",
                        flush=True,
                    )

            summary: dict[str, Any] = {}
            for label, _bt, _iob in modes:
                sub = [r for r in rep_rows if r["mode"] == label]
                rps_vals = [float(r["rps"]) for r in sub]
                summary[label] = {
                    "rps_mean": round(statistics.mean(rps_vals), 2),
                    "rps_std": round(statistics.stdev(rps_vals), 2),
                    "rps_min": min(rps_vals),
                    "rps_max": max(rps_vals),
                    "mean_bs": _mean([float(r["mean_bs"]) for r in sub]),
                    "queue_wait_p50_ms": _mean([float(r["queue_wait_p50_ms"]) for r in sub]),
                    "batch_input_prep_mean_ms": _mean(
                        [float(r["batch_input_prep_mean_ms"]) for r in sub]
                    ),
                    "batch_h2d_mean_ms": _mean([float(r["batch_h2d_mean_ms"]) for r in sub]),
                    "batch_exec_mean_ms": _mean([float(r["batch_exec_mean_ms"]) for r in sub]),
                    "batch_d2h_mean_ms": _mean([float(r["batch_d2h_mean_ms"]) for r in sub]),
                    "batch_output_prep_mean_ms": _mean(
                        [float(r["batch_output_prep_mean_ms"]) for r in sub]
                    ),
                    "batch_worker_total_mean_ms": _mean(
                        [float(r["batch_worker_total_mean_ms"]) for r in sub]
                    ),
                    "ipc_host_overhead_p50_ms": _mean(
                        [float(r["ipc_host_overhead_p50_ms"]) for r in sub]
                    ),
                }
            results[arch] = {"summary": summary, "reps": rep_rows}
        finally:
            rt.shutdown()
    return results


def _run_memory_lifecycle_audit() -> dict[str, Any]:
    print(
        "\n=== 3. GPU MEMORY LIFECYCLE AUDIT (20x R18 + 5x R50 + coexistence + crash) ===",
        flush=True,
    )
    gen = torch.Generator().manual_seed(42)
    arr1 = np.ascontiguousarray(
        torch.randn((1, 3, 224, 224), generator=gen, dtype=torch.float32).numpy(), dtype="<f4"
    )
    pl1 = TensorPayload(
        name="input", shape=(1, 3, 224, 224), dtype=TensorDType.FLOAT32, data=arr1.tobytes()
    )

    rt = RuntimeManager()
    rt.start()
    try:
        caps_pt = rt.get_hardware_capabilities(probe_cuda=True, backend="pytorch")
        caps_ort = rt.get_hardware_capabilities(probe_cuda=True, backend="onnxruntime")
        profile_identity_check = {
            "pytorch_backend_version": caps_pt.backend_version,
            "pytorch_gpu_alloc_reported": caps_pt.gpu_allocated_mib,
            "ort_backend_version": caps_ort.backend_version,
            "ort_gpu_alloc_reported": caps_ort.gpu_allocated_mib,
            "ort_gpu_reserved_reported": caps_ort.gpu_reserved_mib,
            "no_pt_alloc_attribution_to_ort": (
                caps_ort.gpu_allocated_mib is None and caps_ort.gpu_reserved_mib is None
            ),
            "distinct_backend_versions": caps_pt.backend_version != caps_ort.backend_version,
        }
        print(f"  Profile/Cap check: {profile_identity_check}", flush=True)

        # Conservative estimate check
        r50_size = (ONNX_DIR / "resnet50_fp32.onnx").stat().st_size
        est_bs1 = estimate_required_memory_mib(
            architecture="resnet50",
            device_type="cuda",
            precision="fp32",
            artifact_size_bytes=r50_size,
            max_batch_size=1,
        )
        est_bs32 = estimate_required_memory_mib(
            architecture="resnet50",
            device_type="cuda",
            precision="fp32",
            artifact_size_bytes=r50_size,
            max_batch_size=32,
        )
        fallback_check = {
            "r50_onnx_bytes": r50_size,
            "conservative_est_bs1_mib": est_bs1,
            "conservative_est_bs32_mib": est_bs32,
            "raw_fallback_bs32_bytes": compute_conservative_fallback_bytes(
                architecture="resnet50",
                device_type="cuda",
                precision="fp32",
                artifact_size_bytes=r50_size,
                max_batch_size=32,
            ),
        }

        # 20 load/warmup/infer/unload cycles for resnet18 ORT CUDA
        r18_cycles: list[dict[str, Any]] = []
        base_nvml = _nvml_sample()["vram_used_mib"]
        for cyc in range(20):
            sp = _make_spec(
                "resnet18",
                BackendType.ONNXRUNTIME,
                DeviceKind.CUDA,
                model_id=f"cyc18-{cyc}",
                warmup=2,
            )
            st = rt.load_model(sp)
            after_load = _nvml_sample()["vram_used_mib"]
            resp = rt.infer(
                InferenceRequest(
                    request_id=f"cyc18-req-{cyc}",
                    model=sp.identity,
                    tensor=pl1,
                    execution_mode=ExecutionMode.EXPERIMENTAL,
                )
            )
            after_infer = _nvml_sample()["vram_used_mib"]
            mem = st.memory
            rt.unload_model(sp.identity)
            after_unload = _nvml_sample()["vram_used_mib"]
            r18_cycles.append(
                {
                    "cycle": cyc + 1,
                    "after_load_vram_mib": after_load,
                    "after_infer_vram_mib": after_infer,
                    "after_unload_vram_mib": after_unload,
                    "worker_rss_mib": mem.cpu_rss_mib if mem else None,
                    "ort_reports_pt_alloc": (mem.gpu_allocated_mib if mem else None) is not None,
                    "exec_ms": resp.timing.model_exec_ms,
                }
            )
        d18 = round(
            (r18_cycles[-1]["after_unload_vram_mib"] or 0)
            - (r18_cycles[0]["after_unload_vram_mib"] or 0),
            2,
        )
        print(
            f"  R18 20 cycles: base={base_nvml} MiB, "
            f"c1_u={r18_cycles[0]['after_unload_vram_mib']}, "
            f"c20_u={r18_cycles[-1]['after_unload_vram_mib']}, delta={d18} MiB",
            flush=True,
        )

        # 5 load/warmup/infer/unload cycles for resnet50 ORT CUDA
        r50_cycles: list[dict[str, Any]] = []
        for cyc in range(5):
            sp = _make_spec(
                "resnet50",
                BackendType.ONNXRUNTIME,
                DeviceKind.CUDA,
                model_id=f"cyc50-{cyc}",
                warmup=1,
            )
            st = rt.load_model(sp)
            after_load = _nvml_sample()["vram_used_mib"]
            rt.infer(
                InferenceRequest(
                    request_id=f"cyc50-req-{cyc}",
                    model=sp.identity,
                    tensor=pl1,
                    execution_mode=ExecutionMode.EXPERIMENTAL,
                )
            )
            after_infer = _nvml_sample()["vram_used_mib"]
            rt.unload_model(sp.identity)
            after_unload = _nvml_sample()["vram_used_mib"]
            r50_cycles.append(
                {
                    "cycle": cyc + 1,
                    "after_load_vram_mib": after_load,
                    "after_infer_vram_mib": after_infer,
                    "after_unload_vram_mib": after_unload,
                    "worker_rss_mib": st.memory.cpu_rss_mib if st.memory else None,
                }
            )
        d50 = round(
            (r50_cycles[-1]["after_unload_vram_mib"] or 0)
            - (r50_cycles[0]["after_unload_vram_mib"] or 0),
            2,
        )
        print(
            f"  R50 5 cycles: c1_u={r50_cycles[0]['after_unload_vram_mib']}, "
            f"c5_u={r50_cycles[-1]['after_unload_vram_mib']}, delta={d50} MiB",
            flush=True,
        )

        # Concurrent PyTorch + ORT residency inside the single worker
        sp_pt = _make_spec("resnet18", BackendType.PYTORCH, DeviceKind.CUDA, model_id="co-pt")
        sp_ort = _make_spec("resnet18", BackendType.ONNXRUNTIME, DeviceKind.CUDA, model_id="co-ort")
        st_pt = rt.load_model(sp_pt)
        st_ort = rt.load_model(sp_ort)
        o_pt = rt.infer(
            InferenceRequest(
                request_id="co-pt-1",
                model=sp_pt.identity,
                tensor=pl1,
                execution_mode=ExecutionMode.EXPERIMENTAL,
            )
        )
        o_ort = rt.infer(
            InferenceRequest(
                request_id="co-ort-1",
                model=sp_ort.identity,
                tensor=pl1,
                execution_mode=ExecutionMode.EXPERIMENTAL,
            )
        )
        a_pt = np.frombuffer(o_pt.output.data, dtype=np.float32)
        a_ort = np.frombuffer(o_ort.output.data, dtype=np.float32)
        co_max_abs = float(np.max(np.abs(a_pt - a_ort)))
        co_vram = _nvml_sample()["vram_used_mib"]
        coexistence = {
            "pt_gpu_alloc_mib": st_pt.memory.gpu_allocated_mib if st_pt.memory else None,
            "ort_gpu_alloc_mib": st_ort.memory.gpu_allocated_mib if st_ort.memory else None,
            "ort_gpu_reserved_mib": st_ort.memory.gpu_reserved_mib if st_ort.memory else None,
            "co_resident_vram_mib": co_vram,
            "top1_agree": bool(int(np.argmax(a_pt)) == int(np.argmax(a_ort))),
            "max_abs_diff": co_max_abs,
        }
        print(f"  Coexistence PT+ORT: {coexistence}", flush=True)
        rt.unload_model(sp_pt.identity)
        rt.unload_model(sp_ort.identity)

        # Worker crash recovery with ORT CUDA
        pid_before = rt.health_check().worker_pid
        if pid_before is None:
            raise RuntimeError("Worker PID missing before crash recovery test.")
        os.kill(pid_before, 9)
        time.sleep(0.5)
        rt.restart_worker()
        rt.load_model(sp_ort)
        pid_after = rt.health_check().worker_pid
        o_rec = rt.infer(
            InferenceRequest(
                request_id="rec-ort-1",
                model=sp_ort.identity,
                tensor=pl1,
                execution_mode=ExecutionMode.EXPERIMENTAL,
            )
        )
        a_rec = np.frombuffer(o_rec.output.data, dtype=np.float32)
        recovery = {
            "pid_before": pid_before,
            "pid_after": pid_after,
            "restarted": pid_before != pid_after,
            "max_abs_diff_vs_pre_crash": float(np.max(np.abs(a_rec - a_ort))),
            "worker_restarts": rt.health_check().worker_restarts,
        }
        print(f"  Worker crash recovery: {recovery}", flush=True)
        rt.unload_model(sp_ort.identity)

        # Backend-specific profile key check
        pk_pt = ModelMemoryProfileKey(
            architecture="resnet18",
            artifact_sha256="a" * 64,
            backend="pytorch",
            backend_version=caps_pt.backend_version,
            device_type="cuda",
            device_hardware_identity="RTX",
            gpu_architecture="RTX",
            precision="fp32",
            input_shape=(1, 3, 224, 224),
            input_dtype="float32",
            batch_size=1,
            allow_tf32=False,
        )
        pk_ort = ModelMemoryProfileKey(
            architecture="resnet18",
            artifact_sha256="a" * 64,
            backend="onnxruntime",
            backend_version=caps_ort.backend_version,
            device_type="cuda",
            device_hardware_identity="RTX",
            gpu_architecture="RTX",
            precision="fp32",
            input_shape=(1, 3, 224, 224),
            input_dtype="float32",
            batch_size=1,
            allow_tf32=False,
        )
        return {
            "baseline_vram_mib": base_nvml,
            "profile_identity_check": profile_identity_check,
            "profile_keys_distinct": pk_pt != pk_ort,
            "conservative_fallback_check": fallback_check,
            "resnet18_20_cycles": r18_cycles,
            "resnet50_5_cycles": r50_cycles,
            "coexistence_pt_ort": coexistence,
            "worker_crash_recovery": recovery,
        }
    finally:
        rt.shutdown()


async def _main() -> None:
    db_url = os.environ["INFERGRID_DATABASE_URL"]
    redis_url = os.environ["INFERGRID_REDIS_URL"]
    hw = asdict(collect_hardware_environment())

    gen = torch.Generator().manual_seed(42)
    np_inputs = [
        torch.randn((1, 3, 224, 224), generator=gen, dtype=torch.float32).numpy() for _ in range(4)
    ]
    ref_logits: dict[str, list[np.ndarray[Any, Any]]] = {"resnet18": [], "resnet50": []}
    for arch, ctor in (
        ("resnet18", lambda: resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)),
        ("resnet50", lambda: resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)),
    ):
        m = ctor().eval()
        with torch.inference_mode():
            for arr in np_inputs:
                ref_logits[arch].append(m(torch.from_numpy(arr)).numpy().reshape(-1))
        del m

    with tempfile.TemporaryDirectory(prefix="infergrid_p91_") as tmp:
        tmp_p = Path(tmp)
        store_root = tmp_p / "artifact_store"
        weights_dir = tmp_p / "weights"
        store_root.mkdir()
        weights_dir.mkdir()

        seeded = await _seed_http_models(db_url, store_root, weights_dir)
        http_res = await _run_http_benchmark(
            db_url=db_url,
            redis_url=redis_url,
            store_root=store_root,
            seeded=seeded,
            np_inputs=np_inputs,
            ref_logits=ref_logits,
        )

    batch_res = await _run_dynamic_batching_investigation()
    mem_res = _run_memory_lifecycle_audit()

    report = {
        "timestamp_utc": datetime.now(tz=UTC).isoformat(),
        "hardware": hw,
        "http_binary_benchmark": http_res,
        "dynamic_batching_investigation": batch_res,
        "memory_lifecycle_audit": mem_res,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")  # noqa: ASYNC240
    print(f"\nSaved Phase 9.1 validation report to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    asyncio.run(_main())
