"""Phase 7.1 controlled pipelining, low-concurrency timing breakdown & authenticated HTTP benchmark.

Uses isolated benchmark-only rate limits and disposable PostgreSQL/Redis test state.
Never modifies production defaults or historical Phase 2/2.5/6.5/7 results.
Outputs raw JSON to gitignored ``benchmarks/results/phase-07/http_and_pipeline.json``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import tempfile
import threading
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

import httpx
import numpy as np
import torch
import uvicorn
from backend.api.app import create_app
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
from backend.registry.contracts import (
    ArtifactFormat,
    ValidationOutcome,
    VersionStatus,
)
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
from engine.runtime.manager import RuntimeManager
from torchvision.models import ResNet18_Weights, ResNet50_Weights, resnet18, resnet50

OUT_PATH = Path("benchmarks/results/phase-07/http_and_pipeline.json")
BENCH_JWT_SECRET = "benchmark-ephemeral-secret-key-at-least-32-chars!"  # noqa: S105
BENCH_EMAIL = "bench-p71@infergrid.local"
BENCH_PASSWORD = "BenchPassword123!"  # noqa: S105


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


def _model_spec(arch: str, max_batch_size: int, instance_id: str) -> ModelSpec:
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
                requested=PrecisionKind.FP32,
                execution_mode=ExecutionMode.STANDARD,
                allow_tf32=False,
            ),
            warmup_iterations=3,
            use_pretrained=True,
            seed=42,
        ),
    )


def _make_tensors(count: int, seed: int = 42) -> tuple[list[TensorPayload], list[list[float]]]:
    gen = torch.Generator().manual_seed(seed)
    payloads: list[TensorPayload] = []
    lists: list[list[float]] = []
    for _ in range(count):
        t = torch.randn((1, 3, 224, 224), generator=gen, dtype=torch.float32)
        arr = t.contiguous().numpy()
        payloads.append(
            TensorPayload(
                name="input",
                shape=(1, 3, 224, 224),
                dtype=TensorDType.FLOAT32,
                data=arr.tobytes(),
            )
        )
        lists.append(arr.reshape(-1).tolist())
    return payloads, lists


async def _run_direct_case(
    rt: RuntimeManager,
    spec: ModelSpec,
    payloads: list[TensorPayload],
    *,
    concurrency: int,
    total_requests: int,
    warmup: int,
    tag: str,
) -> dict[str, Any]:
    await asyncio.gather(
        *[
            rt.async_infer(
                InferenceRequest(
                    request_id=f"{tag}-w-{i}",
                    model=spec.identity,
                    tensor=payloads[i % len(payloads)],
                )
            )
            for i in range(warmup)
        ]
    )
    sem = asyncio.Semaphore(concurrency)
    lats: list[float] = []
    q_waits: list[float] = []
    ipc_ms: list[float] = []
    h2d_ms: list[float] = []
    exec_ms: list[float] = []
    d2h_ms: list[float] = []
    worker_ms: list[float] = []
    batch_sizes: list[int] = []
    errors = 0

    t0 = time.perf_counter()

    async def _one(i: int) -> None:
        nonlocal errors
        async with sem:
            s0 = time.perf_counter()
            try:
                resp = await rt.async_infer(
                    InferenceRequest(
                        request_id=f"{tag}-{i}",
                        model=spec.identity,
                        tensor=payloads[i % len(payloads)],
                    ),
                    timeout_s=30.0,
                )
                lats.append((time.perf_counter() - s0) * 1000.0)
                q_waits.append(
                    resp.batch_queue_wait_ms
                    if resp.batch_queue_wait_ms is not None
                    else resp.timing.queue_wait_ms
                )
                ipc_ms.append(resp.timing.ipc_overhead_ms)
                h2d_ms.append(resp.timing.h2d_transfer_ms)
                exec_ms.append(resp.timing.model_exec_ms)
                d2h_ms.append(resp.timing.d2h_transfer_ms)
                worker_ms.append(resp.timing.worker_total_ms)
                batch_sizes.append(resp.batch_size)
            except Exception:
                errors += 1

    await asyncio.gather(*[_one(i) for i in range(total_requests)])
    elapsed_s = max(1e-6, time.perf_counter() - t0)
    return {
        "tag": tag,
        "concurrency": concurrency,
        "completed": len(lats),
        "errors": errors,
        "samples_per_sec": round(len(lats) / elapsed_s, 2),
        "latency_p50_ms": _pct(lats, 50),
        "latency_p95_ms": _pct(lats, 95),
        "latency_p99_ms": _pct(lats, 99),
        "queue_wait_mean_ms": _mean(q_waits),
        "ipc_overhead_mean_ms": _mean(ipc_ms),
        "h2d_mean_ms": _mean(h2d_ms),
        "model_exec_mean_ms": _mean(exec_ms),
        "d2h_mean_ms": _mean(d2h_ms),
        "worker_total_mean_ms": _mean(worker_ms),
        "mean_effective_batch_size": _mean([float(b) for b in batch_sizes]),
    }


async def _run_controlled_pipelining(payloads: list[TensorPayload]) -> dict[str, Any]:
    out: dict[str, Any] = {"pipelining": [], "low_concurrency_profile": []}

    # Controlled max_in_flight_batches=1 vs 4 on R18 & R50 at c=16, 32
    for arch, mbs in (("resnet18", 16), ("resnet50", 16)):
        for in_flight in (1, 4):
            spec = _model_spec(arch, mbs, f"pipe-{arch}-{in_flight}")
            rt = RuntimeManager(
                max_queue_size=64,
                batching_config=BatchingConfig(
                    enabled=True,
                    max_batch_size=mbs,
                    preferred_batch_sizes=(4, 8, 16),
                    max_queue_delay_ms=2.0,
                    max_in_flight_batches=in_flight,
                ),
            )
            rt.start()
            try:
                rt.load_model(spec)
                for c in (16, 32):
                    n_req = 128 if arch == "resnet18" else 64
                    row = await _run_direct_case(
                        rt,
                        spec,
                        payloads,
                        concurrency=c,
                        total_requests=n_req,
                        warmup=8,
                        tag=f"{arch}-if{in_flight}-c{c}",
                    )
                    row["architecture"] = arch
                    row["max_in_flight_batches"] = in_flight
                    out["pipelining"].append(row)
                    print(
                        f"  [pipe] {arch} if={in_flight} c={c:2d}: "
                        f"{row['samples_per_sec']:6.1f} sps  P50={row['latency_p50_ms']:5.2f}ms  "
                        f"P99={row['latency_p99_ms']:5.2f}ms"
                        f"  ipc={row['ipc_overhead_mean_ms']:5.2f}ms"
                        f"  exec={row['model_exec_mean_ms']:5.2f}ms"
                        f"  avgBS={row['mean_effective_batch_size']}"
                    )
            finally:
                if rt.batch_scheduler is not None:
                    await rt.batch_scheduler.shutdown()
                rt.shutdown()

    # Low-concurrency (c=1) delay 0, 1, 2 ms vs sequential with stage timings
    for arch in ("resnet18", "resnet50"):
        for mode, dms in (("seq", None), ("dyn", 0.0), ("dyn", 1.0), ("dyn", 2.0)):
            spec = _model_spec(arch, 16, f"lc-{arch}-{mode}-{dms}")
            bcfg = (
                BatchingConfig(enabled=False)
                if mode == "seq"
                else BatchingConfig(
                    enabled=True,
                    max_batch_size=16,
                    preferred_batch_sizes=(4, 8, 16),
                    max_queue_delay_ms=float(dms or 0.0),
                )
            )
            rt = RuntimeManager(max_queue_size=32, batching_config=bcfg)
            rt.start()
            try:
                rt.load_model(spec)
                row = await _run_direct_case(
                    rt,
                    spec,
                    payloads,
                    concurrency=1,
                    total_requests=32,
                    warmup=8,
                    tag=f"lc-{arch}-{mode}-{dms}",
                )
                row["architecture"] = arch
                row["mode"] = mode
                row["delay_ms"] = dms
                out["low_concurrency_profile"].append(row)
                print(
                    f"  [c=1] {arch} {mode} d={dms}: {row['samples_per_sec']:5.1f} sps  "
                    f"P50={row['latency_p50_ms']:5.2f}ms  q={row['queue_wait_mean_ms']:4.2f}ms  "
                    f"ipc={row['ipc_overhead_mean_ms']:4.2f}ms  h2d={row['h2d_mean_ms']:4.2f}ms  "
                    f"exec={row['model_exec_mean_ms']:4.2f}ms  d2h={row['d2h_mean_ms']:4.2f}ms"
                )
            finally:
                if rt.batch_scheduler is not None:
                    await rt.batch_scheduler.shutdown()
                rt.shutdown()

    return out


async def _seed_http_env(
    db_url: str,
    store_root: Path,
    weights_dir: Path,
) -> tuple[str, dict[str, tuple[UUID, UUID, str]]]:
    """Seed admin user, canonical ResNet-18/50 state_dicts, versions, artifacts & validations."""
    eng = create_engine_from_settings(DatabaseSettings(database_url=db_url))
    sf = create_session_factory(eng)
    store = LocalArtifactStore(store_root)
    seeded: dict[str, tuple[UUID, UUID, str]] = {}

    try:
        # Export canonical PyTorch state_dicts (preserves all num_batches_tracked buffers).
        specs_info = (
            ("resnet18", lambda: resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)),
            ("resnet50", lambda: resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)),
        )
        # Query real GPU identity once via RuntimeManager.
        rt_probe = RuntimeManager()
        rt_probe.start()
        try:
            caps = rt_probe.get_hardware_capabilities(probe_cuda=True)
            hw_id = caps.device_hardware_identity or "unknown-cuda"
            backend_ver = caps.backend_version
        finally:
            rt_probe.shutdown()

        async with session_scope(sf) as session:
            user = UserORM(
                email=BENCH_EMAIL,
                display_name="Phase 7.1 Bench Admin",
                password_hash=hash_password(BENCH_PASSWORD),
                role="admin",
                is_active=True,
            )
            session.add(user)
            await session.flush()

            reg = ModelRegistryService(SqlAlchemyRegistryRepository(session), store)
            for arch, ctor in specs_info:
                ckpt_path = weights_dir / f"{arch}_canonical.pt"
                if not ckpt_path.exists():
                    m_obj = ctor().eval()
                    torch.save(m_obj.state_dict(), ckpt_path)
                    del m_obj
                model = await reg.register_model(
                    name=f"p71-{arch}",
                    description=f"Phase 7.1 HTTP bench {arch}",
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
                    output_schema={"name": "output", "shape": [-1, 1000], "dtype": "float32"},
                )
                art = await reg.register_artifact(
                    version_id=ver.id,
                    source_path=ckpt_path,
                    artifact_format=ArtifactFormat.PYTORCH_STATE_DICT,
                )
                for bs in (1, 2, 4, 8, 16, 32):
                    await reg.record_validation_evidence(
                        artifact=art,
                        backend="pytorch",
                        backend_version=backend_ver,
                        device_type="cuda",
                        device_hardware_identity=hw_id,
                        precision="fp32",
                        batch_size=bs,
                        input_signature="(-1,3,224,224):float32",
                        validation_policy_version="combined_v1",
                        numerical_metrics={"source": "phase71_bench_seed"},
                        validation_status=ValidationOutcome.VALIDATED_PASS,
                    )
                await reg.transition_version_status(
                    version_id=ver.id, target=VersionStatus.VALIDATING
                )
                await reg.transition_version_status(version_id=ver.id, target=VersionStatus.READY)
                seeded[arch] = (model.id, art.id, art.sha256_digest)
        return hw_id, seeded
    finally:
        await eng.dispose()


def _start_uvicorn_server(settings: Settings, port: int) -> tuple[uvicorn.Server, threading.Thread]:
    app = create_app(settings=settings)
    cfg = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(cfg)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 90.0
    while time.monotonic() < deadline:
        with contextlib.suppress(httpx.HTTPError):
            r = httpx.get(f"http://127.0.0.1:{port}/health", timeout=1.0)
            if r.status_code == 200:
                return server, thread
        time.sleep(0.25)
    raise RuntimeError(f"Uvicorn server failed to start on port {port}.")


async def _run_http_mode(
    *,
    db_url: str,
    redis_url: str,
    store_root: Path,
    seeded: dict[str, tuple[UUID, UUID, str]],
    port: int,
    batching_enabled: bool,
    tensor_lists: list[list[float]],
    ref_logits_by_arch: dict[str, list[np.ndarray[Any, Any]]],
) -> list[dict[str, Any]]:
    settings = Settings(
        environment=AppEnvironment.TESTING,
        log_level=LogLevel.WARNING,
        database_url=db_url,
        redis_url=redis_url,
        jwt_secret=BENCH_JWT_SECRET,
        artifact_store_root=str(store_root),
        inference_enabled=True,
        deployment_manager_enabled=True,
        deployment_reconcile_on_startup=False,
        max_http_request_bytes=16 * 1024 * 1024,
        max_http_inference_bytes=32 * 1024 * 1024,
        max_inference_bytes=32 * 1024 * 1024,
        rate_limit_login_per_min=100,
        rate_limit_api_per_min=10000,
        rate_limit_inference_per_min=100000,  # isolated benchmark limit only
        batching_enabled=batching_enabled,
        batching_max_batch_size=32,
        batching_preferred_batch_sizes=[4, 8, 16, 32],
        batching_max_queue_delay_ms=2.0,
        batching_max_queue_requests=256,
        batching_max_in_flight_batches=4,
    )
    server, thread = _start_uvicorn_server(settings, port)
    base = f"http://127.0.0.1:{port}"
    rows: list[dict[str, Any]] = []
    try:
        async with httpx.AsyncClient(base_url=base, timeout=60.0) as client:
            # Authenticate via JWT
            lr = await client.post(
                "/api/v1/auth/login",
                json={"email": BENCH_EMAIL, "password": BENCH_PASSWORD},
            )
            lr.raise_for_status()
            token = lr.json()["access_token"]
            headers = {"Authorization": f"Bearer {token}"}

            for arch in ("resnet18", "resnet50"):
                model_id, art_id, art_sha = seeded[arch]
                max_bs = 32 if arch == "resnet18" else 16
                # Create & activate real deployment via REST API.
                dr = await client.post(
                    "/api/v1/deployments",
                    headers=headers,
                    json={
                        "model_id": str(model_id),
                        "version": "1.0.0",
                        "artifact_id": str(art_id),
                        "artifact_sha256": art_sha,
                        "device_type": "cuda",
                        "precision": "fp32",
                        "max_batch_size": max_bs,
                        "warmup_iterations": 2,
                        "auto_activate": True,
                        "validation_batch_size": 1,
                    },
                )
                dr.raise_for_status()
                op_id = dr.json()["operation_id"]
                dep_id = dr.json()["deployment_id"]
                deadline = time.monotonic() + 120.0
                while time.monotonic() < deadline:
                    opr = await client.get(
                        f"/api/v1/deployments/operations/{op_id}", headers=headers
                    )
                    opr.raise_for_status()
                    st = opr.json()["status"]
                    if st == "succeeded":
                        break
                    if st in {"failed", "cancelled", "timed_out"}:
                        raise RuntimeError(f"Deployment failed: {opr.json()}")
                    await asyncio.sleep(0.25)

                # Pre-serialize JSON bodies to measure client serialization separately.
                encoded_bodies: list[tuple[bytes, float]] = []
                for idx in range(4):
                    body_obj = {
                        "deployment_id": dep_id,
                        "tensor_name": "input",
                        "shape": [1, 3, 224, 224],
                        "dtype": "float32",
                        "data": tensor_lists[idx],
                    }
                    enc_t0 = time.perf_counter()
                    raw = json.dumps(body_obj, separators=(",", ":")).encode("utf-8")
                    enc_ms = (time.perf_counter() - enc_t0) * 1000.0
                    encoded_bodies.append((raw, enc_ms))
                mean_enc_ms = _mean([e[1] for e in encoded_bodies])

                # Warm up 4 requests
                req_headers = {**headers, "Content-Type": "application/json"}
                for w in range(4):
                    wr = await client.post(
                        f"/api/v1/inference/{model_id}",
                        headers=req_headers,
                        content=encoded_bodies[w % len(encoded_bodies)][0],
                    )
                    wr.raise_for_status()
                    if not batching_enabled and arch not in ref_logits_by_arch:
                        pass
                if not batching_enabled:
                    ref_logits_by_arch[arch] = []
                    for idx in range(4):
                        rr = await client.post(
                            f"/api/v1/inference/{model_id}",
                            headers=req_headers,
                            content=encoded_bodies[idx][0],
                        )
                        rr.raise_for_status()
                        ref_logits_by_arch[arch].append(
                            np.asarray(rr.json()["output_data"], dtype=np.float32)
                        )

                for c in (1, 4, 8, 16, 32):
                    n_req = (
                        max(16, min(64, c * 2)) if arch == "resnet18" else max(12, min(48, c * 2))
                    )
                    sem = asyncio.Semaphore(c)
                    lats: list[float] = []
                    q_waits: list[float] = []
                    server_tot: list[float] = []
                    batch_sizes: list[int] = []
                    batched_hits = 0
                    errors = 0
                    rejected = 0
                    top1_hits = 0
                    max_logit_err = 0.0

                    t0 = time.perf_counter()

                    async def _send(
                        i: int,
                        _sem: asyncio.Semaphore = sem,
                        _bodies: list[tuple[bytes, float]] = encoded_bodies,
                        _mid: UUID = model_id,
                        _hdrs: dict[str, str] = req_headers,
                        _lats: list[float] = lats,
                        _qw: list[float] = q_waits,
                        _srv: list[float] = server_tot,
                        _bs: list[int] = batch_sizes,
                        _arch: str = arch,
                    ) -> None:
                        nonlocal errors, rejected, batched_hits, top1_hits, max_logit_err
                        async with _sem:
                            idx = i % len(_bodies)
                            raw_body = _bodies[idx][0]
                            s0 = time.perf_counter()
                            try:
                                resp = await client.post(
                                    f"/api/v1/inference/{_mid}",
                                    headers=_hdrs,
                                    content=raw_body,
                                )
                                _lats.append((time.perf_counter() - s0) * 1000.0)
                                if resp.status_code == 429:
                                    rejected += 1
                                    return
                                if resp.status_code != 200:
                                    errors += 1
                                    return
                                body = resp.json()
                                tm = body["timing"]
                                _qw.append(
                                    tm["batch_queue_wait_ms"]
                                    if tm.get("batch_queue_wait_ms") is not None
                                    else tm["queue_wait_ms"]
                                )
                                _srv.append(tm["runtime_total_ms"])
                                bs = int(tm.get("batch_size", 1))
                                _bs.append(bs)
                                if tm.get("is_batched"):
                                    batched_hits += 1
                                out_arr = np.asarray(body["output_data"], dtype=np.float32)
                                ref_arr = ref_logits_by_arch[_arch][idx]
                                if int(np.argmax(out_arr)) == int(np.argmax(ref_arr)):
                                    top1_hits += 1
                                max_logit_err = max(
                                    max_logit_err, float(np.max(np.abs(out_arr - ref_arr)))
                                )
                            except Exception:
                                errors += 1

                    await asyncio.gather(*[_send(i) for i in range(n_req)])
                    elapsed_s = max(1e-6, time.perf_counter() - t0)
                    st_resp = await client.get("/api/v1/runtime/status", headers=headers)
                    st_resp.raise_for_status()
                    bs_snapshot = st_resp.json().get("batch_scheduler")

                    ok_n = len(batch_sizes)
                    row = {
                        "architecture": arch,
                        "batching_enabled": batching_enabled,
                        "concurrency": c,
                        "submitted": n_req,
                        "completed": ok_n,
                        "errors": errors,
                        "rejected": rejected,
                        "requests_per_sec": round(ok_n / elapsed_s, 2),
                        "samples_per_sec": round(ok_n / elapsed_s, 2),
                        "latency_p50_ms": _pct(lats, 50),
                        "latency_p95_ms": _pct(lats, 95),
                        "latency_p99_ms": _pct(lats, 99),
                        "client_json_encode_mean_ms": mean_enc_ms,
                        "server_runtime_p50_ms": _pct(server_tot, 50),
                        "queue_wait_p50_ms": _pct(q_waits, 50),
                        "mean_effective_batch_size": _mean([float(b) for b in batch_sizes]),
                        "batched_requests_count": batched_hits,
                        "top1_agreement": round(top1_hits / max(1, ok_n), 4),
                        "max_abs_logit_err": float(f"{max_logit_err:.3e}"),
                        "scheduler_total_batches": (
                            bs_snapshot["total_batches_executed"] if bs_snapshot else 0
                        ),
                    }
                    rows.append(row)
                    print(
                        f"  [HTTP {'DYN' if batching_enabled else 'SEQ'}] {arch} c={c:2d}: "
                        f"{row['requests_per_sec']:5.2f} rps  P50={row['latency_p50_ms']:6.1f}ms  "
                        f"P99={row['latency_p99_ms']:6.1f}ms"
                        f"  avgBS={row['mean_effective_batch_size']:4.2f}"
                        f"  enc={mean_enc_ms:5.1f}ms  agree={row['top1_agreement']}"
                    )

                # Stop deployment cleanly to free VRAM before next model.
                await client.post(f"/api/v1/deployments/{dep_id}/stop", headers=headers, json={})
                await asyncio.sleep(0.5)
    finally:
        server.should_exit = True
        thread.join(timeout=15.0)
    return rows


async def _run_all() -> dict[str, Any]:
    db_url = os.environ["INFERGRID_DATABASE_URL"]
    redis_url = os.environ["INFERGRID_REDIS_URL"]
    hw = asdict(collect_hardware_environment())
    payloads, tensor_lists = _make_tensors(4, seed=42)

    print("=== PART A: Controlled Pipelining & Low-Concurrency Stage Profiling ===")
    part_a = await _run_controlled_pipelining(payloads)

    print("\n=== PART B: Authenticated HTTP Benchmarks (PG16 + Redis7 + Deployment Routing) ===")
    with tempfile.TemporaryDirectory(prefix="infergrid-p71-") as td:
        td_path = Path(td)
        store_root = td_path / "artifacts"
        weights_dir = td_path / "weights"
        weights_dir.mkdir(parents=True, exist_ok=True)
        hw_id, seeded = await _seed_http_env(db_url, store_root, weights_dir)
        ref_logits: dict[str, list[np.ndarray[Any, Any]]] = {}
        seq_rows = await _run_http_mode(
            db_url=db_url,
            redis_url=redis_url,
            store_root=store_root,
            seeded=seeded,
            port=18771,
            batching_enabled=False,
            tensor_lists=tensor_lists,
            ref_logits_by_arch=ref_logits,
        )
        dyn_rows = await _run_http_mode(
            db_url=db_url,
            redis_url=redis_url,
            store_root=store_root,
            seeded=seeded,
            port=18772,
            batching_enabled=True,
            tensor_lists=tensor_lists,
            ref_logits_by_arch=ref_logits,
        )

    return {
        "timestamp_utc": datetime.now(tz=UTC).isoformat(),
        "hardware": hw,
        "device_hardware_identity": hw_id,
        "controlled_pipelining": part_a["pipelining"],
        "low_concurrency_profile": part_a["low_concurrency_profile"],
        "http_sequential": seq_rows,
        "http_dynamic": dyn_rows,
    }


def _cli() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    res = asyncio.run(_run_all())
    OUT_PATH.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved Phase 7.1 benchmark results to {OUT_PATH}")


if __name__ == "__main__":
    _cli()
