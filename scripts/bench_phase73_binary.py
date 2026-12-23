"""Phase 7.3 controlled HTTP benchmark comparing modes A/B/C/D/E on RTX 4060 Laptop GPU.

A: JSON input + JSON output, batching disabled
B: JSON input + JSON output, batching enabled
C: Binary input + JSON output, batching disabled
D: Binary input + JSON output, batching enabled
E: Binary input + Binary output, batching enabled

Runs the HTTP server in a SEPARATE subprocess from the asyncio load generator so
client serialization/event-loop activity does not contend with Uvicorn's event loop.
Outputs raw measurements to gitignored ``benchmarks/results/phase-07/phase73_binary.json``.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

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
from backend.registry.contracts import ArtifactFormat, ValidationOutcome, VersionStatus
from backend.registry.service import ModelRegistryService
from backend.storage.local import LocalArtifactStore
from benchmarks.hardware import collect_hardware_environment
from engine.runtime.manager import RuntimeManager
from torchvision.models import ResNet18_Weights, ResNet50_Weights, resnet18, resnet50

OUT_PATH = Path("benchmarks/results/phase-07/phase73_binary.json")
BENCH_JWT_SECRET = "phase73-ephemeral-bench-secret-min-32-bytes!"  # noqa: S105
BENCH_EMAIL = "bench-p73@infergrid.local"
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


def _nvml_sample() -> tuple[float | None, float | None]:
    try:
        import pynvml

        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        u = pynvml.nvmlDeviceGetUtilizationRates(h)
        m = pynvml.nvmlDeviceGetMemoryInfo(h)
        return float(u.gpu), round(float(m.used) / (1024 * 1024), 2)
    except Exception:
        return None, None


def _run_server_subprocess(cfg_path: str) -> None:
    """Entry point for isolated Uvicorn server subprocess."""
    import uvicorn
    from backend.api.app import create_app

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
        rate_limit_login_per_min=200,
        rate_limit_api_per_min=50000,
        rate_limit_inference_per_min=500000,  # isolated benchmark rate limit only
        batching_enabled=cfg["batching_enabled"],
        batching_max_batch_size=32,
        batching_preferred_batch_sizes=[4, 8, 16, 32],
        batching_max_queue_delay_ms=cfg["delay_ms"],
        batching_max_queue_requests=256,
        batching_max_in_flight_batches=4,
    )
    app = create_app(settings=settings)
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=int(cfg["port"]),
        log_level="warning",
        access_log=False,
    )


async def _seed_env(
    db_url: str,
    store_root: Path,
    weights_dir: Path,
) -> tuple[str, dict[str, tuple[UUID, UUID, str]]]:
    eng = create_engine_from_settings(DatabaseSettings(database_url=db_url))
    sf = create_session_factory(eng)
    store = LocalArtifactStore(store_root)
    seeded: dict[str, tuple[UUID, UUID, str]] = {}
    try:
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
                display_name="Phase 7.3 Bench Admin",
                password_hash=hash_password(BENCH_PASSWORD),
                role="admin",
                is_active=True,
            )
            session.add(user)
            await session.flush()

            reg = ModelRegistryService(SqlAlchemyRegistryRepository(session), store)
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
                    name=f"p73-{arch}",
                    description=f"Phase 7.3 bench {arch}",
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
                    source_path=ckpt,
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
                        numerical_metrics={"source": "p73_bench"},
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


def _wait_ready(port: int, timeout_s: float = 90.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            r = httpx.get(f"http://127.0.0.1:{port}/health", timeout=1.0)
            if r.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.25)
    raise RuntimeError(f"Server subprocess did not become healthy on port {port}.")


async def _micro_profile_codecs(
    json_bytes: bytes,
    bin_bytes: bytes,
) -> dict[str, Any]:
    from backend.api.binary_protocol import validate_binary_finite
    from backend.api.v1_schemas import InferenceHttpRequest
    from engine.contracts.configuration import TensorDType

    j_enc_ms: list[float] = []
    b_enc_ms: list[float] = []
    j_dec_ms: list[float] = []
    b_val_ms: list[float] = []
    arr = np.frombuffer(bin_bytes, dtype="<f4").reshape(1, 3, 224, 224)
    arr_list = arr.reshape(-1).tolist()
    obj = {"tensor_name": "input", "shape": [1, 3, 224, 224], "dtype": "float32", "data": arr_list}

    for _ in range(10):
        t0 = time.perf_counter()
        _ = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        j_enc_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        _ = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        b_enc_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        parsed = json.loads(json_bytes)
        _ = InferenceHttpRequest.model_validate(parsed)
        j_dec_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        validate_binary_finite(bin_bytes, TensorDType.FLOAT32)
        b_val_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "json_input_bytes": len(json_bytes),
        "binary_input_bytes": len(bin_bytes),
        "input_byte_reduction_pct": round(100.0 * (1.0 - len(bin_bytes) / len(json_bytes)), 2),
        "client_json_encode_mean_ms": _mean(j_enc_ms),
        "client_binary_encode_mean_ms": _mean(b_enc_ms),
        "server_json_decode_validate_mean_ms": _mean(j_dec_ms),
        "server_binary_validate_mean_ms": _mean(b_val_ms),
        "server_json_output_bytes_1000": len(
            json.dumps({"output_data": [0.123456] * 1000}, separators=(",", ":")).encode("utf-8")
        ),
        "server_binary_output_bytes_1000": 4000,
    }


async def _bench_server_mode(
    *,
    mode_label: str,
    input_fmt: str,
    output_fmt: str,
    batching_enabled: bool,
    delay_ms: float,
    port: int,
    db_url: str,
    redis_url: str,
    store_root: Path,
    seeded: dict[str, tuple[UUID, UUID, str]],
    np_tensors: list[np.ndarray[Any, Any]],
    ref_logits: dict[str, list[np.ndarray[Any, Any]]],
    cfg_dir: Path,
) -> list[dict[str, Any]]:
    cfg_file = cfg_dir / f"srv_{mode_label}.json"
    cfg_file.write_text(
        json.dumps(
            {
                "db_url": db_url,
                "redis_url": redis_url,
                "store_root": str(store_root),
                "port": port,
                "batching_enabled": batching_enabled,
                "delay_ms": delay_ms,
            }
        ),
        encoding="utf-8",
    )
    proc = subprocess.Popen(  # noqa: ASYNC220, S603 — trusted local benchmark server subprocess
        [sys.executable, __file__, "--serve", str(cfg_file)],
        env={**os.environ, "PYTHONPATH": "."},
    )
    rows: list[dict[str, Any]] = []
    try:
        _wait_ready(port)
        limits = httpx.Limits(max_connections=128, max_keepalive_connections=64)
        async with httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{port}", timeout=60.0, limits=limits
        ) as client:
            lr = await client.post(
                "/api/v1/auth/login",
                json={"email": BENCH_EMAIL, "password": BENCH_PASSWORD},
            )
            lr.raise_for_status()
            token = lr.json()["access_token"]
            auth_hdr = {"Authorization": f"Bearer {token}"}

            for arch in ("resnet18", "resnet50"):
                model_id, art_id, art_sha = seeded[arch]
                max_bs = 32 if arch == "resnet18" else 16
                dr = await client.post(
                    "/api/v1/deployments",
                    headers=auth_hdr,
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
                for _ in range(480):
                    opr = await client.get(
                        f"/api/v1/deployments/operations/{op_id}", headers=auth_hdr
                    )
                    opr.raise_for_status()
                    st = opr.json()["status"]
                    if st == "succeeded":
                        break
                    if st in {"failed", "cancelled", "timed_out"}:
                        raise RuntimeError(f"Deployment failed: {opr.json()}")
                    await asyncio.sleep(0.25)

                # Pre-encode payloads offline for clean transport comparison.
                if input_fmt == "json":
                    url = f"/api/v1/inference/{model_id}"
                    bodies = [
                        json.dumps(
                            {
                                "deployment_id": dep_id,
                                "tensor_name": "input",
                                "shape": [1, 3, 224, 224],
                                "dtype": "float32",
                                "data": t.reshape(-1).tolist(),
                            },
                            separators=(",", ":"),
                        ).encode("utf-8")
                        for t in np_tensors
                    ]
                    req_hdr = {
                        **auth_hdr,
                        "Content-Type": "application/json",
                        "Accept": "application/json",
                    }
                else:
                    url = f"/api/v1/inference/{model_id}/binary"
                    bodies = [np.ascontiguousarray(t, dtype="<f4").tobytes() for t in np_tensors]
                    req_hdr = {
                        **auth_hdr,
                        "Content-Type": "application/octet-stream",
                        "Accept": (
                            "application/octet-stream"
                            if output_fmt == "binary"
                            else "application/json"
                        ),
                        "X-Tensor-Shape": "1,3,224,224",
                        "X-Tensor-DType": "float32",
                        "X-Tensor-Byte-Order": "little",
                        "X-Deployment-Id": dep_id,
                    }

                # Warm up
                for w in range(8):
                    wr = await client.post(url, headers=req_hdr, content=bodies[w % len(bodies)])
                    wr.raise_for_status()

                # Capture Mode A reference logits once
                if mode_label == "A":
                    ref_logits[arch] = []
                    for i in range(len(bodies)):
                        rr = await client.post(url, headers=req_hdr, content=bodies[i])
                        rr.raise_for_status()
                        ref_logits[arch].append(
                            np.asarray(rr.json()["output_data"], dtype=np.float32)
                        )

                for c in (1, 4, 8, 16, 32):
                    if input_fmt == "json":
                        n_req = max(16, min(48, c * 2))
                    elif mode_label == "E" and c == 32 and arch == "resnet18":
                        n_req = 1000  # large representative tail-latency sample!
                    elif mode_label in {"D", "E"} and c >= 16:
                        n_req = 256 if arch == "resnet18" else 160
                    else:
                        n_req = max(64, min(160, c * 8))

                    sem = asyncio.Semaphore(c)
                    lats: list[float] = []
                    q_waits: list[float] = []
                    batch_sizes: list[int] = []
                    errors = 0
                    rejected = 0
                    top1_hits = 0
                    max_err = 0.0
                    gpu_utils: list[float] = []
                    gpu_mems: list[float] = []
                    stop_poll = asyncio.Event()

                    async def _poll(
                        _ev: asyncio.Event = stop_poll,
                        _gu: list[float] = gpu_utils,
                        _gm: list[float] = gpu_mems,
                    ) -> None:
                        while not _ev.is_set():
                            u, m = _nvml_sample()
                            if u is not None:
                                _gu.append(u)
                            if m is not None:
                                _gm.append(m)
                            await asyncio.sleep(0.05)

                    poller = asyncio.create_task(_poll())
                    t0 = time.perf_counter()

                    async def _one(
                        i: int,
                        _sem: asyncio.Semaphore = sem,
                        _url: str = url,
                        _hdr: dict[str, str] = req_hdr,
                        _bodies: list[bytes] = bodies,
                        _lats: list[float] = lats,
                        _qw: list[float] = q_waits,
                        _bs: list[int] = batch_sizes,
                        _arch: str = arch,
                    ) -> None:
                        nonlocal errors, rejected, top1_hits, max_err
                        async with _sem:
                            idx = i % len(_bodies)
                            s0 = time.perf_counter()
                            try:
                                r = await client.post(_url, headers=_hdr, content=_bodies[idx])
                                dt = (time.perf_counter() - s0) * 1000.0
                                if r.status_code == 429:
                                    rejected += 1
                                    return
                                if r.status_code != 200:
                                    errors += 1
                                    return
                                _lats.append(dt)
                                if output_fmt == "binary":
                                    out = np.frombuffer(r.content, dtype="<f4")
                                    _bs.append(int(r.headers.get("x-batch-size", "1")))
                                    qw_raw = r.headers.get(
                                        "x-batch-queue-wait-ms"
                                    ) or r.headers.get("x-queue-wait-ms", "0")
                                    _qw.append(float(qw_raw))
                                else:
                                    jb = r.json()
                                    tm = jb["timing"]
                                    out = np.asarray(jb["output_data"], dtype=np.float32)
                                    _bs.append(int(tm.get("batch_size", 1)))
                                    _qw.append(
                                        float(
                                            tm["batch_queue_wait_ms"]
                                            if tm.get("batch_queue_wait_ms") is not None
                                            else tm["queue_wait_ms"]
                                        )
                                    )
                                ref = ref_logits[_arch][idx]
                                if int(np.argmax(out)) == int(np.argmax(ref)):
                                    top1_hits += 1
                                max_err = max(max_err, float(np.max(np.abs(out - ref))))
                            except Exception:
                                errors += 1

                    await asyncio.gather(*[_one(i) for i in range(n_req)])
                    elapsed_s = max(1e-6, time.perf_counter() - t0)
                    stop_poll.set()
                    await poller

                    ok_n = len(lats)
                    row = {
                        "mode": mode_label,
                        "input_fmt": input_fmt,
                        "output_fmt": output_fmt,
                        "batching_enabled": batching_enabled,
                        "architecture": arch,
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
                        "queue_wait_p50_ms": _pct(q_waits, 50),
                        "mean_effective_batch_size": _mean([float(b) for b in batch_sizes]),
                        "gpu_util_mean_pct": _mean(gpu_utils) if gpu_utils else None,
                        "gpu_mem_used_mib": max(gpu_mems) if gpu_mems else None,
                        "top1_agreement": round(top1_hits / max(1, ok_n), 4),
                        "max_abs_logit_err": float(f"{max_err:.3e}"),
                    }
                    rows.append(row)
                    print(
                        f"  [{mode_label}] {arch} c={c:2d} N={ok_n:4d}: "
                        f"{row['requests_per_sec']:6.2f} rps  P50={row['latency_p50_ms']:6.2f}ms  "
                        f"P99={row['latency_p99_ms']:6.2f}ms"
                        f"  avgBS={row['mean_effective_batch_size']:5.2f}"
                        f"  gpu%={row['gpu_util_mean_pct']}  agree={row['top1_agreement']}"
                    )

                await client.post(f"/api/v1/deployments/{dep_id}/stop", headers=auth_hdr, json={})
                await asyncio.sleep(0.5)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    return rows


async def _run_all() -> dict[str, Any]:
    db_url = os.environ["INFERGRID_DATABASE_URL"]
    redis_url = os.environ["INFERGRID_REDIS_URL"]
    hw = asdict(collect_hardware_environment())

    gen = torch.Generator().manual_seed(42)
    np_tensors = [
        torch.randn((1, 3, 224, 224), generator=gen, dtype=torch.float32).numpy() for _ in range(4)
    ]
    sample_json = json.dumps(
        {
            "tensor_name": "input",
            "shape": [1, 3, 224, 224],
            "dtype": "float32",
            "data": np_tensors[0].reshape(-1).tolist(),
        },
        separators=(",", ":"),
    ).encode("utf-8")
    sample_bin = np.ascontiguousarray(np_tensors[0], dtype="<f4").tobytes()

    print("=== CODEC MICRO-PROFILE ===")
    codec = await _micro_profile_codecs(sample_json, sample_bin)
    print(json.dumps(codec, indent=2))

    all_rows: list[dict[str, Any]] = []
    ref_logits: dict[str, list[np.ndarray[Any, Any]]] = {}
    with tempfile.TemporaryDirectory(prefix="infergrid-p73-") as td:
        td_path = Path(td)
        store_root = td_path / "artifacts"
        weights_dir = td_path / "weights"
        weights_dir.mkdir(parents=True, exist_ok=True)
        hw_id, seeded = await _seed_env(db_url, store_root, weights_dir)

        modes = (
            ("A", "json", "json", False, 2.0, 18801),
            ("B", "json", "json", True, 2.0, 18802),
            ("C", "binary", "json", False, 2.0, 18803),
            ("D", "binary", "json", True, 2.0, 18804),
            ("E", "binary", "binary", True, 2.0, 18805),
        )
        for label, in_fmt, out_fmt, bat, dms, port in modes:
            print(f"\n=== MODE {label}: in={in_fmt} out={out_fmt} batching={bat} ===")
            rows = await _bench_server_mode(
                mode_label=label,
                input_fmt=in_fmt,
                output_fmt=out_fmt,
                batching_enabled=bat,
                delay_ms=dms,
                port=port,
                db_url=db_url,
                redis_url=redis_url,
                store_root=store_root,
                seeded=seeded,
                np_tensors=np_tensors,
                ref_logits=ref_logits,
                cfg_dir=td_path,
            )
            all_rows.extend(rows)

    return {
        "timestamp_utc": datetime.now(tz=UTC).isoformat(),
        "hardware": hw,
        "device_hardware_identity": hw_id,
        "codec_profile": codec,
        "rows": all_rows,
    }


def _cli() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--serve":
        _run_server_subprocess(sys.argv[2])
        return
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    res = asyncio.run(_run_all())
    OUT_PATH.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved Phase 7.3 results to {OUT_PATH}")


if __name__ == "__main__":
    _cli()
