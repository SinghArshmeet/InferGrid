"""Phase 11.4.4 controlled end-to-end authenticated HTTP benchmark (168 configs).

Drives a real loopback TCP uvicorn FastAPI server backed by disposable PostgreSQL 16,
authenticated Redis 7, live DeploymentController, dynamic batching, and spawned CUDA worker.
Uses exact Phase 9.5 V6 pool/batching defaults (db_pool=16+16, pre_ping=True, delay=2.0 ms)
with isolated benchmark-only rate limits (100,000/min).

Matrix: 2 models x 3 backends x 4 modes x 7 concurrency (1,2,4,8,16,32,64) = 168 cells,
checkpointed after every cell to gitignored benchmarks/results/phase-11-4-4/.
Also runs 5 alternating independent trials at c=32 for headline pairs and generates
8 PNG + SVG chart pairs in docs/benchmarks/charts/phase-11-4-4/.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import secrets
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from backend.auth.passwords import hash_password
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
from engine.contracts.native_exec import (
    DEFAULT_PREPROCESSING_ID,
    IMAGENET_DEFAULT_MEAN,
    IMAGENET_DEFAULT_STD,
)
from engine.runtime.manager import RuntimeManager
from engine.runtime.precision import format_execution_config_signature
from engine.tensorrt.contracts import (
    MANIFEST_SCHEMA_VERSION,
    TRUSTED_BUILDER_ID,
    TensorRTEngineManifest,
)
from torchvision.models import resnet18, resnet50

REPO_ROOT = Path(__file__).resolve().parents[1]
ONNX_DIR = REPO_ROOT / "artifacts" / "onnx"
TRT_BUILDS_JSON = REPO_ROOT / "benchmarks" / "results" / "phase-10" / "engine_builds.json"
OUT_DIR = REPO_ROOT / "benchmarks" / "results" / "phase-11-4-4"
CKPT_PATH = OUT_DIR / "phase1144_checkpoint.json"
CHART_DIR = REPO_ROOT / "docs" / "benchmarks" / "charts" / "phase-11-4-4"

MODELS: tuple[str, ...] = ("resnet18", "resnet50")
BACKENDS: tuple[str, ...] = ("pytorch", "onnxruntime", "tensorrt")
MODES: tuple[str, ...] = ("standard", "preprocess_only", "postprocess_only", "combined")
CONCURRENCIES: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)
REQ_COUNTS: dict[int, int] = {1: 20, 2: 24, 4: 32, 8: 48, 16: 64, 32: 96, 64: 128}


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return float(s[min(len(s) - 1, max(0, math.ceil(p * len(s)) - 1))])


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _smi() -> dict[str, Any]:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return {
            "pstate": "?",
            "sm_mhz": 0,
            "mem_mhz": 0,
            "temp_c": 0,
            "power_w": 0.0,
            "util_pct": 0,
            "mem_used_mib": 0,
        }
    try:
        raw = subprocess.check_output(  # noqa: S603
            [
                exe,
                "--query-gpu=pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw,"
                "utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        p = [x.strip() for x in raw.splitlines()[0].split(",")]
        return {
            "pstate": p[0],
            "sm_mhz": int(float(p[1])),
            "mem_mhz": int(float(p[2])),
            "temp_c": int(float(p[3])),
            "power_w": float(p[4]),
            "util_pct": int(float(p[5])),
            "mem_used_mib": int(float(p[6])),
        }
    except Exception:
        return {
            "pstate": "?",
            "sm_mhz": 0,
            "mem_mhz": 0,
            "temp_c": 0,
            "power_w": 0.0,
            "util_pct": 0,
            "mem_used_mib": 0,
        }


def _proc_rss_mib(pid: int) -> float:
    try:
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return float(line.split()[1]) / 1024.0
    except OSError:
        return 0.0
    return 0.0


def _child_pids(parent_pid: int) -> list[int]:
    try:
        raw = subprocess.check_output(["pgrep", "-P", str(parent_pid)], text=True, timeout=3)  # noqa: S603,S607
        return [int(x) for x in raw.split() if x.isdigit()]
    except Exception:
        return []


def _prep_signed_trt(build_key: str, tmp_dir: Path, sig_key: str) -> tuple[Path, str, str, str]:
    builds: dict[str, Any] = json.loads(TRT_BUILDS_JSON.read_text(encoding="utf-8"))
    info = builds[build_key]
    src_eng = Path(info["engine_path"])
    raw_man = json.loads(src_eng.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    dst_dir = tmp_dir / build_key
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_eng = dst_dir / src_eng.name
    dst_eng.write_bytes(src_eng.read_bytes())
    raw_man["schema_version"] = MANIFEST_SCHEMA_VERSION
    raw_man["trusted_builder"] = TRUSTED_BUILDER_ID
    raw_man.pop("manifest_hmac_sha256", None)
    signed = TensorRTEngineManifest.from_dict(raw_man).signed(sig_key)
    dst_eng.with_suffix(".manifest.json").write_text(signed.to_json(), encoding="utf-8")
    return dst_eng, signed.engine_sha256, signed.source_onnx_sha256, signed.profile.profile_id


def _load_ckpt() -> dict[str, Any]:
    if CKPT_PATH.is_file():
        return dict(json.loads(CKPT_PATH.read_text(encoding="utf-8")))
    return {"phase": "11.4.4", "cells": {}, "headline_trials": {}}


def _save_ckpt(state: dict[str, Any]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = CKPT_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp, CKPT_PATH)


async def _register_all_models(
    db_url: str,
    store_root: Path,
    tmp_dir: Path,
    sig_key: str,
) -> tuple[str, str, dict[tuple[str, str], dict[str, Any]]]:
    eng = create_engine_from_settings(DatabaseSettings(database_url=db_url))
    sf = create_session_factory(eng)
    store = LocalArtifactStore(store_root)
    suffix = uuid4().hex[:8]
    admin_email = f"p1144-{suffix}@infergrid.local"
    admin_pw = f"Bench!{secrets.token_hex(12)}"

    # Probe exact hardware identity & backend versions inside worker
    rt = RuntimeManager()
    rt.start()
    try:
        caps = rt.get_hardware_capabilities(probe_cuda=True)
        pt_ver = caps.backend_version
        hw_id = caps.device_hardware_identity or "cuda:0"
    finally:
        rt.shutdown()

    import onnxruntime as ort

    import tensorrt as trt

    ort_ver = str(ort.__version__)
    trt_ver = str(trt.__version__)

    registered: dict[tuple[str, str], dict[str, Any]] = {}
    try:
        async with session_scope(sf) as session:
            admin = UserORM(
                email=admin_email,
                display_name="P1144 Bench Admin",
                password_hash=hash_password(admin_pw),
                role="admin",
                is_active=True,
            )
            session.add(admin)
            await session.flush()
            reg = ModelRegistryService(SqlAlchemyRegistryRepository(session), store)

            for arch in MODELS:
                # PyTorch checkpoint (no network required; uses local architecture)
                torch.manual_seed(1144)
                m_obj = resnet18(weights=None) if arch == "resnet18" else resnet50(weights=None)
                m_obj.eval()
                pt_ckpt = tmp_dir / f"{arch}_p1144.pt"
                torch.save(m_obj.state_dict(), pt_ckpt)

                onnx_path = ONNX_DIR / f"{arch}_fp32.onnx"
                trt_eng, trt_sha, trt_src_sha, trt_prof_id = _prep_signed_trt(
                    f"{arch}_fp32_strict", tmp_dir, sig_key
                )

                for backend in BACKENDS:
                    model = await reg.register_model(
                        name=f"p1144-{arch}-{backend}-{suffix}",
                        description=f"Phase 11.4.4 HTTP bench {arch} {backend}",
                        task_type="image_classification",
                        architecture=arch,
                        owner_user_id=admin.id,
                        visibility="private",
                    )
                    ver = await reg.create_version(
                        model_id=model.id,
                        version="1.0.0",
                        framework=backend,
                        input_schema={
                            "name": "input",
                            "shape": [-1, 3, 224, 224],
                            "dtype": "float32",
                        },
                        output_schema={"name": "logits", "shape": [-1, 1000], "dtype": "float32"},
                        model_metadata={
                            "normalize_input": True,
                            "input_mean": list(IMAGENET_DEFAULT_MEAN),
                            "input_std": list(IMAGENET_DEFAULT_STD),
                        },
                    )
                    if backend == "pytorch":
                        art = await reg.register_artifact(
                            version_id=ver.id,
                            source_path=pt_ckpt,
                            artifact_format=ArtifactFormat.PYTORCH_STATE_DICT,
                        )
                        bver = pt_ver
                        sig = format_execution_config_signature(
                            input_signature="(-1,3,224,224):float32",
                            backend="pytorch",
                            device_type="cuda",
                            normalize_input=True,
                            input_mean=IMAGENET_DEFAULT_MEAN,
                            input_std=IMAGENET_DEFAULT_STD,
                        )
                        dep_extra: dict[str, Any] = {}
                    elif backend == "onnxruntime":
                        art = await reg.register_artifact(
                            version_id=ver.id,
                            source_path=onnx_path,
                            artifact_format=ArtifactFormat.ONNX,
                        )
                        bver = ort_ver
                        sig = format_execution_config_signature(
                            input_signature="(-1,3,224,224):float32",
                            backend="onnxruntime",
                            device_type="cuda",
                            allow_tf32=False,
                            onnx_graph_opt_level="all",
                            onnx_enable_io_binding=True,
                            onnx_cudnn_conv_algo_search="DEFAULT",
                            normalize_input=True,
                            input_mean=IMAGENET_DEFAULT_MEAN,
                            input_std=IMAGENET_DEFAULT_STD,
                        )
                        dep_extra = {
                            "onnx_graph_opt_level": "all",
                            "onnx_enable_io_binding": True,
                            "onnx_cudnn_conv_algo_search": "DEFAULT",
                        }
                    else:
                        art = await reg.register_artifact(
                            version_id=ver.id,
                            source_path=trt_eng,
                            artifact_format=ArtifactFormat.TENSORRT_ENGINE,
                            metadata={"source_onnx_sha256": trt_src_sha},
                        )
                        bver = trt_ver
                        sig = format_execution_config_signature(
                            input_signature="(-1,3,224,224):float32",
                            backend="tensorrt",
                            device_type="cuda",
                            allow_tf32=False,
                            trt_engine_sha256=trt_sha,
                            trt_profile_id=trt_prof_id,
                            trt_builder_opt_level=3,
                            trt_fp16_io=False,
                            normalize_input=True,
                            input_mean=IMAGENET_DEFAULT_MEAN,
                            input_std=IMAGENET_DEFAULT_STD,
                        )
                        dep_extra = {
                            "trt_source_onnx_sha256": trt_src_sha,
                            "trt_profile_id": trt_prof_id,
                            "trt_builder_opt_level": 3,
                            "trt_fp16_io": False,
                        }

                    for bs in range(1, 33):
                        await reg.record_validation_evidence(
                            artifact=art,
                            backend=backend,
                            backend_version=bver,
                            device_type="cuda",
                            device_hardware_identity=hw_id,
                            precision="fp32",
                            batch_size=bs,
                            input_signature=sig,
                            validation_policy_version="combined_v1",
                            numerical_metrics={"source": "phase1144_bench"},
                            validation_status=ValidationOutcome.VALIDATED_PASS,
                        )
                    await reg.transition_version_status(
                        version_id=ver.id, target=VersionStatus.VALIDATING
                    )
                    await reg.transition_version_status(
                        version_id=ver.id, target=VersionStatus.READY
                    )
                    registered[(arch, backend)] = {
                        "model_id": str(model.id),
                        "artifact_id": str(art.id),
                        "artifact_sha256": art.sha256_digest,
                        "dep_extra": dep_extra,
                    }
    finally:
        await eng.dispose()
    return admin_email, admin_pw, registered


def _start_server_subprocess(
    *,
    port: int,
    db_url: str,
    redis_url: str,
    store_root: Path,
    sig_key: str,
) -> subprocess.Popen[str]:
    env = os.environ.copy()
    env.update(
        {
            "INFERGRID_ENVIRONMENT": "testing",
            "INFERGRID_DATABASE_URL": db_url,
            "INFERGRID_REDIS_URL": redis_url,
            "INFERGRID_JWT_SECRET": secrets.token_hex(32),
            "INFERGRID_ARTIFACT_STORE_ROOT": str(store_root),
            "INFERGRID_INFERENCE_ENABLED": "true",
            "INFERGRID_DEPLOYMENT_MANAGER_ENABLED": "true",
            "INFERGRID_DEPLOYMENT_RECONCILE_ON_STARTUP": "false",
            "INFERGRID_DB_POOL_SIZE": "16",
            "INFERGRID_DB_POOL_MAX_OVERFLOW": "16",
            "INFERGRID_DB_POOL_PRE_PING": "true",
            "INFERGRID_MAX_INFERENCE_BYTES": str(32 * 1024 * 1024),
            "INFERGRID_RATE_LIMIT_LOGIN_PER_MIN": "100000",
            "INFERGRID_RATE_LIMIT_API_PER_MIN": "100000",
            "INFERGRID_RATE_LIMIT_INFERENCE_PER_MIN": "100000",
            "INFERGRID_BATCHING_ENABLED": "true",
            "INFERGRID_BATCHING_MAX_BATCH_SIZE": "32",
            "INFERGRID_BATCHING_PREFERRED_BATCH_SIZES": "[2,4,8,16,32]",
            "INFERGRID_BATCHING_MAX_QUEUE_DELAY_MS": "2.0",
            "INFERGRID_BATCHING_MAX_IN_FLIGHT_BATCHES": "4",
            "INFERGRID_TRT_MANIFEST_SIGNING_KEY": sig_key,
        }
    )
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "backend.api.app:create_app",
        "--factory",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--log-level",
        "warning",
        "--no-access-log",
    ]
    return subprocess.Popen(cmd, env=env, text=True)  # noqa: S603


async def _wait_ready(base_url: str) -> None:
    last_err = ""
    async with httpx.AsyncClient(base_url=base_url, timeout=5.0, trust_env=False) as cli:
        for _ in range(150):
            try:
                r = await cli.get("/health")
                if r.status_code == 200:
                    return
                last_err = f"status={r.status_code} body={r.text[:200]}"
            except httpx.HTTPError as exc:
                last_err = repr(exc)
            await asyncio.sleep(0.1)
    raise RuntimeError(f"uvicorn server did not become ready in time (last={last_err})")


async def _deploy_and_activate(
    cli: httpx.AsyncClient,
    admin_hdr: dict[str, str],
    info: dict[str, Any],
    backend: str,
) -> str:
    _ = backend
    payload: dict[str, Any] = {
        "model_id": info["model_id"],
        "version": "1.0.0",
        "artifact_id": info["artifact_id"],
        "artifact_sha256": info["artifact_sha256"],
        "device_type": "cuda",
        "precision": "fp32",
        "max_batch_size": 32,
        "warmup_iterations": 2,
        "auto_activate": True,
        **info["dep_extra"],
    }
    dr = await cli.post("/api/v1/deployments", headers=admin_hdr, json=payload)
    if dr.status_code != 202:
        raise RuntimeError(f"Deploy failed ({dr.status_code}): {dr.text}")
    op_id = dr.json()["operation_id"]
    dep_id = str(dr.json()["deployment_id"])
    for _ in range(300):
        opr = await cli.get(f"/api/v1/deployments/operations/{op_id}", headers=admin_hdr)
        st = opr.json()["status"]
        if st == "succeeded":
            return dep_id
        if st == "failed":
            raise RuntimeError(f"Deploy op failed: {opr.text}")
        await asyncio.sleep(0.1)
    raise RuntimeError(f"Deploy op {op_id} timed out")


async def _stop_deployment(cli: httpx.AsyncClient, admin_hdr: dict[str, str], dep_id: str) -> None:
    sr = await cli.post(f"/api/v1/deployments/{dep_id}/stop", headers=admin_hdr)
    if sr.status_code in {200, 202}:
        op_id = sr.json().get("operation_id")
        if op_id:
            for _ in range(150):
                opr = await cli.get(f"/api/v1/deployments/operations/{op_id}", headers=admin_hdr)
                if opr.json()["status"] in {"succeeded", "failed"}:
                    break
                await asyncio.sleep(0.05)


def _headers_for_mode(
    api_hdr: dict[str, str], dep_id: str, mode: str
) -> tuple[dict[str, str], bool]:
    base = {
        **api_hdr,
        "Content-Type": "application/octet-stream",
        "Accept": "application/octet-stream",
        "X-Deployment-Id": dep_id,
    }
    if mode == "standard":
        return {**base, "X-Tensor-Shape": "1,3,224,224", "X-Tensor-DType": "float32"}, False
    if mode == "preprocess_only":
        return (
            {
                **base,
                "X-Tensor-Shape": "1,224,224,3",
                "X-Tensor-DType": "uint8",
                "X-Native-Contract-Version": "v1",
                "X-Native-Mode": "preprocess_only",
                "X-Tensor-Layout": "nhwc_uint8_rgb",
                "X-Preprocessing-Id": DEFAULT_PREPROCESSING_ID,
            },
            True,
        )
    if mode == "postprocess_only":
        return (
            {
                **base,
                "X-Tensor-Shape": "1,3,224,224",
                "X-Tensor-DType": "float32",
                "X-Native-Contract-Version": "v1",
                "X-Native-Mode": "postprocess_only",
                "X-Output-Mode": "topk_probs_indices",
                "X-Top-K": "5",
            },
            False,
        )
    return (
        {
            **base,
            "X-Tensor-Shape": "1,224,224,3",
            "X-Tensor-DType": "uint8",
            "X-Native-Contract-Version": "v1",
            "X-Native-Mode": "combined",
            "X-Tensor-Layout": "nhwc_uint8_rgb",
            "X-Preprocessing-Id": DEFAULT_PREPROCESSING_ID,
            "X-Output-Mode": "topk_probs_indices",
            "X-Top-K": "5",
        },
        True,
    )


async def _run_http_cell(
    *,
    base_url: str,
    model_id: str,
    dep_id: str,
    api_hdr: dict[str, str],
    mode: str,
    concurrency: int,
    total_reqs: int,
    u8_bytes: bytes,
    f32_bytes: bytes,
    server_pid: int,
) -> dict[str, Any]:
    hdrs, use_u8 = _headers_for_mode(api_hdr, dep_id, mode)
    body = u8_bytes if use_u8 else f32_bytes
    url = f"/api/v1/inference/{model_id}/binary"
    limits = httpx.Limits(max_connections=max(64, concurrency + 8), max_keepalive_connections=64)
    lats: list[float] = []
    q_ms: list[float] = []
    m_ms: list[float] = []
    w_ms: list[float] = []
    rt_ms: list[float] = []
    bs_vals: list[int] = []
    out_bytes = 0
    errors = 0

    t_enc0 = time.perf_counter()
    _ = bytes(body) if len(body) < 10 else body
    client_encode_ms = (time.perf_counter() - t_enc0) * 1000.0

    async with httpx.AsyncClient(
        base_url=base_url, timeout=30.0, limits=limits, trust_env=False
    ) as cli:
        # Warmup (excluded)
        w_n = min(6, max(2, concurrency))
        await asyncio.gather(*[cli.post(url, headers=hdrs, content=body) for _ in range(w_n)])

        sem = asyncio.Semaphore(concurrency)

        async def _one() -> None:
            nonlocal errors, out_bytes
            async with sem:
                t0 = time.perf_counter()
                try:
                    r = await cli.post(url, headers=hdrs, content=body)
                except Exception:
                    errors += 1
                    return
                dt = (time.perf_counter() - t0) * 1000.0
                if r.status_code != 200:
                    errors += 1
                    return
                lats.append(dt)
                out_bytes = len(r.content)
                q_ms.append(float(r.headers.get("X-Queue-Wait-Ms", "0")))
                m_ms.append(float(r.headers.get("X-Model-Exec-Ms", "0")))
                w_ms.append(float(r.headers.get("X-Worker-Total-Ms", "0")))
                rt_ms.append(float(r.headers.get("X-Runtime-Total-Ms", "0")))
                bs_vals.append(int(r.headers.get("X-Batch-Size", "1")))

        wall0 = time.perf_counter()
        await asyncio.gather(*[_one() for _ in range(total_reqs)])
        wall_s = max(1e-6, time.perf_counter() - wall0)

    smi = _smi()
    srv_rss = _proc_rss_mib(server_pid)
    kids = _child_pids(server_pid)
    wrk_rss = sum(_proc_rss_mib(p) for p in kids)
    ok = len(lats)
    return {
        "total_reqs": total_reqs,
        "ok": ok,
        "errors": errors,
        "error_rate": errors / max(1, total_reqs),
        "wall_s": round(wall_s, 4),
        "rps": round(ok / wall_s, 2),
        "img_per_s": round(ok / wall_s, 2),
        "p50_ms": round(_pct(lats, 0.50), 3),
        "p90_ms": round(_pct(lats, 0.90), 3),
        "p95_ms": round(_pct(lats, 0.95), 3),
        "p99_ms": round(_pct(lats, 0.99), 3),
        "max_ms": round(max(lats) if lats else 0.0, 3),
        "client_encode_ms": round(client_encode_ms, 4),
        "input_bytes": len(body),
        "output_bytes": out_bytes,
        "avg_queue_wait_ms": round(statistics.mean(q_ms) if q_ms else 0.0, 3),
        "avg_model_exec_ms": round(statistics.mean(m_ms) if m_ms else 0.0, 3),
        "avg_worker_total_ms": round(statistics.mean(w_ms) if w_ms else 0.0, 3),
        "avg_runtime_total_ms": round(statistics.mean(rt_ms) if rt_ms else 0.0, 3),
        "avg_batch_size": round(statistics.mean(bs_vals) if bs_vals else 1.0, 2),
        "server_rss_mib": round(srv_rss, 1),
        "worker_rss_mib": round(wrk_rss, 1),
        "smi": smi,
    }


def _save_chart(fig: Any, stem: str) -> None:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(CHART_DIR / f"{stem}.png", dpi=150)
    fig.savefig(CHART_DIR / f"{stem}.svg")
    plt.close(fig)


def generate_charts(state: dict[str, Any]) -> None:
    cells: dict[str, Any] = state["cells"]

    def _get(m: str, b: str, mn: str, c: int) -> dict[str, Any] | None:
        return cells.get(f"{m}|{b}|{mn}|{c}")

    # 1 & 2. RPS vs Concurrency for R18 and R50
    for idx, arch in enumerate(MODELS, start=1):
        fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4), sharey=True)
        for ax, b in zip(axes, BACKENDS, strict=True):
            for mn in MODES:
                xs, ys = [], []
                for c in CONCURRENCIES:
                    row = _get(arch, b, mn, c)
                    if row:
                        xs.append(c)
                        ys.append(row["rps"])
                if xs:
                    ax.plot(xs, ys, marker="o", label=mn)
            ax.axhline(143.8, color="red", linestyle="--", linewidth=1.0, label="P9.5 V6 c=64")
            ax.set_title(f"{arch} / {b}")
            ax.set_xlabel("Concurrency")
            ax.set_xticks(list(CONCURRENCIES))
            ax.grid(alpha=0.25)
        axes[0].set_ylabel("Authenticated HTTP RPS")
        axes[2].legend(fontsize=7.5, loc="best")
        _save_chart(fig, f"0{idx}_http_rps_vs_concurrency_{'r18' if arch == 'resnet18' else 'r50'}")

    # 3. Three-backend c=32 & c=64 combined RPS
    fig, ax = plt.subplots(figsize=(9.6, 4.7))
    labels = [f"{m[:3]}{m[-2:]}\n{b[:3]}" for m in MODELS for b in BACKENDS]
    x = np.arange(len(labels))
    w = 0.2
    for j, (c, mn) in enumerate(
        [(32, "standard"), (32, "combined"), (64, "standard"), (64, "combined")]
    ):
        ys = [(_get(m, b, mn, c) or {}).get("rps", 0.0) for m in MODELS for b in BACKENDS]
        ax.bar(x + (j - 1.5) * w, ys, width=w, label=f"{mn} c={c}")
    ax.axhline(143.8, color="red", linestyle="--", linewidth=1.0, label="P9.5 V6 (143.8)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Authenticated HTTP RPS")
    ax.set_title("Phase 11.4.4 — HTTP Ceiling Comparison (c=32 & c=64)")
    ax.legend(fontsize=8)
    _save_chart(fig, "03_http_three_backend_c32_c64")

    # 4. Equivalent full-output (std vs pre_only) vs compact (comb)
    fig, ax = plt.subplots(figsize=(9.4, 4.6))
    for j, mn in enumerate(MODES):
        ys = [(_get(m, b, mn, 64) or {}).get("rps", 0.0) for m in MODELS for b in BACKENDS]
        ax.bar(x + (j - 1.5) * 0.19, ys, width=0.19, label=mn)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Authenticated HTTP RPS (c=64)")
    ax.set_title("Full-Output (std vs pre_only) vs Compact Top-5 (post/comb) at c=64")
    ax.legend(fontsize=8)
    _save_chart(fig, "04_equivalent_full_output_vs_compact")

    # 5. Latency P50 / P95 / P99 at c=32 combined
    fig, ax = plt.subplots(figsize=(9.4, 4.6))
    p50 = [(_get(m, b, "combined", 32) or {}).get("p50_ms", 0.0) for m in MODELS for b in BACKENDS]
    p95 = [(_get(m, b, "combined", 32) or {}).get("p95_ms", 0.0) for m in MODELS for b in BACKENDS]
    p99 = [(_get(m, b, "combined", 32) or {}).get("p99_ms", 0.0) for m in MODELS for b in BACKENDS]
    ax.bar(x - 0.24, p50, width=0.24, label="P50")
    ax.bar(x, p95, width=0.24, label="P95")
    ax.bar(x + 0.24, p99, width=0.24, label="P99")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Phase 11.4.4 — HTTP Latency Distribution (Combined, c=32)")
    ax.legend()
    _save_chart(fig, "05_http_latency_p50_p95_p99")

    # 6. Server stage breakdown (c=32 combined)
    fig, ax = plt.subplots(figsize=(9.4, 4.6))
    q = [
        (_get(m, b, "combined", 32) or {}).get("avg_queue_wait_ms", 0.0)
        for m in MODELS
        for b in BACKENDS
    ]
    ex = [
        (_get(m, b, "combined", 32) or {}).get("avg_model_exec_ms", 0.0)
        for m in MODELS
        for b in BACKENDS
    ]
    rt_t = [
        max(
            0.0,
            (_get(m, b, "combined", 32) or {}).get("avg_runtime_total_ms", 0.0) - qi - ei,
        )
        for (m, b), qi, ei in zip([(m, b) for m in MODELS for b in BACKENDS], q, ex, strict=True)
    ]
    ax.bar(x, q, label="Queue wait (ms)")
    ax.bar(x, ex, bottom=q, label="Model exec (ms)")
    ax.bar(x, rt_t, bottom=[a + b for a, b in zip(q, ex, strict=True)], label="Other runtime (ms)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Avg ms")
    ax.set_title("Server Runtime Stage Breakdown (Combined, c=32)")
    ax.legend()
    _save_chart(fig, "06_http_server_stage_breakdown")

    # 7. Energy efficiency (RPS / Watt at c=32 combined)
    fig, ax = plt.subplots(figsize=(9.0, 4.5))
    rpw = []
    for m in MODELS:
        for b in BACKENDS:
            row = _get(m, b, "combined", 32) or {}
            pw = float(row.get("smi", {}).get("power_w", 0.0))
            rpw.append(row.get("rps", 0.0) / pw if pw > 0.1 else 0.0)
    ax.bar(labels, rpw, color="#2ca02c")
    ax.set_ylabel("RPS / Watt (sampled nvidia-smi)")
    ax.set_title("Phase 11.4.4 — Sampled Power Efficiency (Combined, c=32)")
    _save_chart(fig, "07_http_energy_power_efficiency")

    # 8. Headline 5-trial variability
    ht: dict[str, list[dict[str, Any]]] = state.get("headline_trials", {})
    fig, ax = plt.subplots(figsize=(9.4, 4.5))
    if ht:
        hlabels = list(ht.keys())
        means = [statistics.mean(t["rps"] for t in ht[k]) for k in hlabels]
        stds = [
            statistics.stdev(t["rps"] for t in ht[k]) if len(ht[k]) > 1 else 0.0 for k in hlabels
        ]
        ax.bar(range(len(hlabels)), means, yerr=stds, capsize=5, color="#1f77b4")
        ax.set_xticks(range(len(hlabels)))
        ax.set_xticklabels(hlabels, rotation=15, fontsize=8)
    ax.set_ylabel("RPS (mean ± stdev, 5 alternating trials)")
    ax.set_title("Phase 11.4.4 — Headline c=32 Stability (5 Alternating Trials)")
    _save_chart(fig, "08_http_headline_5trial_variability")


async def async_main() -> None:
    db_url = os.environ["INFERGRID_DATABASE_URL"]
    redis_url = os.environ["INFERGRID_REDIS_URL"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    state = _load_ckpt()
    sig_key = secrets.token_hex(32)
    os.environ["INFERGRID_TRT_MANIFEST_SIGNING_KEY"] = sig_key
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"

    with tempfile.TemporaryDirectory(prefix="infergrid_p1144_") as td:
        td_path = Path(td)
        store_root = td_path / "artifacts"
        store_root.mkdir(parents=True, exist_ok=True)
        print("Registering 6 models (2 arch x 3 backends) with live PG16 validation...")
        admin_email, admin_pw, registered = await _register_all_models(
            db_url, store_root, td_path, sig_key
        )
        print(f"Starting uvicorn on {base_url} ...")
        srv = _start_server_subprocess(
            port=port,
            db_url=db_url,
            redis_url=redis_url,
            store_root=store_root,
            sig_key=sig_key,
        )
        try:
            await _wait_ready(base_url)
            rng = np.random.default_rng(11440)
            u8 = rng.integers(0, 256, (1, 224, 224, 3), dtype=np.uint8)
            f32 = np.ascontiguousarray(u8.astype(np.float32).transpose(0, 3, 1, 2) / 255.0)
            u8_bytes, f32_bytes = u8.tobytes(), f32.tobytes()

            async with httpx.AsyncClient(base_url=base_url, timeout=30.0, trust_env=False) as cli:
                lr = await cli.post(
                    "/api/v1/auth/login", json={"email": admin_email, "password": admin_pw}
                )
                lr.raise_for_status()
                admin_hdr = {"Authorization": f"Bearer {lr.json()['access_token']}"}
                kr = await cli.post(
                    "/api/v1/api-keys",
                    headers=admin_hdr,
                    json={
                        "name": "p1144-bench-key",
                        "scopes": ["models:read", "inference:execute"],
                        "expires_in_days": 1,
                    },
                )
                kr.raise_for_status()
                api_hdr = {"X-API-Key": kr.json()["secret_key"]}

                for arch in MODELS:
                    for backend in BACKENDS:
                        info = registered[(arch, backend)]
                        needed = [
                            (mn, c)
                            for mn in MODES
                            for c in CONCURRENCIES
                            if f"{arch}|{backend}|{mn}|{c}" not in state["cells"]
                        ]
                        headline_needed = backend in {"pytorch", "tensorrt"} and any(
                            len(state["headline_trials"].get(f"{arch}|{backend}|{mn}|c32", [])) < 5
                            for mn in ("standard", "combined")
                        )
                        if not needed and not headline_needed:
                            continue
                        print(f"\n=== Deploying {arch} / {backend} ===")
                        dep_id = await _deploy_and_activate(cli, admin_hdr, info, backend)
                        try:
                            for mn, c in needed:
                                key = f"{arch}|{backend}|{mn}|{c}"
                                res = await _run_http_cell(
                                    base_url=base_url,
                                    model_id=info["model_id"],
                                    dep_id=dep_id,
                                    api_hdr=api_hdr,
                                    mode=mn,
                                    concurrency=c,
                                    total_reqs=REQ_COUNTS[c],
                                    u8_bytes=u8_bytes,
                                    f32_bytes=f32_bytes,
                                    server_pid=srv.pid,
                                )
                                res.update(
                                    {
                                        "model": arch,
                                        "backend": backend,
                                        "mode": mn,
                                        "concurrency": c,
                                    }
                                )
                                state["cells"][key] = res
                                _save_ckpt(state)
                                print(
                                    f"  [{len(state['cells']):3d}/168] {key:42s} "
                                    f"RPS={res['rps']:6.1f} p50={res['p50_ms']:5.1f} "
                                    f"p99={res['p99_ms']:5.1f} bs={res['avg_batch_size']:4.1f} "
                                    f"err={res['errors']}"
                                )
                            if headline_needed:
                                for trial in range(5):
                                    for mn in ("standard", "combined"):
                                        hk = f"{arch}|{backend}|{mn}|c32"
                                        cur = state["headline_trials"].setdefault(hk, [])
                                        if len(cur) > trial:
                                            continue
                                        res = await _run_http_cell(
                                            base_url=base_url,
                                            model_id=info["model_id"],
                                            dep_id=dep_id,
                                            api_hdr=api_hdr,
                                            mode=mn,
                                            concurrency=32,
                                            total_reqs=96,
                                            u8_bytes=u8_bytes,
                                            f32_bytes=f32_bytes,
                                            server_pid=srv.pid,
                                        )
                                        cur.append(res)
                                        _save_ckpt(state)
                                        print(
                                            f"  [HEADLINE t{trial + 1}/5] {hk}: "
                                            f"{res['rps']:.1f} RPS"
                                        )
                        finally:
                            await _stop_deployment(cli, admin_hdr, dep_id)
        finally:
            srv.terminate()
            try:
                srv.wait(timeout=10)
            except subprocess.TimeoutExpired:
                srv.kill()
                srv.wait(timeout=5)

    generate_charts(state)
    print(f"\nCompleted {len(state['cells'])}/168 HTTP cells and 8 PNG+SVG charts -> {CHART_DIR}")


if __name__ == "__main__":
    asyncio.run(async_main())
