"""Phase 11.5 extended continuous reliability & resource soak (default 60 minutes).

Drives a real loopback TCP uvicorn FastAPI server backed by disposable PostgreSQL 16,
authenticated Redis 7, DeploymentController, dynamic batching, and spawned CUDA worker.

Exercises mixed workloads:
  - Standard FP32, native preprocess_only, postprocess_only, and combined UINT8 Top-5
  - Mixed batch sizes (1, 2, 4)
  - PyTorch CUDA and TensorRT 11.5 deployment stop/reload transitions
  - Expected validation rejections (422) and short deadlines (timeout handling)
  - Safe client request cancellations

Samples telemetry every 8 seconds and aborts cleanly if GPU temp >= 88 C or VRAM < 512 MiB.
Writes resumable telemetry JSON to gitignored benchmarks/results/phase-11-5/phase115_soak.json
and 4 PNG + SVG time-series charts to docs/benchmarks/charts/phase-11-5/.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import secrets
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scripts.bench_phase1144_http_matrix import (
    _child_pids,
    _deploy_and_activate,
    _free_port,
    _headers_for_mode,
    _proc_rss_mib,
    _register_all_models,
    _smi,
    _start_server_subprocess,
    _stop_deployment,
    _wait_ready,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "benchmarks" / "results" / "phase-11-5"
OUT_JSON = OUT_DIR / "phase115_soak.json"
CHART_DIR = REPO_ROOT / "docs" / "benchmarks" / "charts" / "phase-11-5"


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return float(s[min(len(s) - 1, max(0, math.ceil(p * len(s)) - 1))])


def _proc_fds_threads(pid: int) -> tuple[int, int]:
    fds = 0
    threads = 0
    try:
        fds = len(list(Path(f"/proc/{pid}/fd").iterdir()))
    except OSError:
        fds = 0
    try:
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("Threads:"):
                threads = int(line.split()[1])
                break
    except OSError:
        threads = 0
    return fds, threads


def _save_json(payload: dict[str, Any]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = OUT_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, OUT_JSON)


def _save_chart(fig: Any, stem: str) -> None:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(CHART_DIR / f"{stem}.png", dpi=150)
    fig.savefig(CHART_DIR / f"{stem}.svg")
    plt.close(fig)


def generate_soak_charts(payload: dict[str, Any]) -> None:
    ts: list[dict[str, Any]] = payload["samples"]
    if not ts:
        return
    mins = [s["elapsed_s"] / 60.0 for s in ts]

    # 1. Throughput & latency
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.2, 6.8), sharex=True)
    ax1.plot(mins, [s["window_rps"] for s in ts], color="#1f77b4", label="Window RPS")
    ax1.set_ylabel("RPS")
    ax1.set_title("Phase 11.5 — Reliability Soak Throughput & Latency")
    ax1.grid(alpha=0.25)
    ax1.legend()
    ax2.plot(mins, [s["window_p50_ms"] for s in ts], label="P50 (ms)")
    ax2.plot(mins, [s["window_p95_ms"] for s in ts], label="P95 (ms)")
    ax2.plot(mins, [s["window_p99_ms"] for s in ts], label="P99 (ms)")
    ax2.set_xlabel("Elapsed Minutes")
    ax2.set_ylabel("Latency (ms)")
    ax2.grid(alpha=0.25)
    ax2.legend()
    _save_chart(fig, "01_soak_throughput_and_latency")

    # 2. Memory RSS & VRAM
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.2, 6.8), sharex=True)
    ax1.plot(mins, [s["server_rss_mib"] for s in ts], label="Server RSS (MiB)")
    ax1.plot(mins, [s["worker_rss_mib"] for s in ts], label="Worker RSS (MiB)")
    ax1.set_ylabel("Host RSS (MiB)")
    ax1.set_title("Phase 11.5 — Host RSS & GPU VRAM Over Time")
    ax1.grid(alpha=0.25)
    ax1.legend()
    ax2.plot(mins, [s["gpu_alloc_mib"] for s in ts], label="PyTorch Alloc (MiB)")
    ax2.plot(mins, [s["gpu_res_mib"] for s in ts], label="PyTorch Reserved (MiB)")
    ax2.plot(mins, [s["nvml_mem_used_mib"] for s in ts], label="NVML Used (MiB)")
    ax2.set_xlabel("Elapsed Minutes")
    ax2.set_ylabel("VRAM (MiB)")
    ax2.grid(alpha=0.25)
    ax2.legend()
    _save_chart(fig, "02_soak_memory_rss_and_vram")

    # 3. FDs, threads & queue depth
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.2, 6.8), sharex=True)
    ax1.plot(mins, [s["server_fds"] for s in ts], label="Server FDs")
    ax1.plot(mins, [s["worker_fds"] for s in ts], label="Worker FDs")
    ax1.set_ylabel("Open FDs")
    ax1.set_title("Phase 11.5 — File Descriptors, Threads & Queue Depth")
    ax1.grid(alpha=0.25)
    ax1.legend()
    ax2.plot(mins, [s["server_threads"] for s in ts], label="Server Threads")
    ax2.plot(mins, [s["worker_threads"] for s in ts], label="Worker Threads")
    ax2.plot(mins, [s["queue_depth"] for s in ts], label="Queue Depth")
    ax2.set_xlabel("Elapsed Minutes")
    ax2.set_ylabel("Count")
    ax2.grid(alpha=0.25)
    ax2.legend()
    _save_chart(fig, "03_soak_fds_threads_and_queue")

    # 4. GPU thermal, power & clocks
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.2, 6.8), sharex=True)
    ax1.plot(mins, [s["temp_c"] for s in ts], color="#d62728", label="Temp (C)")
    ax1.plot(mins, [s["power_w"] for s in ts], color="#ff7f0e", label="Power (W)")
    ax1.set_ylabel("Temp C / Power W")
    ax1.set_title("Phase 11.5 — GPU Thermal, Power & Clock Stability")
    ax1.grid(alpha=0.25)
    ax1.legend()
    ax2.plot(mins, [s["sm_mhz"] for s in ts], color="#2ca02c", label="SM Clock (MHz)")
    ax2.plot(mins, [s["util_pct"] for s in ts], color="#9467bd", label="GPU Util (%)")
    ax2.set_xlabel("Elapsed Minutes")
    ax2.set_ylabel("MHz / %")
    ax2.grid(alpha=0.25)
    ax2.legend()
    _save_chart(fig, "04_soak_gpu_thermal_power_clocks")


async def run_soak(duration_s: int, sample_interval_s: float) -> None:
    db_url = os.environ["INFERGRID_DATABASE_URL"]
    redis_url = os.environ["INFERGRID_REDIS_URL"]
    sig_key = secrets.token_hex(32)
    os.environ["INFERGRID_TRT_MANIFEST_SIGNING_KEY"] = sig_key
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    rng_np = np.random.default_rng(11500)
    rng_py = random.Random(11500)  # noqa: S311

    inputs_u8 = {
        bs: rng_np.integers(0, 256, (bs, 224, 224, 3), dtype=np.uint8).tobytes() for bs in (1, 2, 4)
    }
    inputs_f32 = {
        bs: np.ascontiguousarray(
            np.frombuffer(inputs_u8[bs], dtype=np.uint8)
            .reshape(bs, 224, 224, 3)
            .astype(np.float32)
            .transpose(0, 3, 1, 2)
            / 255.0
        ).tobytes()
        for bs in (1, 2, 4)
    }

    with tempfile.TemporaryDirectory(prefix="infergrid_p115_") as td:
        td_path = Path(td)
        store_root = td_path / "artifacts"
        store_root.mkdir(parents=True, exist_ok=True)
        admin_email, admin_pw, registered = await _register_all_models(
            db_url, store_root, td_path, sig_key
        )
        srv = _start_server_subprocess(
            port=port,
            db_url=db_url,
            redis_url=redis_url,
            store_root=store_root,
            sig_key=sig_key,
        )
        samples: list[dict[str, Any]] = []
        transitions: list[dict[str, Any]] = []
        total_ok = 0
        expected_4xx = 0
        unexpected_err = 0
        cancelled_cnt = 0
        aborted_reason: str | None = None
        start_wall = time.monotonic()

        try:
            await _wait_ready(base_url)
            async with httpx.AsyncClient(
                base_url=base_url,
                timeout=30.0,
                limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
                trust_env=False,
            ) as cli:
                lr = await cli.post(
                    "/api/v1/auth/login", json={"email": admin_email, "password": admin_pw}
                )
                lr.raise_for_status()
                admin_hdr = {"Authorization": f"Bearer {lr.json()['access_token']}"}
                kr = await cli.post(
                    "/api/v1/api-keys",
                    headers=admin_hdr,
                    json={
                        "name": "p115-soak-key",
                        "scopes": ["models:read", "inference:execute"],
                        "expires_in_days": 1,
                    },
                )
                kr.raise_for_status()
                api_hdr = {"X-API-Key": kr.json()["secret_key"]}

                # Deploy initial PyTorch ResNet-18 model
                active_pair: tuple[str, str] = ("resnet18", "pytorch")
                active_info = registered[active_pair]
                active_dep_id = await _deploy_and_activate(
                    cli, admin_hdr, active_info, active_pair[1]
                )
                dep_lock = asyncio.Lock()

                window_lats: list[float] = []
                window_ok = 0
                stop_ev = asyncio.Event()
                win_lock = asyncio.Lock()

                async def _worker_loop(wid: int) -> None:
                    nonlocal total_ok, expected_4xx, unexpected_err, cancelled_cnt, window_ok
                    while not stop_ev.is_set():
                        roll = rng_py.random()
                        async with dep_lock:
                            cur_mid = active_info["model_id"]
                            cur_dep = active_dep_id
                        url = f"/api/v1/inference/{cur_mid}/binary"

                        # 3% expected validation failures
                        if roll < 0.03:
                            bad_hdrs = {
                                **api_hdr,
                                "Content-Type": "application/octet-stream",
                                "X-Deployment-Id": cur_dep,
                                "X-Tensor-Shape": "1,224,224,3",
                                "X-Tensor-DType": "uint8",
                            }
                            try:
                                r = await cli.post(url, headers=bad_hdrs, content=inputs_u8[1])
                                if r.status_code in {400, 422}:
                                    expected_4xx += 1
                                else:
                                    unexpected_err += 1
                            except httpx.HTTPError:
                                unexpected_err += 1
                            await asyncio.sleep(0.02)
                            continue

                        # 2% short-deadline / cancellation stress
                        if roll < 0.05:
                            hdrs, use_u8 = _headers_for_mode(api_hdr, cur_dep, "combined")
                            hdrs["X-Timeout-Ms"] = "10"
                            body = inputs_u8[1] if use_u8 else inputs_f32[1]
                            try:
                                task = asyncio.create_task(
                                    cli.post(url, headers=hdrs, content=body)
                                )
                                await asyncio.sleep(0.004)
                                task.cancel()
                                try:
                                    r = await task
                                    if r.status_code in {200, 504, 429, 503}:
                                        expected_4xx += 1
                                except asyncio.CancelledError:
                                    cancelled_cnt += 1
                            except httpx.HTTPError:
                                expected_4xx += 1
                            await asyncio.sleep(0.01)
                            continue

                        # 95% normal mixed-mode / mixed-batch inference
                        mode = rng_py.choice(
                            ("standard", "preprocess_only", "postprocess_only", "combined")
                        )
                        bs = rng_py.choice((1, 1, 1, 2, 4))
                        hdrs, use_u8 = _headers_for_mode(api_hdr, cur_dep, mode)
                        hdrs["X-Tensor-Shape"] = f"{bs},224,224,3" if use_u8 else f"{bs},3,224,224"
                        body = inputs_u8[bs] if use_u8 else inputs_f32[bs]
                        t0 = time.perf_counter()
                        try:
                            r = await cli.post(url, headers=hdrs, content=body)
                        except httpx.HTTPError:
                            unexpected_err += 1
                            await asyncio.sleep(0.02)
                            continue
                        dt = (time.perf_counter() - t0) * 1000.0
                        if r.status_code == 200:
                            async with win_lock:
                                total_ok += 1
                                window_ok += 1
                                window_lats.append(dt)
                        elif r.status_code in {409, 429, 503, 504}:
                            # Transient drain during intentional model reload
                            expected_4xx += 1
                        else:
                            unexpected_err += 1
                        # Gentle pacing so laptop GPU stays in sustainable thermal envelope
                        await asyncio.sleep(0.005 * (1 + (wid % 2)))

                async def _lifecycle_loop() -> None:
                    nonlocal active_pair, active_info, active_dep_id
                    cycle_order = [
                        ("resnet18", "tensorrt"),
                        ("resnet18", "pytorch"),
                        ("resnet50", "tensorrt"),
                        ("resnet18", "onnxruntime"),
                        ("resnet18", "pytorch"),
                    ]
                    idx = 0
                    while not stop_ev.is_set():
                        # Trigger controlled stop+reload roughly every 6 minutes
                        await asyncio.sleep(min(360.0, max(30.0, duration_s / 4.0)))
                        if stop_ev.is_set():
                            break
                        nxt_pair = cycle_order[idx % len(cycle_order)]
                        idx += 1
                        nxt_info = registered[nxt_pair]
                        old_dep = active_dep_id
                        try:
                            new_dep = await _deploy_and_activate(
                                cli, admin_hdr, nxt_info, nxt_pair[1]
                            )
                            async with dep_lock:
                                active_pair = nxt_pair
                                active_info = nxt_info
                                active_dep_id = new_dep
                            await _stop_deployment(cli, admin_hdr, old_dep)
                            transitions.append(
                                {
                                    "elapsed_s": round(time.monotonic() - start_wall, 1),
                                    "to": f"{nxt_pair[0]}/{nxt_pair[1]}",
                                    "status": "ok",
                                }
                            )
                        except Exception as exc:
                            transitions.append(
                                {
                                    "elapsed_s": round(time.monotonic() - start_wall, 1),
                                    "to": f"{nxt_pair[0]}/{nxt_pair[1]}",
                                    "status": f"err:{type(exc).__name__}",
                                }
                            )

                workers = [asyncio.create_task(_worker_loop(i)) for i in range(6)]
                life_task = asyncio.create_task(_lifecycle_loop())
                last_t = time.monotonic()

                try:
                    while (time.monotonic() - start_wall) < duration_s:
                        await asyncio.sleep(sample_interval_s)
                        now = time.monotonic()
                        dt_w = max(1e-6, now - last_t)
                        last_t = now
                        async with win_lock:
                            lats = window_lats
                            window_lats = []
                            w_ok = window_ok
                            window_ok = 0

                        smi = _smi()
                        srv_rss = _proc_rss_mib(srv.pid)
                        srv_fds, srv_thr = _proc_fds_threads(srv.pid)
                        kids = _child_pids(srv.pid)
                        wrk_rss = sum(_proc_rss_mib(p) for p in kids)
                        wrk_fds = sum(_proc_fds_threads(p)[0] for p in kids)
                        wrk_thr = sum(_proc_fds_threads(p)[1] for p in kids)

                        rt_st: dict[str, Any] = {}
                        mem_st: dict[str, Any] = {}
                        try:
                            rs = await cli.get("/api/v1/runtime/status", headers=admin_hdr)
                            if rs.status_code == 200:
                                rt_st = rs.json()
                            rm = await cli.get("/api/v1/runtime/memory", headers=admin_hdr)
                            if rm.status_code == 200:
                                mem_st = rm.json()
                        except httpx.HTTPError:
                            pass

                        mem_d = rt_st.get("memory") or {}
                        snap_d = mem_st.get("snapshot") or {}
                        g_alloc = float(mem_d.get("gpu_allocated_mib") or 0.0)
                        g_res = float(mem_d.get("gpu_reserved_mib") or 0.0)
                        g_free = float(
                            snap_d.get("device_free_mib") or mem_d.get("gpu_free_mib") or 0.0
                        )
                        sample = {
                            "elapsed_s": round(now - start_wall, 1),
                            "active_model": f"{active_pair[0]}/{active_pair[1]}",
                            "total_ok": total_ok,
                            "expected_4xx": expected_4xx,
                            "unexpected_err": unexpected_err,
                            "cancelled": cancelled_cnt,
                            "window_rps": round(w_ok / dt_w, 2),
                            "window_p50_ms": round(_pct(lats, 0.50), 2),
                            "window_p95_ms": round(_pct(lats, 0.95), 2),
                            "window_p99_ms": round(_pct(lats, 0.99), 2),
                            "queue_depth": int(rt_st.get("queue_depth", 0)),
                            "worker_alive": bool(rt_st.get("worker_alive", False)),
                            "worker_count": len(kids),
                            "server_rss_mib": round(srv_rss, 1),
                            "worker_rss_mib": round(wrk_rss, 1),
                            "server_fds": srv_fds,
                            "worker_fds": wrk_fds,
                            "server_threads": srv_thr,
                            "worker_threads": wrk_thr,
                            "gpu_alloc_mib": round(g_alloc, 2),
                            "gpu_res_mib": round(g_res, 2),
                            "gpu_free_mib": round(g_free, 1),
                            "temp_c": smi["temp_c"],
                            "power_w": smi["power_w"],
                            "sm_mhz": smi["sm_mhz"],
                            "util_pct": smi["util_pct"],
                            "nvml_mem_used_mib": smi["mem_used_mib"],
                        }
                        samples.append(sample)
                        if len(samples) % 5 == 0 or len(samples) == 1:
                            print(
                                f"[{sample['elapsed_s']:6.0f}s] {sample['active_model']:20s} "
                                f"ok={total_ok} err={unexpected_err} "
                                f"rps={sample['window_rps']:5.1f} "
                                f"p95={sample['window_p95_ms']:5.1f}ms "
                                f"srv={srv_rss:5.0f}MB wrk={wrk_rss:5.0f}MB "
                                f"T={smi['temp_c']}C free={g_free:5.0f}MB"
                            )
                        _save_json(
                            {
                                "phase": "11.5",
                                "duration_target_s": duration_s,
                                "aborted_reason": aborted_reason,
                                "transitions": transitions,
                                "samples": samples,
                            }
                        )
                        if smi["temp_c"] >= 88:
                            aborted_reason = f"thermal_limit:{smi['temp_c']}C"
                            break
                        if g_free > 0 and g_free < 512.0:
                            aborted_reason = f"low_vram:{g_free:.1f}MiB"
                            break
                finally:
                    stop_ev.set()
                    for t in workers:
                        t.cancel()
                    life_task.cancel()
                    await asyncio.gather(*workers, life_task, return_exceptions=True)

                # Stop active deployment and capture post-workload recovery snapshot
                await _stop_deployment(cli, admin_hdr, active_dep_id)
                await asyncio.sleep(2.0)
                final_smi = _smi()
                final_kids = _child_pids(srv.pid)
                recovery = {
                    "server_rss_mib": round(_proc_rss_mib(srv.pid), 1),
                    "worker_rss_mib": round(sum(_proc_rss_mib(p) for p in final_kids), 1),
                    "worker_count": len(final_kids),
                    "smi": final_smi,
                }
        finally:
            srv.terminate()
            try:
                srv.wait(timeout=10)
            except subprocess.TimeoutExpired:
                srv.kill()
                srv.wait(timeout=5)

    final_payload = {
        "phase": "11.5",
        "duration_target_s": duration_s,
        "duration_actual_s": round(time.monotonic() - start_wall, 1),
        "aborted_reason": aborted_reason,
        "total_ok": total_ok,
        "expected_4xx": expected_4xx,
        "unexpected_err": unexpected_err,
        "cancelled": cancelled_cnt,
        "transitions": transitions,
        "recovery": recovery,
        "samples": samples,
    }
    _save_json(final_payload)
    generate_soak_charts(final_payload)
    print(
        f"Soak complete: ok={total_ok} exp4xx={expected_4xx} unexp={unexpected_err} "
        f"canc={cancelled_cnt} samples={len(samples)} aborted={aborted_reason}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration-s", type=int, default=3600)
    parser.add_argument("--sample-interval-s", type=float, default=8.0)
    args = parser.parse_args()
    asyncio.run(run_soak(args.duration_s, args.sample_interval_s))


if __name__ == "__main__":
    main()
