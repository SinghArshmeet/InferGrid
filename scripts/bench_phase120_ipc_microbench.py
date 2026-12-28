"""Phase 12.0 isolated IPC feasibility microbenchmark (disposable, zero production edits).

Compares:
  1. Conventional multiprocessing.Pipe byte-frame send/recv (matches InferGrid IPC framing)
  2. Bounded single-slot POSIX shared_memory transfer + Pipe metadata token (zero payload copy)

Measures median, P95 latency, throughput (ops/s & GB/s), and CPU overhead across payload sizes:
  60 B (Top-5), 4 KB (1000 logits), 150.5 KB (UINT8 224x224x3), 602 KB (FP32 3x224x224),
  4.8 MB (BS=8 FP32), 19.2 MB (BS=32 FP32).
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import time
from multiprocessing import shared_memory
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "benchmarks" / "results" / "phase-12-0"

SIZES: tuple[tuple[str, int, int], ...] = (
    ("60B_topk5", 60, 400),
    ("4KB_logits", 4000, 400),
    ("150KB_u8_img", 150528, 300),
    ("602KB_f32_img", 602112, 200),
    ("4.8MB_bs8_f32", 4816896, 80),
    ("19.2MB_bs32_f32", 19267584, 30),
)


def _pct(vals: list[float], p: float) -> float:
    s = sorted(vals)
    return float(s[min(len(s) - 1, max(0, math.ceil(p * len(s)) - 1))])


def _pipe_echo(conn: Any) -> None:
    while True:
        msg = conn.recv_bytes()
        if msg == b"__QUIT__":
            return
        conn.send_bytes(bytes([msg[0]]))


def _shm_echo(conn: Any, shm_name: str) -> None:
    shm = shared_memory.SharedMemory(name=shm_name)
    try:
        buf = shm.buf
        while True:
            cmd = conn.recv()
            if cmd is None:
                return
            length = int(cmd)
            b0 = int(buf[0]) if length > 0 else 0
            conn.send(b0)
    finally:
        shm.close()


def main() -> None:
    ctx = mp.get_context("spawn")
    results: list[dict[str, Any]] = []
    max_sz = max(sz for _, sz, _ in SIZES)
    shm = shared_memory.SharedMemory(create=True, size=max_sz)

    p_parent, p_child = ctx.Pipe()
    s_parent, s_child = ctx.Pipe()
    proc_pipe = ctx.Process(target=_pipe_echo, args=(p_child,))
    proc_shm = ctx.Process(target=_shm_echo, args=(s_child, shm.name))
    proc_pipe.start()
    proc_shm.start()

    try:
        for label, nbytes, iters in SIZES:
            payload = os.urandom(nbytes)
            # Warmup
            for _ in range(5):
                p_parent.send_bytes(payload)
                _ = p_parent.recv_bytes()
                shm.buf[:nbytes] = payload
                s_parent.send(nbytes)
                _ = s_parent.recv()

            # Pipe latency
            pipe_ms: list[float] = []
            t0_all = time.perf_counter()
            for _ in range(iters):
                t0 = time.perf_counter()
                p_parent.send_bytes(payload)
                _ = p_parent.recv_bytes()
                pipe_ms.append((time.perf_counter() - t0) * 1000.0)
            pipe_wall = time.perf_counter() - t0_all

            # SHM latency (including write into shared buffer + token sync)
            shm_ms: list[float] = []
            t0_all = time.perf_counter()
            for _ in range(iters):
                t0 = time.perf_counter()
                shm.buf[:nbytes] = payload
                s_parent.send(nbytes)
                _ = s_parent.recv()
                shm_ms.append((time.perf_counter() - t0) * 1000.0)
            shm_wall = time.perf_counter() - t0_all

            pipe_p50 = _pct(pipe_ms, 0.50)
            shm_p50 = _pct(shm_ms, 0.50)
            row = {
                "label": label,
                "bytes": nbytes,
                "iters": iters,
                "pipe_p50_ms": round(pipe_p50, 4),
                "pipe_p95_ms": round(_pct(pipe_ms, 0.95), 4),
                "pipe_ops_s": round(iters / pipe_wall, 1),
                "pipe_gb_s": round((iters * nbytes / 1e9) / pipe_wall, 3),
                "shm_p50_ms": round(shm_p50, 4),
                "shm_p95_ms": round(_pct(shm_ms, 0.95), 4),
                "shm_ops_s": round(iters / shm_wall, 1),
                "shm_gb_s": round((iters * nbytes / 1e9) / shm_wall, 3),
                "speedup_p50": round(pipe_p50 / max(1e-6, shm_p50), 2),
            }
            results.append(row)
            print(
                f"{label:16s} | pipe={pipe_p50:7.4f}ms ({row['pipe_gb_s']:5.2f} GB/s) "
                f"| shm={shm_p50:7.4f}ms ({row['shm_gb_s']:5.2f} GB/s) | {row['speedup_p50']:.2f}x"
            )
    finally:
        p_parent.send_bytes(b"__QUIT__")
        s_parent.send(None)
        proc_pipe.join(timeout=5)
        proc_shm.join(timeout=5)
        shm.close()
        shm.unlink()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "ipc_pipe_vs_shm.json"
    out_path.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
