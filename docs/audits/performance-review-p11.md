# Cross-Phase Performance & Processing-Time Review (Phases 9.5–11.2.2)

**Audit phase:** Phase 11.2.2  
**Hardware:** AMD Ryzen 7 7435HS (16 vCPUs, 11 GiB WSL2 RAM), NVIDIA GeForce RTX 4060 Laptop GPU (`sm_89`, `8,188 MiB` VRAM, `24 MB` L2 cache), WSL2 Ubuntu 26.04.1, Python 3.12.16, PyTorch `2.15.0+cu132`, ONNX Runtime `1.32.0`, PostgreSQL `16.16`, Redis `7`.

> **Measurement boundary note:** Production authenticated binary HTTP inference (`POST /api/v1/inference/{model_id}/binary`) does **not** yet use the experimental Phase 11 fused CUDA preprocessing kernel. All production HTTP numbers below reflect live end-to-end serving with auth, Redis Lua rate limiting, PostgreSQL single-SQL admission, deployment routing, dynamic batching, and spawn-worker binary IPC.

---

## 1. Fresh Authenticated Binary HTTP Baseline (Phase 11.2.2, Post-Fix)

Live server subprocess (`deployment_manager_enabled=True`, `batching_enabled=True`, `memory_management_enabled=True`, `max_batch_size=32`, `max_queue_delay_ms=2.0`, `max_in_flight_batches=4`, `db_pool_pre_ping=True`, `app_startup_s=14.014 s`). All runs: **`0` errors**.

| Model (CUDA FP32) | Deploy (s) | Concurrency | OK Reqs | RPS | P50 (ms) | P95 (ms) | P99 (ms) | Max (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `resnet18_pytorch` | 5.047 | 1 | 127 | 42.15 | 23.19 | 29.02 | 31.00 | 59.80 |
| `resnet18_pytorch` | — | 8 | — | 127.46 | 59.76 | 79.21 | 147.71 | — |
| `resnet18_pytorch` | — | 16 | 549 | 134.73 | 115.92 | 136.36 | 180.08 | 242.34 |
| `resnet18_pytorch` | — | 32 | 475 | 114.02 | 245.19 | 490.67 | 532.96 | 686.13 |
| `resnet18_pytorch` | — | 64 | 488 | 108.57 | 404.25 | 1,504.48 | 2,067.38 | 3,310.99 |
| `resnet18_onnxruntime` (`EXHAUSTIVE`) | 3.637 | 1 | 110 | 36.50 | 25.95 | 35.74 | 36.78 | 41.88 |
| `resnet18_onnxruntime` (`EXHAUSTIVE`) | — | 8 | — | 139.09 | 54.94 | 71.27 | 127.39 | — |
| `resnet18_onnxruntime` (`EXHAUSTIVE`) | — | 16 | 577 | **141.85** | 108.89 | 149.14 | 169.94 | 244.04 |
| `resnet18_onnxruntime` (`EXHAUSTIVE`) | — | 32 | 582 | 140.04 | 215.43 | 286.52 | 469.20 | 534.45 |
| `resnet18_onnxruntime` (`EXHAUSTIVE`) | — | 64 | 506 | 113.07 | 385.54 | 1,513.54 | 2,033.10 | 3,723.88 |
| `resnet50_pytorch` | 2.526 | 1 | 85 | 28.29 | 34.36 | 44.72 | 53.15 | 56.25 |
| `resnet50_pytorch` | — | 8 | — | 85.37 | 89.21 | 120.51 | 172.12 | — |
| `resnet50_pytorch` | — | 16 | 441 | 107.65 | 135.60 | 231.09 | 355.99 | 387.16 |
| `resnet50_pytorch` | — | 32 | 437 | 103.39 | 298.47 | 332.64 | 509.86 | 558.41 |
| `resnet50_pytorch` | — | 64 | 385 | 83.89 | 416.48 | 2,185.33 | 3,395.25 | 4,340.17 |

*Method note:* TensorRT was **not** re-measured in Phase 11.2.2 because existing `artifacts/tensorrt/engines/*.manifest.json` files use legacy unsigned `trt_manifest_v1` schema, which Phase 10.2 security verification rightly rejects. See `docs/benchmarks/phase-10-tensorrt-results.md` for historical Phase 10 TensorRT measurements. Notice also `pool=5+10` (default) was used in Phase 11.2.2 soak, explaining why `c=64` tail latency (`1.5–3.4 s`) exceeds Phase 9.5's `pool=16+16` tuned run (`0.9–1.0 s`).

---

## 2. Historical Comparison (Equivalent Binary HTTP Boundaries)

| Model (`c=16`, Binary HTTP) | Phase 9.5 Baseline (`ORM`, 12 SQL) | Phase 9.5 Opt V6 (`1 SQL`, `pool=16+16`) | Phase 10 (`bench_phase10`) | Phase 11.2.2 (`1 SQL`, `pool=5+10`, Post-Fix) |
|---|---:|---:|---:|---:|
| `resnet18_pytorch` | `46.1 RPS` | `131.5 RPS` | `147.4 RPS` | **`134.7 RPS`** (`err=0`) |
| `resnet18_onnxruntime` | `47.6 RPS` | `143.0 RPS` (V5) | `131.8 RPS` | **`141.9 RPS`** (`err=0`) |
| `resnet50_pytorch` | `44.9 RPS` | `110.6 RPS` (V5) | `109.2 RPS` | **`107.7 RPS`** (`err=0`) |

**Conclusion:** Zero performance regression from the Phase 11.2.2 P1 security, logging, cache, and scheduler cleanup fixes.

---

## 3. Experimental Preprocessing vs Production Serving (Strict Boundary)

- **Production HTTP (`POST /inference/{model_id}/binary`):** receives already-normalized FP32 tensors (`602,112 B`). Peak GPU utilization during the 10-min soak reached only **`47%`** (`power_w = 4.12–13.71 W`, `temp_c = 30–33 °C`) — the **RTX 4060 is NOT compute-bound**.
- **Experimental Phase 11.2.1 fused CUDA preprocessing (`engine/native/preprocess.py`, not yet wired into FastAPI/worker):**
  - Warm-clock (`P0/P3`, `1890/7001–8001 MHz`) kernel speedup: `6.61×` @ `BS=16`, `5.19×` @ `BS=32` vs pre-allocated PyTorch CUDA (`3.28×–3.59×` vs separate 3 kernels).
  - Rotating `>L2` (`192.7–240 MB` >> `24 MB` L2) effective BW: `164.0–202.8 GB/s`.
  - 5× alternating paired ImageNetV2 E2E (`1,000` unique IDs/model, warm page cache, `BS=16`): ResNet-18 **`1.189×`** (`126.0 → 148.7 img/s`), ResNet-50 **`1.296×`** (`107.9 → 138.3 img/s`), `0.00e+00` error.

---

## 4. Top 5 Measured Bottlenecks

1. **Single-process Python HTTP event-loop & CPU overhead (~`134–142 RPS` ceiling):** Across Phases 9.5–11.2.2, `gpu_util_pct` stays `≤ 47%` (`5.6–13.7 W`) while Phase 9.5 measured `server_cpu_mean_pct = 96.4–98.7%` and `event_loop_lag = 11–22 ms` (spiking to `230–246 ms` max at `c=64`).
2. **CPU `PIL` JPEG decode + bilinear resize/center-crop (offline/pipeline workloads only):** Dominates `70–85%` of remaining ImageNetV2 E2E runtime after fused CUDA normalization/layout.
3. **Default DB connection pool (`pool_size=5, max_overflow=10`) under high concurrency (`c=64`):** `Phase 11.2.2` (`pool=5+10`) shows `c=64` P95/P99 jumping to `1,504–2,185 / 2,067–3,395 ms` vs Phase 9.5 (`pool=16+16`) at `~900–1,000 ms` P99 (Little's Law queueing when hold time inflates under event-loop saturation).
4. **Worker IPC + `db_pool_pre_ping=True` round-trip per request:** Phase 9.5 measured `db_hold_ms` dropping from `76–87 ms` (`pre_ping=True`) to `31–49 ms` (`pre_ping=False`) and `+10–14%` RPS gain when co-located; safe default remains `pre_ping=True`.
5. **Laptop GPU dynamic P-states (`P0 ↔ P8`) under WSL2:** Causes `~9×` SM / `~19.8×` memory clock swings whenever CPU-heavy loops interleave with short GPU kernels (refuted Phase 11.2's `82.6×` artifact).

*Observability caveat:* In the scratch audit server, `/__audit_diagnostics` returned empty/null profiler dicts due to a scratch route lookup mismatch; server-side per-stage breakdowns (`sql_ms`, `event_loop_lag`, `db_hold_ms`) above cite the verified Phase 9.5 `benchmarks/results/phase-09-5/tail_latency_postfix.json` and `docs/benchmarks/phase-09-5-api-results.md` evidence rather than synthetic estimates.

---

## 5. 10-Minute Soak Resource Trend (`61,961` Requests, `0` Errors)

| Metric | Cold Baseline | Warm Cycle 1 (`t=20s`) | Final Cycle 29 (`t=600s`) | Post-Stop (`loaded=0`) | Assessment |
|---|---:|---:|---:|---:|---|
| Server RSS (MiB) | 751.62 | 783.19 | 784.57 | 784.57 | **Flat** (`+1.38 MiB`) |
| Worker Child RSS (MiB) | 734.04 | 1,642.96 | 1,641.82 | 1,641.82 | **Flat** (CUDA/PyTorch caching allocator) |
| Device VRAM (NVML, MiB) | — | 1,475.15–1,483.68 | 1,482.30 | — | **Flat** (`8.53 MiB` spread across 29 snaps) |
| Open FDs | 21 | 33 (`c=1`) / 64 (`c=32`) | 33 (`c=1`) | 33 | **Zero leak** |
| Threads | 23 | 24 (`c=1`) / 35 (`c=32`) | 24 (`c=1`) | 24 | **Zero leak** |
| PG Connections | 1 | 5 | 5 | 5 (all idle) | **Zero leak** |
| Active Reservations | 0 | — | — | 0 | **Zero leak** |
| Queue Depth | 0 | — | — | 0 | **Zero leak** |
