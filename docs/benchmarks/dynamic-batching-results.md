# Phase 7 Dynamic Batching Benchmark Results

- **Hardware:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM), AMD Ryzen 7 7435HS, 24 GB RAM (WSL2 Ubuntu)
- **Software:** Python 3.12, PyTorch `2.15.0+cu132`, CUDA `13.2`, `allow_tf32=False`
- **Raw measurements (gitignored):** `benchmarks/results/phase-07/results.json`
- **Script:** [bench_phase7_batching.py](../../scripts/bench_phase7_batching.py)
- **Charts:** [docs/benchmarks/charts/phase-07/](charts/phase-07/)

## ResNet-18 CUDA FP32 — Sequential vs Dynamic (`max_bs=32, delay=2ms`)

| Concurrency | Seq sps | Dyn sps | Speedup | Seq P50 ms | Dyn P50 ms | Seq P99 ms | Dyn P99 ms | Dyn avgBS | Dyn GPU% |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 126.64 | 79.31 | **0.63×** | 7.60 | 11.58 | 10.15 | 25.55 | 1.0 | 12.8 |
| 2 | 128.58 | 164.14 | 1.28× | 14.71 | 11.10 | 27.66 | 29.06 | 2.0 | 16.0 |
| 4 | 132.47 | 310.46 | 2.34× | 26.15 | 11.16 | 46.60 | 31.02 | 4.0 | 20.5 |
| 8 | 144.03 | 440.27 | 3.06× | 48.31 | 16.68 | 67.25 | 25.52 | 8.0 | 26.7 |
| 16 | 127.30 | 343.48 | 2.70× | 128.18 | 39.34 | 140.95 | 83.69 | 16.0 | 27.3 |
| 32 | 133.72 | **559.88** | **4.19×** | 226.27 | 48.47 | 298.41 | 98.00 | 16.0 | 27.7 |
| 64 | 141.25 | 538.30 | 3.81× | 446.28 | 106.77 | 487.67 | 166.04 | 16.0 | 31.1 |

## ResNet-50 CUDA FP32 — Sequential vs Dynamic (`max_bs=16, delay=2ms`)

| Concurrency | Seq sps | Dyn sps | Speedup | Seq P50 ms | Dyn P50 ms | Seq P99 ms | Dyn P99 ms | Dyn avgBS | Dyn GPU% |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 68.08 | 53.73 | **0.79×** | 13.89 | 16.93 | 21.44 | 29.53 | 1.0 | 20.3 |
| 2 | 74.46 | 88.83 | 1.19× | 26.15 | 18.60 | 31.98 | 60.88 | 2.0 | 19.7 |
| 4 | 59.39 | 181.53 | 3.06× | 64.34 | 19.55 | 89.65 | 33.95 | 4.0 | 35.2 |
| 8 | 73.30 | 183.37 | 2.50× | 104.85 | 35.60 | 123.88 | 71.49 | 8.0 | 36.5 |
| 16 | 65.02 | 327.12 | **5.03×** | 237.44 | 45.28 | 272.52 | 54.56 | 8.0 | 41.0 |
| 32 | 70.12 | **333.95** | **4.76×** | 436.80 | 86.68 | 458.23 | 104.91 | 8.0 | 58.0 |

## Open-Loop Offered Load (ResNet-18 FP32 Dynamic, no coordinated omission)

| Target RPS | Submitted | Achieved RPS | P50 ms | P95 ms | P99 ms | Rejection % | Error % |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | 75 | 50.22 | 12.44 | 18.49 | 20.97 | 0.0% | 0.0% |
| 150 | 225 | 147.61 | 25.38 | 57.04 | 68.06 | 0.0% | 0.0% |
| 250 | 375 | 244.16 | 39.66 | 50.31 | 58.57 | 0.0% | 0.0% |
| 400 | 600 | 386.60 | 64.25 | 82.06 | 89.10 | 0.0% | 0.0% |

## Sweeps & Pre-Batched Reference

- **ResNet-18 delay sweep (`c=16, max_bs=16`):** `0ms -> 375.3 sps (P99=87.8 ms)`, `1ms -> 393.9 sps (P99=78.9 ms)`, `2ms -> 400.6 sps (P99=102.8 ms)`, `5ms -> 376.1 sps (P99=90.1 ms)`.
- **ResNet-18 max-batch sweep (`c=16, delay=2ms`):** `max_bs=4 -> 403.3 sps (74.9 MiB)`, `max_bs=8 -> 495.4 sps (98.3 MiB, P99=53.8 ms)`, `max_bs=16 -> 361.6 sps (153.9 MiB)`, `max_bs=32 -> 360.4 sps (153.9 MiB)`.
- **Pre-batched reference (peak VRAM):** R18 `bs=1: 117.1 sps / 71.7 MiB` → `bs=16: 606.7 sps / 153.9 MiB` → `bs=32: 595.3 sps / 259.1 MiB`; R50 `bs=1: 64.6 sps / 125.6 MiB` → `bs=16: 280.5 sps / 269.2 MiB` → `bs=32: 288.6 sps / 434.6 MiB`.
- **ResNet-50 FP16 policy guard (`c=32, max_bs=32, preferred=(4,8,16,32), STANDARD`):** `240.22 sps`, `batch_size_distribution = {16: 64}` — **0** ineligible `BS=32` batches dispatched.

## Numerical Correctness (64 Real ImageNetV2 Images, CUDA FP32)

| Model | Batch Sizes Used | Top-1 Agreement | Top-5 Overlap | Mean Abs Err | Max Abs Err | `combined_v1` Violations | Correlation OK |
|---|---|---:|---:|---:|---:|---:|---|
| ResNet-18 FP32 | `[16]` | `1.0000` | `1.0000` | `3.184e-07` | `3.815e-06` | `0` | Yes |
| ResNet-50 FP32 | `[8]` | `1.0000` | `1.0000` | `3.299e-08` | `1.907e-06` | `0` | Yes |

## Key Findings & Bottlenecks

1. **Dynamic batching hurts `c=1` due to queue delay timer:** at single-client concurrency, waiting up to `max_queue_delay_ms=2ms` reduces throughput (`0.63×` R18, `0.79×` R50). At `delay=0ms`, scheduler wait drops to `0.16–0.18 ms`.
2. **Pipelining effect verified (controlled):** see the Phase 7.1 `max_in_flight_batches=1` vs `4` section below.
3. **IPC serialization hypothesis *disproven* by direct timing:** measured parent↔worker binary `ipc_overhead_mean_ms` is only **`0.61–0.98 ms`** across all ResNet-18 and ResNet-50 CUDA FP32 runs (vs `4.6–20.8 ms` GPU `model_exec_ms`). The Phase 7 hypothesis that `multiprocessing.Pipe` serialization dominated runtime latency is **not supported** by direct stage profiling.
4. **Best measured configurations:** ResNet-18 FP32 `max_bs=8, delay=1–2ms` balances low P99 (`53.8 ms`) and high throughput (`495.4 sps` at `c=16`, peaking at `559.9 sps` at `c=32`); ResNet-50 FP32 `max_bs=16, delay=2ms` (`avgBS=8`) reaches `334.0–353.0 sps` at `c=32`.

---

## Phase 7.1 Validation: Controlled Pipelining, Low-Concurrency Profile & Authenticated HTTP

*Raw measurements (gitignored): `benchmarks/results/phase-07/http_and_pipeline.json` · Script: [bench_phase71_http_and_pipeline.py](../../scripts/bench_phase71_http_and_pipeline.py)*

### Controlled Pipelining (`max_in_flight_batches=1` vs `4`, `delay=2ms`, `max_bs=16`)

| Model | Concurrency | `in_flight=1` sps | `in_flight=4` sps | Δ Throughput | `if=1` P50 / P99 ms | `if=4` P50 / P99 ms | `if=1` qWait ms | `if=4` qWait ms | `ipc` ms | `exec` ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ResNet-18 FP32 | 16 | 358.32 | 365.16 | +1.9% | 30.73 / 101.30 | 31.17 / 103.44 | 0.82 | 0.53 | 0.84–0.92 | 14.43–14.56 |
| ResNet-18 FP32 | 32 | 509.55 | 498.48 | -2.2% | 57.45 / 63.82 | 53.45 / 100.88 | 24.47 | 3.31 | 0.92–0.98 | 11.85–11.88 |
| ResNet-50 FP32 | 16 | 228.64 | 270.51 | **+18.3%** | 62.89 / 86.64 | 53.26 / 75.92 | 29.14 | 0.67 | 0.86–0.92 | 19.07–20.80 |
| ResNet-50 FP32 | 32 | 272.40 | **352.98** | **+29.6%** | 95.31 / 138.47 | 86.65 / 93.60 | 69.38 | 0.88 | 0.87–0.92 | 15.01–19.64 |

**Interpretation:** Pipelining (`max_in_flight_batches=4`) produced negligible throughput change on ResNet-18 (`-2.2%` to `+1.9%` in this run) while sharply lowering mean queue wait (`24.47 -> 3.31 ms` at `c=32`), and yielded a clear **`+18.3%` (`c=16`) to `+29.6%` (`c=32`)** throughput gain on ResNet-50 with lower P99 latency (`138.47 -> 93.60 ms`) by eliminating inter-batch host idle gaps (`qWait: 69.38 -> 0.88 ms`).

### Low-Concurrency (`c=1`) Delay Sweep & Stage Timing Breakdown

| Model | Mode | `delay_ms` | sps | P50 ms | P99 ms | Queue Wait ms | `ipc` ms | `h2d` ms | `model_exec` ms | `d2h` ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ResNet-18 FP32 | seq | — | 140.93 | 6.98 | 8.16 | 1.06 | 0.62 | 0.29 | 4.61 | 0.13 |
| ResNet-18 FP32 | dyn | 0.0 | 123.04 | 7.19 | 12.27 | 0.16 | 0.66 | 0.29 | 5.43 | 0.13 |
| ResNet-18 FP32 | dyn | 1.0 | 95.16 | 10.34 | 13.22 | 1.43 | 0.61 | 0.32 | 5.82 | 0.13 |
| ResNet-18 FP32 | dyn | 2.0 | 97.63 | 10.11 | 13.33 | 2.42 | 0.61 | 0.30 | 5.26 | 0.11 |
| ResNet-50 FP32 | seq | — | 67.96 | 13.66 | 23.41 | 0.95 | 0.63 | 0.27 | 12.33 | 0.15 |
| ResNet-50 FP32 | dyn | 0.0 | 50.91 | 18.08 | 33.64 | 0.18 | 0.75 | 0.33 | 16.21 | 0.16 |
| ResNet-50 FP32 | dyn | 1.0 | 46.07 | 20.55 | 32.24 | 1.42 | 0.69 | 0.33 | 17.59 | 0.15 |
| ResNet-50 FP32 | dyn | 2.0 | 45.43 | 21.29 | 32.08 | 2.52 | 0.84 | 0.38 | 15.40 | 0.20 |

### Authenticated HTTP End-to-End Benchmarks (Uvicorn + JWT + PostgreSQL 16 + Redis 7 + Deployment Routing)

*Isolated benchmark rate limit `rate_limit_inference_per_min=100000`; production defaults unchanged. JSON request payloads (`150,528` float32 elements, `~2.82 MiB` JSON) were **pre-encoded offline before the timed loop** (`client_json_encode_mean_ms=94.4–109.8 ms` is an **offline client cost**, NOT inside timed HTTP latency). All latency percentiles below cover **successful requests only** (`errors=0`, `rejected=0`). Sample sizes are small (`N=12–64` per point), so P99 values should be treated as indicative single-run observations rather than statistically tight tail bounds.*

| Model | Concurrency | `N` (OK) | Seq rps | Dyn rps | Δ rps | Seq P50 / P99 ms | Dyn P50 / P99 ms | Dyn avgBS | Batched Reqs | Err / Rej | Top-1 Agree | Max Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ResNet-18 FP32 | 1 | 16 | 9.38 | 9.61 | +2.5% | 100.0 / 131.0 | 102.6 / 110.5 | 1.00 | 0 / 16 | 0 / 0 | 1.00 | `0.0` |
| ResNet-18 FP32 | 4 | 16 | 10.39 | 10.71 | +3.1% | 346.6 / 514.4 | 348.6 / 559.5 | 1.13 | 2 / 16 | 0 / 0 | 1.00 | `9.54e-07` |
| ResNet-18 FP32 | 8 | 16 | 10.08 | 10.05 | -0.3% | 672.5 / 1215.9 | 724.6 / 1007.9 | 1.00 | 0 / 16 | 0 / 0 | 1.00 | `0.0` |
| ResNet-18 FP32 | 16 | 32 | 10.11 | 10.32 | +2.1% | 1468.8 / 2670.0 | 1393.8 / 2529.5 | 1.25 | 8 / 32 | 0 / 0 | 1.00 | `9.54e-07` |
| ResNet-18 FP32 | 32 | 64 | 9.28 | 9.99 | +7.7% | 2673.3 / 6865.3 | 2291.3 / 6359.3 | 1.09 | 6 / 64 | 0 / 0 | 1.00 | `9.54e-07` |
| ResNet-50 FP32 | 1 | 12 | 7.53 | 7.39 | -1.9% | 131.3 / 135.4 | 131.5 / 154.5 | 1.00 | 0 / 12 | 0 / 0 | 1.00 | `0.0` |
| ResNet-50 FP32 | 4 | 12 | 10.42 | 9.53 | -8.5% | 364.0 / 514.4 | 423.6 / 551.4 | 1.33 | 4 / 12 | 0 / 0 | 1.00 | `7.15e-07` |
| ResNet-50 FP32 | 8 | 16 | 9.89 | 10.35 | +4.7% | 669.5 / 1313.8 | 639.8 / 1164.9 | 1.13 | 2 / 16 | 0 / 0 | 1.00 | `7.15e-07` |
| ResNet-50 FP32 | 16 | 32 | 10.07 | 10.29 | +2.2% | 1450.6 / 2457.5 | 1351.5 / 2788.4 | 1.06 | 2 / 32 | 0 / 0 | 1.00 | `4.77e-07` |
| ResNet-50 FP32 | 32 | 48 | 9.74 | 9.73 | -0.1% | 2866.9 / 4900.8 | 2271.9 / 4872.1 | 1.21 | 10 / 48 | 0 / 0 | 1.00 | `7.15e-07` |

**Verified Scheduler Entry:** `GET /api/v1/runtime/status` reported `scheduler_total_batches` increasing continuously from `20` to `255` across HTTP dynamic runs, with multi-request batching observed (`batched_requests_count` up to `8/32` on R18 `c=16` and `10/48` on R50 `c=32`), `0` errors, `0` rejections, and `100.0%` Top-1 agreement.

### Isolated HTTP Codec Stage Micro-Profile (`N=10`, `2,954,796` JSON bytes / `150,528` float32)

| Stage | Location | Mean ms | Share of Server Codec |
|---|---|---:|---:|
| Client `json.dumps()` | **Offline** (outside timed HTTP loop) | 106.63 | — |
| Server `json.loads()` | **Timed server path** | 56.09 | 87.0% |
| Server `InferenceHttpRequest.model_validate()` | **Timed server path** | 4.25 | 6.6% |
| Server `struct.pack()` | **Timed server path** | 3.83 | 5.9% |
| Server response `json.dumps()` (`1,000` logits) | **Timed server path** | 0.31 | 0.5% |
| **Total measured server codec CPU** | **Timed server path** | **64.48** | **100.0%** |

### Measured Findings vs Remaining Hypotheses (Phase 7.2 Correction)

- **Correction to Phase 7.1 wording:** The earlier summary loosely associated the `~9.3–10.7 rps` HTTP ceiling with client JSON encoding (`94.4–109.8 ms`). Because [bench_phase71_http_and_pipeline.py](../../scripts/bench_phase71_http_and_pipeline.py) pre-encodes JSON payloads **before** the timed HTTP loop, client encoding does **not** execute inside timed HTTP requests.
- **Measured (verified):**
  1. Direct runtime IPC overhead (`ipc_overhead_mean_ms`) is **`0.61–0.98 ms`** — NOT the dominant runtime bottleneck.
  2. Server-side JSON decoding/validation/packing alone consumes **`64.48 ms`/req** (`json.loads=56.09 ms`), while response serialization is only `0.31 ms`. The remaining `~30–40 ms`/req gap to the `~93–107 ms`/req observed HTTP service time spans HTTP body transfer/reading, JWT auth, Redis rate limiting, PostgreSQL read-only admission, scheduler queue wait (`2.5–4.8 ms`), IPC (`0.6–1.0 ms`), and GPU execution (`4.6–20.8 ms`) — not yet individually traced under `cProfile`/`py-spy`.
  3. Because requests finish server-side decoding sequentially on the single asyncio event loop spaced ~`95 ms` apart, `max_queue_delay_ms=2.0 ms` rarely observes multiple simultaneous requests (`avgBS=1.00–1.33`).
  4. Pipelining (`max_in_flight_batches=4`) measurably improves ResNet-50 dynamic throughput by **`+18.3%` to `+29.6%`** and cuts queue wait from `69.4 ms` to `0.88 ms`.
- **Remaining hypothesis (for future Phase 7.3):** Replacing JSON float arrays with raw binary tensor HTTP upload should remove the measured `64.48 ms`/req server codec cost and allow concurrent HTTP traffic to batch heavily.
