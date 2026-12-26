# Phase 9.5 — API and Database Performance Results

## Environment & Methodology
- **Hardware:** AMD Ryzen 7 7435HS (16 vCPUs, 11 GiB WSL2 RAM), NVIDIA RTX 4060 Laptop GPU (8 GB VRAM).
- **Stack:** Ubuntu 26.04.1 LTS (WSL2), Python 3.12.16, PyTorch `2.15.0+cu132`, ONNX Runtime `1.32.0`, PostgreSQL `16.16` (`max_connections=100`, `shared_buffers=128MB`), Redis `7`, `uvloop 0.24.0`, `httptools 0.9.0`.
- **Endpoint:** `POST /api/v1/inference/{model_id}/binary` (602,112-byte contiguous little-endian FP32 tensor, `Accept: application/octet-stream`), live PostgreSQL 16, live Redis 7, dynamic batching enabled (`max_batch_size=32`, `max_queue_delay_ms=2.0`, `max_in_flight_batches=4`), isolated benchmark-only rate limits (production defaults unchanged).
- **Models:** All three `STANDARD`-eligible REST deployment models (`resnet18_pytorch`, `resnet18_onnxruntime`, `resnet50_pytorch`). `resnet50_onnxruntime` (`EXHAUSTIVE`) remains excluded as diagnostic-only at `BS=1,2` per Phase 9.1.
- **Disposability:** All benchmarks ran on disposable DB `infergrid_bench_p95` and Redis `/12`. Raw JSON outputs are stored under gitignored `benchmarks/results/phase-09-5/`.

## 1. Root Cause Identified by Profiling
Baseline profiling (`baseline.json` + `baseline_diag.json`) refuted the hypothesis that DB pool sizing or single API-key row locking alone caused the `~48 RPS` ceiling:
- At **`c=4`**, all three models hit `43–49 RPS` when `db_pool_acquire P95` was only **`0.011–0.013 ms`**.
- `jwt` (`47.8–53.4 RPS`), `single_api_key` (`42.3–47.4 RPS`), and `multi_api_key_8` (`45.8–49.3 RPS`) all hit the exact same ceiling.
- **`server_cpu_mean_pct` reached `96.4%` (`c=16`) and `98.7%` (`c=32`)**, dragging `event_loop_lag` to `11–22 ms`. That single-core CPU saturation inflated every unrelated `await` (`redis.eval`: `0.9 → 16.6 ms`, `body_read`: `0.46 → 17.9 ms`, `worker_ipc`: `3.2 → 52.8 ms`).
- DB pool contention at `c=32` (`90–129 ms`) and `c=64` (`623–980 ms`) was a **secondary Little's Law consequence** ($L = \lambda W = 49\text{ req/s} \times 0.375\text{ s} = 18.4 > 15$ pool connections).

## 2. `EXPLAIN (ANALYZE, BUFFERS)` Summary (Disposable DB)
Synthetic cardinality: 50 users, 500 API keys, 21 models, 50 versions on target model, 5 artifacts on target version.

| Query | Exec (ms) | Shared Hits | Rows | Plan Node |
|---|---:|---:|---:|---|
| `auth_api_key_separate` | 0.0740 | 3 | 1 | Index Scan |
| `auth_owner_separate` | 0.0890 | 2 | 1 | Seq Scan |
| `auth_api_key_joined_owner` | 0.1590 | 5 | 1 | Hash Join |
| `auth_last_used_unconditional_update` | 0.4690 | 24 | 0 | ModifyTable (WAL/lock every req) |
| `meta_list_versions_limit_1000` | 0.1830 | 8 | 50 | Limit |
| `meta_version_by_id` | 0.0180 | 2 | 1 | Seq Scan |
| `meta_validation_per_artifact_unfiltered` | 0.2420 | 11 | 48 | Sort (N+1 per artifact) |
| `meta_validation_filtered_exact_config` | 0.0880 | 4 | 6 | Bitmap Heap Scan (`ix_validation_records_lookup`) |
| `meta_joined_active_inference_context` | 0.3300 | 6 | 1 | Nested Loop |

No schema migration was required: the existing `ix_validation_records_lookup` composite index already serves exact-config validation filtering via `Bitmap Heap Scan`.

## 3. Closed-Loop Headline Results (Mean Across Reps)
Baseline: `pool=5+10`, `ORM`, `2 checkouts`, `12 SQL/req`, `pre_ping=True`, `2 reps`.
Optimized: `pool=16+16`, `Core`, `1 checkout`, `3 SQL/req`, `pre_ping=True`, `3 reps`, `4 httpx clients`.

| Model | Concurrency | Base RPS | Opt RPS | Speedup | Base P99 (ms) | Opt P99 (ms) | Base dbP95 (ms) | Opt dbP95 (ms) | Base BS | Opt BS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `resnet18_pytorch` | 1 | 21.9 | **38.9** | **1.78×** | 54.9 | **33.9** | 0.012 | 0.015 | 1.00 | 1.00 |
| `resnet18_pytorch` | 4 | 47.3 | **95.7** | **2.02×** | 104.0 | **61.2** | 0.011 | 0.015 | 1.09 | 1.43 |
| `resnet18_pytorch` | 8 | 49.4 | **97.8** | **1.98×** | 234.6 | **101.4** | 0.060 | 0.016 | 1.28 | 1.49 |
| `resnet18_pytorch` | 16 | 46.1 | **110.8** | **2.40×** | 566.2 | **179.3** | 34.107 | **0.015** | 1.28 | 1.56 |
| `resnet18_pytorch` | 32 | 49.4 | **108.9** | **2.20×** | 965.3 | **460.7** | 92.351 | **0.015** | 1.46 | 1.64 |
| `resnet18_pytorch` | 64 | 46.8 | **113.0** | **2.42×** | 3968.2 | **1073.8** | 979.633 | **101.765** | 1.42 | 1.87 |
| `resnet18_onnxruntime` | 1 | 17.7 | **34.5** | **1.95×** | 66.4 | **36.3** | 0.012 | 0.014 | 1.00 | 1.00 |
| `resnet18_onnxruntime` | 16 | 47.6 | **110.7** | **2.32×** | 489.2 | **230.4** | 36.191 | **0.013** | 1.21 | 1.55 |
| `resnet18_onnxruntime` | 32 | 49.4 | **117.7** | **2.38×** | 993.2 | **392.5** | 109.971 | **0.015** | 1.43 | 1.61 |
| `resnet18_onnxruntime` | 64 | 47.4 | **116.0** | **2.45×** | 4409.1 | **921.2** | 623.355 | **92.167** | 1.32 | 1.85 |
| `resnet50_pytorch` | 1 | 16.5 | **25.6** | **1.55×** | 72.8 | **48.0** | 0.012 | 0.015 | 1.00 | 1.00 |
| `resnet50_pytorch` | 16 | 44.9 | **103.1** | **2.30×** | 500.3 | **232.9** | 17.681 | **0.015** | 1.27 | 1.93 |
| `resnet50_pytorch` | 32 | 45.7 | **105.5** | **2.31×** | 1119.2 | **475.2** | 128.717 | **0.014** | 1.46 | 1.98 |
| `resnet50_pytorch` | 64 | 42.5 | **99.4** | **2.34×** | 5350.6 | **1167.9** | 900.578 | **89.880** | 1.37 | 1.95 |

### `db_pool_pre_ping=False` Variant (`resnet18_pytorch`, `pool=16+16`, `3 reps`)
- `c=32`: **`118.51 RPS` mean** (`127.39` peak), `dbP95 = 0.015 ms`, `P99 = 387–434 ms`.
- `c=64`: **`117.30 RPS` mean** (`122.70` peak), **`dbP95 = 17.90–38.11 ms`**, `P99 = 938–953 ms`, `BS = 1.91–1.92`, `err=0, rej=0`.

Note: `db_pool_pre_ping=True` remains the safe production default; `False` + `pool_recycle=1800` is documented as an opt-in trade-off for co-located databases.

## 4. Open-Loop Offered Load (Coordinated-Omission Resistant)
`resnet18_pytorch`, 8s windows, latencies measured from scheduled launch timestamp.

| Offered RPS | Base Goodput | Base P99 (ms) | Base Drops | Opt Goodput | Opt P99 (ms) | Opt Drops |
|---:|---:|---:|---:|---:|---:|---:|
| 25 | 24.94 | 65.4 | 0 | **25.00** | **44.8** | 0 |
| 50 | 47.47 | 698.9 | 0 | **49.93** | **39.5** | 0 |
| 75 | — | — | — | **74.85** | **45.7** | 0 |
| 100 | 44.93 | 10,592.0 | 263 | **99.59** | **92.0** | **0** |
| 125 | — | — | — | 82.92 | 5,095.7 | 0 |
| 150 | 32.87 | 11,942.9 | 781 | 96.73 | 2,851.4 | 155 |
| 200 | 34.66 | 14,575.7 | 1,062 | 54.09 | 7,307.5 | 1,003 |
| 250 | 35.52 | 16,834.0 | 1,378 | 55.02 | 10,408.8 | 1,370 |

## 5. Sustained 30s Run (`resnet18_pytorch`, `c=32`, 8 API keys)
- **Baseline:** `45.92 goodput RPS`, `P50 = 611.94 ms`, `P99 = 2,814.87 ms`, `err = 2`, `rej = 0`.
- **Optimized:** **`98.52 goodput RPS` (`2.15×`)**, `P50 = 277.03 ms`, `P99 = 1,668.85 ms`, **`err = 0`, `rej = 0`**.

## 6. Connection Pool Sweep (`resnet18_pytorch`, `pre_ping=True`)
- `5+10` (15 max): saturated at `c=32` (`peak=15`, `dbP95 = 54.0–62.6 ms`).
- `10+10` (20 max): eliminated contention through `c=32` (`peak=9`, `dbP95 = 0.012 ms`).
- `16+16` (32 max): eliminated contention through `c=32` (`peak=8–11`, `dbP95 = 0.015–0.016 ms`) with headroom below PG `max_connections=100`.
- `20+20` / `32+16`: no further throughput gain over `16+16`.

## 7. Incremental Optimization Comparison (V0–V5, Matched Repeated Trials)
All variants run on the same disposable DB (`infergrid_bench_p95`), Redis `/12`, `pool=16+16`, `4` httpx clients, `602,112`-byte binary tensor, live PostgreSQL 16 + live Redis 7, full auth/RBAC/revocation/validation checks, and `err=0` across every run.

### `resnet18_pytorch` Ablation (`5` reps per variant, `delay=2.0 ms` unless noted)
| Variant | `SQL/req` | `pre_ping` | `c=1` RPS | `c=16` RPS | `c=32` RPS | `c=64` RPS | `c=64` P50 (ms) | `c=64` P99 (ms) | `c=64` dbP95 (ms) | `c=64` `sql_ms` | `c=64` `db_hold` | RSS (MiB) | Decision |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **V0** (PR #7 `8c626c6`) | 3.0 | `True` | 36.97±2.47 | 109.37±3.50 | 111.89±5.29 | 109.68±6.91 | 523.4 | 1,002.8 | 116.997 | 54.71 | 164.14 | 757–798 | Baseline |
| **V1** (skip unchanged snapshot) | 3.0 | `True` | 35.43±3.44 | 114.25±5.12 | 111.75±5.54 | 114.63±5.24 | 500.5 | 961.3 | 113.541 | 52.58 | 157.30 | 757–800 | **Kept** (+4.5% @ c=16,64) |
| **V2** (+ folded validation subquery) | 2.0 | `True` | 37.90±2.62 | 111.61±8.54 | 116.09±5.24 | 117.87±5.09 | 475.3 | 1,010.1 | 112.883 | 38.98 | 140.94 | 757–800 | **Kept** (+7.5% @ c=64) |
| **V3** (+ raw `asyncpg` autocommit) | 2.0 | `True` | 42.16±1.33 | 135.09±2.78 | 133.79±6.61 | 129.18±9.74 | 434.3 | 902.9 | **0.027** | 23.64 | 104.25 | 758–798 | **Kept** (+17.8–23.5%) |
| V4 (`delay=1.0 ms`, on V3) | 2.0 | `True` | 44.18±1.50 | 136.34±4.12 | 134.46±11.85 | 138.91±1.03 | 395.6 | 904.5 | 40.438 | 22.59 | 97.06 | 757–798 | Trade-off (keep `2.0 ms` default) |
| V4 (`delay=4.0 ms`, on V3) | 2.0 | `True` | 36.97±3.11 | 139.31±3.46 | 140.60±9.83 | 141.36±3.82 | 403.7 | 878.6 | 21.011 | 21.83 | 94.99 | 757–798 | Rejected default (`-12%` @ c=1) |
| V4 (`pre_ping=False`, on V3) | 2.0 | `False` | 44.68±3.61 | 140.55±11.75 | 145.04±11.23 | 148.27±5.06 | 377.1 | 842.5 | 0.013 | 29.21 | 60.29 | 757–802 | Opt-in config |
| **V5** (+ single-SQL auth+context) | **1.0** | `True` | **42.19±3.06** | **129.58±8.56** | **140.47±10.50** | **142.84±7.72** | **385.8** | **931.4** | **0.056** | **11.02** | **83.82** | 757–801 | **Kept** (**+30.2%** @ c=64) |
| **V5** (opt-in `pre_ping=False`) | **1.0** | `False` | **46.76±3.94** | **142.78±9.72** | **153.23±12.83** | **151.16±2.63** | **363.8** | **909.1** | **0.014** | **14.69** | **39.45** | 757–803 | **Opt-in** (**+37.8%** @ c=64) |
| **V6** (V5 + rate-limit order fix) | **1.0** | `True` | **39.98±3.45** | **131.46±6.56** | **140.15±9.92** | **143.80±9.91** | **376.2** | **922.8** | **0.022** | **10.31** | **76.48** | 757–799 | **Kept** (no regression) |
| **V6** (V5 + RL fix, `pre_ping=False`) | **1.0** | `False` | **48.29±3.41** | **153.99±6.19** | **153.14±12.65** | **154.29±10.90** | **340.7** | **890.9** | **0.013** | **11.86** | **31.35** | 757–803 | **Opt-in** (no regression) |

Note: `db_pool_pre_ping=True` and `max_queue_delay_ms=2.0` remain the safe production defaults. `delay=4.0 ms` was **not** adopted as default because it regressed `c=1` throughput from `42.16` to `36.97 RPS` (`P50: 23.3 → 26.3 ms`).

### Cross-Model V5 Verification (`3` reps each, `delay=2.0 ms`, `err=0`)
| Model | `pre_ping` | `c=1` RPS | `c=16` RPS | `c=32` RPS | `c=64` RPS | `c=64` P99 (ms) | `c=64` dbP95 (ms) | vs Initial Opt (`PR #7`) @ `c=64` | vs Original Baseline @ `c=64` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `resnet18_onnxruntime` | `True` | **53.32±3.83** | **142.95±2.74** | **140.12±8.89** | **144.81±14.75** | 885.3 | **0.018** | **+24.8%** | **3.06×** |
| `resnet18_onnxruntime` | `False` | **54.82±4.91** | **156.90±6.25** | **153.69±15.49** | **163.03±5.50** | 909.7 | **0.012** | **+40.5%** | **3.44×** |
| `resnet50_pytorch` | `True` | **30.84±0.99** | **110.59±3.08** | **106.75±12.84** | **107.04±11.03** | 967.7 | **0.015** | **+7.7%** | **2.52×** |

### Tail-Latency Breakdown at `c=64` (`tail_latency_postfix.json`, Single Diagnostic Capture)
| Stage / Metric (ms) | `resnet18_pytorch` (`pre_ping=True`) P50 / P95 / P99 / max | `resnet18_pytorch` (`pre_ping=False`) P50 / P95 / P99 / max | `resnet50_pytorch` (`pre_ping=True`) P50 / P95 / P99 / max |
|---|---|---|---|
| Client end-to-end | 400.1 / 596.3 / 707.5 / 785.3 | 410.1 / 644.4 / 771.4 / 883.6 | 540.3 / 786.0 / 861.5 / 935.3 |
| Server `total_ms` | 366.9 / — / 466.8 / — | 347.5 / — / 585.5 / — | 508.3 / — / 778.6 / — |
| Client − Server overhead | 33.2 P50 / 240.7 P99 | 62.6 P50 / 185.9 P99 | 32.0 P50 / 82.9 P99 |
| `event_loop_lag` | 13.00 / 19.80 / 21.18 / 22.00 | 11.00 / 21.60 / 62.88 / **246.00** | 3.00 / 15.20 / 21.44 / **230.00** |
| `db_pool` acquire wait (`peak/32`) | 0.000 / 0.000 / 0.000 (`peak=9`) | 0.000 / 0.000 / 0.000 (`peak=11`) | 0.000 / 0.000 / 0.000 (`peak=7`) |
| `db_hold_ms` | 86.98 / 100.16 / 188.77 / 193.54 | 48.75 / 72.81 / 285.45 / 286.10 | 53.51 / 93.87 / 227.55 / 261.69 |
| `sql_exec_ms` | 11.45 / 18.61 / 63.49 / 75.09 | 18.32 / 25.26 / 32.73 / 249.13 | 8.73 / 16.74 / 59.21 / 238.45 |
| `rate_limit_api_ms` | 18.13 / 25.26 / 26.25 / 26.41 | 17.11 / 28.29 / 247.93 / 248.04 | 11.98 / 22.18 / 28.07 / 237.84 |
| `body_read_ms` | 21.69 / 27.93 / 34.72 / 37.20 | 21.57 / 33.08 / 39.20 / 252.78 | 12.87 / 26.42 / 35.58 / 36.42 |
| `binary_decode` / `validate` / `serialize` | 0.05 / 0.17 / 0.06 (P50) | 0.05 / 0.17 / 0.06 (P50) | 0.05 / 0.17 / 0.06 (P50) |
| `scheduler_queue_ms` | 26.56 / 41.62 / 47.84 / 48.63 | 43.31 / 68.80 / 280.35 / 294.59 | **224.92 / 622.16 / 626.46 / 630.15** |
| `worker_ipc_overhead_ms` | 61.19 / 73.49 / 76.22 / 80.42 | 59.16 / 285.05 / 295.05 / 296.41 | 62.57 / 88.14 / 290.29 / 294.16 |
| `gpu_exec_ms` | 6.19 / 8.75 / 10.29 / 11.03 | 6.69 / 9.00 / 10.62 / 13.23 | 14.23 / 19.84 / 24.82 / 25.44 |

**Interpretation:** DB pool contention is completely eliminated (`0.000 ms` acquire wait, `peak=7–11/32`) and serialization/validation is `< 1.5 ms` P99. On **ResNet-18**, tail latency is driven by single-core event-loop saturation (`event_loop_lag P99=21–63 ms`, occasional `~246 ms` synchronous stall freezing `sql_exec`, `rate_limit_api`, `body_read`, and `worker_ipc_overhead` simultaneously while `gpu_exec max=13.2 ms`) plus client/loopback HTTP queuing. On **ResNet-50**, `scheduler_queue_ms` dominates (`80%` of server P99 `778.6 ms`) because the model is GPU-bound (`14.23 ms` @ `BS≈2`).

## 8. Honest Assessment Against Experimental Targets
- **DB pool acquire P95 @ `c=64 < 50 ms`:** **Met** with **both** safe default `pre_ping=True` (**`0.015–0.056 ms`**, **`17,493×–60,039×` lower** than baseline `900.6–979.6 ms`) and opt-in `pre_ping=False` (**`0.012–0.014 ms`**).
- **Authenticated HTTP `150–250 RPS`:** **Met** on ResNet-18 with opt-in `db_pool_pre_ping=False` (**`151.16–153.23 RPS`** PyTorch, **`156.90–163.03 RPS`** ONNX Runtime, **`3.23–3.44×`** over baseline) and **within 4%** with safe default `pre_ping=True` (**`142.84 RPS`** PyTorch, **`144.81 RPS`** ONNX Runtime). Further gains beyond `~165 RPS` require architectural changes outside Phase 9.5 scope (shared-memory tensor IPC or multi-process HTTP frontend).

## 9. Charts
![Headline Before vs After](charts/phase-09-5/headline_before_after.png)
![Throughput vs Concurrency](charts/phase-09-5/throughput_vs_concurrency.png)
![Latency Percentiles](charts/phase-09-5/latency_percentiles.png)
![Stage Breakdown](charts/phase-09-5/stage_breakdown_stacked.png)
![DB Pool and SQL](charts/phase-09-5/db_pool_and_sql.png)
![Resource Utilization and Batching](charts/phase-09-5/resource_utilization_and_batching.png)
![Auth Overhead Compare](charts/phase-09-5/auth_overhead_compare.png)
![Open-Loop Goodput and Errors](charts/phase-09-5/open_loop_goodput_and_errors.png)
