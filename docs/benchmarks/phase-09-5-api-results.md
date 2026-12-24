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

## 7. Honest Assessment Against Experimental Targets
- **DB pool acquire P95 @ `c=64 < 50 ms`:** **Met** with `db_pool_pre_ping=False` (`17.90–38.11 ms`, `25–55×` reduction). With safe default `pre_ping=True`, `dbP95` dropped `9.6×` (`979.6 → 101.8 ms` at `c=64`, **`0.015 ms`** at `c=1..32`).
- **Authenticated HTTP `150–250 RPS`:** **Partially met (`113–127 RPS`, `2.3–2.45×` speedup).** The remaining ceiling is single-core Python/ASGI event-loop CPU time (`~8.3 ms/req`) across `602 KB` binary HTTP framing, middleware, SQLAlchemy greenlet dispatch, Redis Lua, and `multiprocessing.Pipe` IPC (`WorkerClient`). Pushing past `~125 RPS` requires architectural changes outside Phase 9.5 scope (shared-memory tensor IPC or multi-process HTTP frontend).

## 8. Charts
![Headline Before vs After](charts/phase-09-5/headline_before_after.png)
![Throughput vs Concurrency](charts/phase-09-5/throughput_vs_concurrency.png)
![Latency Percentiles](charts/phase-09-5/latency_percentiles.png)
![Stage Breakdown](charts/phase-09-5/stage_breakdown_stacked.png)
![DB Pool and SQL](charts/phase-09-5/db_pool_and_sql.png)
![Resource Utilization and Batching](charts/phase-09-5/resource_utilization_and_batching.png)
![Auth Overhead Compare](charts/phase-09-5/auth_overhead_compare.png)
![Open-Loop Goodput and Errors](charts/phase-09-5/open_loop_goodput_and_errors.png)
