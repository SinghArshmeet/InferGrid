# Phase 11.5 — 60-Minute Continuous Reliability & Resource Soak Report

> [!WARNING]
> **Phase 11.6.1 Verdict Update:** This original Phase 11.5 run is **preserved intact as historical evidence**, but is **PARTIAL / SUPERSEDED** for multi-transition lifecycle & API telemetry validation because the harness did not refresh its admin JWT (default 15-min TTL). Only `2 / 9` transitions completed (`t=370 s`, `t=731 s`), and API-sourced VRAM metrics fell back to fabricated `0.0` after `t≈900 s`. See the corrected Phase 11.5.1 soak in `phase-11-6-1.md`.

**Duration:** `60.1 minutes` (`3,605.0 s`), **`442` telemetry samples** (~8 s cadence), **`aborted=None`** (never hit `88 °C` thermal or `512 MiB` VRAM safety stop).  
**Environment:** Real loopback TCP `uvicorn` FastAPI server + disposable PostgreSQL 16 + authenticated Redis 7 + `DeploymentController` + dynamic batching + spawned CUDA worker on RTX 4060 Laptop GPU (`sm_89`).  
**Raw JSON:** gitignored `benchmarks/results/phase-11-5/phase115_soak.json`.

---

## 1. Workload Summary

| Counter | Count | Notes |
|---|---:|---|
| **Successful Inference Requests (`200 OK`)** | **`371,337`** | Mixed `standard`, `preprocess_only`, `postprocess_only`, `combined`, `BS=1/2/4` |
| **Expected `4xx` / Short-Deadline Timeouts** | `11,579` | Intentional invalid `uint8`/header probes (`422`) + `X-Timeout-Ms: 10` |
| **Client-Cancelled Requests** | `7,755` | Intentional mid-flight cancellations |
| **Unexpected Errors (`5xx` / connection failures)** | **`0`** | Zero unexpected server errors over 1 full hour |
| **Deployment Transitions Executed** | `2 / 9` ok | `t=370.1s` → `resnet18/tensorrt` (ok), `t=731.5s` → `resnet18/pytorch` (ok); #3–#9 hit expired JWT* |

*\*Honest harness limitation (security worked as intended):* `scripts/run_phase115_reliability_soak.py` authenticated once at `t=0` and did **not** refresh its admin JWT access token (default 15-minute TTL). After `t≈900 s`, transitions #3–#9, the final `/stop` call, and `/api/v1/runtime/status` polling returned **`401 Unauthorized`**, confirming fail-closed JWT expiration. Consequently, API-sourced `gpu_alloc_mib`/`gpu_res_mib`/`gpu_free_mib` fell back to `0.0` after `t≈900 s`, while out-of-band **`nvidia-smi` NVML VRAM, host RSS, FDs, threads, thermals, throughput, and latency were continuously measured across all 442 samples**.

---

## 2. Resource Stability & Drift (`first 10` vs `last 10` Samples)

| Metric | First 10 Mean | Last 10 Mean | Delta | Min | Median | Max | Assessment |
|---|---:|---:|---:|---:|---:|---:|---|
| `window_rps` | 104.9 | 101.0 | −3.9 | 87.2 | 102.3 | 120.0 | Steady |
| `window_p50_ms` | 45.2 | 47.9 | +2.7 | 39.0 | 47.1 | 56.8 | Steady |
| `window_p95_ms` | 63.1 | 65.6 | +2.4 | 53.1 | 64.5 | 81.8 | Steady |
| `window_p99_ms` | 89.0 | 85.6 | **−3.4** | 63.0 | 78.6 | 328.7 | No tail degradation |
| `server_rss_mib` | 122.5 | 123.8 | **+1.3** | 113.3 | 125.7 | 132.1 | Zero host leak |
| `worker_rss_mib` | 1,393.1 | 1,966.6 | +573.5* | 1,381.4 | 1,966.6 | 1,966.6 | Flat after TRT load |
| `server_fds` | 34.6 | 39.9 | +5.3 | 34.0 | 40.0 | 40.0 | Capped at 40 |
| `worker_fds` | 29.0 | 29.0 | **+0.0** | 29.0 | 29.0 | 29.0 | Exact zero drift |
| `server_threads` | 27.3 | 26.8 | −0.5 | 26.0 | 27.0 | 29.0 | Zero leak |
| `worker_threads` | 28.0 | 28.0 | **+0.0** | 28.0 | 28.0 | 28.0 | Exact zero drift |
| `nvml_mem_used_mib` | 1,426.6 | 1,506.0 | +79.4* | 1,401.0 | 1,506.0 | 1,560.0 | Flat after TRT load |
| `temp_c` | 32.8 | 34.1 | +1.3 | 32.0 | 34.0 | 35.0 | Cool (53 °C headroom) |
| `power_w` | 14.4 | 13.7 | −0.8 | 10.7 | 14.2 | 15.2 | Steady |
| `sm_mhz` | 1,147.5 | 1,120.5 | −27.0 | 870.0 | 1,110.0 | 1,395.0 | No throttling |
| `util_pct` | 35.6 | 33.0 | −2.6 | 24.0 | 35.0 | 46.0 | Sustainable |

*\*One-time step, not a leak:* `worker_rss_mib` jumped from `1,393.1 MiB` to **`1,966.6 MiB`** when TensorRT's runtime shared libraries and engine context initialized during transition #1 (`t=370 s`), then held **exactly flat (`1,966.6 MiB` median, `1,966.6 MiB` max, `1,966.6 MiB` last 10)** across the remaining **48 minutes** (`~300,000` requests). `nvml_mem_used_mib` similarly stabilized at **`1,506.0 MiB`**.

**Post-soak idle snapshot:** `P5`, `480 MHz` SM, `810 MHz` mem, `31 °C`, `4.71 W`, `0%` util, `server_rss=125.0 MiB`.

---

## 3. Defects & Follow-Up Items Observed
1. **P2 — `ClientDisconnect` traceback noise (`backend/api/binary_protocol.py:475`):** When clients cancel mid-upload, `request.stream()` raises `starlette.requests.ClientDisconnect`, logging a full traceback instead of cleanly handling disconnect. No impact on server stability (`0` unexpected errors, `29` flat worker FDs), recommended for cleanup in a follow-up PR.
2. **Soak harness follow-up:** Refresh the admin JWT before expiry in `scripts/run_phase115_reliability_soak.py` so all 9 cross-backend deployment transitions and `/api/v1/runtime/status` polls execute across the full hour.

---

## 4. Time-Series Charts

![Throughput and latency](../benchmarks/charts/phase-11-5/01_soak_throughput_and_latency.png)
![Memory RSS and VRAM](../benchmarks/charts/phase-11-5/02_soak_memory_rss_and_vram.png)
![FDs threads and queue](../benchmarks/charts/phase-11-5/03_soak_fds_threads_and_queue.png)
![GPU thermal power clocks](../benchmarks/charts/phase-11-5/04_soak_gpu_thermal_power_clocks.png)
