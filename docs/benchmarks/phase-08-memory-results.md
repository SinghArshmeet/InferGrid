# Phase 8 GPU Memory Benchmark Results

- **Hardware:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM), AMD Ryzen 7 7435HS, 24 GB RAM (WSL2 Ubuntu)
- **Software:** PyTorch `2.15.0+cu132`, CUDA `13.2`, Python `3.12`
- **Raw data (gitignored):** `benchmarks/results/phase-08/phase8_memory.json`
- **Scripts:** [bench_phase8_memory.py](../../scripts/bench_phase8_memory.py), [plot_phase8_memory.py](../../scripts/plot_phase8_memory.py)
- **Charts:** [docs/benchmarks/charts/phase-08/](charts/phase-08/) (9 PNG + SVG pairs)

## Experiment A — Isolated Memory Scaling (Fixed Seed 42)

*Phase 2.5 numerical restriction preserved: **ResNet-50 CUDA FP16 batch size 32** is explicitly excluded (`excluded_combined_v1_fail`).*

| Arch | Prec | BS | Load Alloc (MiB) | Peak Alloc (MiB) | Peak Res (MiB) | Inc Workspace (MiB) | Device Free (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| resnet18 | fp32 | 1 | 44.69 | 71.74 | 96.00 | 27.05 | 6976.00 |
| resnet18 | fp32 | 4 | 44.69 | 74.90 | 96.00 | 30.21 | 6976.00 |
| resnet18 | fp32 | 8 | 44.69 | 98.28 | 122.00 | 53.59 | 6950.00 |
| resnet18 | fp32 | 16 | 44.69 | 153.88 | 222.00 | 109.19 | 6850.00 |
| resnet18 | fp32 | 32 | 44.69 | 259.07 | 418.00 | 214.38 | 6654.00 |
| resnet18 | fp16 | 1 | 23.21 | 28.46 | 46.00 | 5.25 | 7020.00 |
| resnet18 | fp16 | 8 | 23.21 | 53.76 | 64.00 | 30.55 | 7002.00 |
| resnet18 | fp16 | 16 | 23.21 | 82.95 | 122.00 | 59.74 | 6944.00 |
| resnet18 | fp16 | 32 | 23.21 | 144.40 | 234.00 | 121.19 | 6832.00 |
| resnet50 | fp32 | 1 | 97.73 | 125.64 | 168.00 | 27.91 | 6904.00 |
| resnet50 | fp32 | 8 | 97.73 | 181.95 | 220.00 | 84.22 | 6852.00 |
| resnet50 | fp32 | 16 | 97.73 | 269.17 | 370.00 | 171.44 | 6702.00 |
| resnet50 | fp32 | 32 | 97.73 | 434.60 | 664.00 | 336.88 | 6408.00 |
| resnet50 | fp16 | 1 | 49.64 | 55.42 | 76.00 | 5.77 | 6990.00 |
| resnet50 | fp16 | 8 | 49.64 | 94.81 | 130.00 | 45.17 | 6936.00 |
| resnet50 | fp16 | 16 | 49.64 | 139.99 | 252.00 | 90.34 | 6814.00 |
| resnet50 | fp16 | 32 | *excluded* | *excluded* | *excluded* | *excluded* | `combined_v1` fail |

## Experiment B — Multiple Resident Model Instances (CUDA FP32)

| Step | Resident | Alloc (MiB) | Incremental (MiB) | Reserved (MiB) | Device Free (MiB) |
|---|---:|---:|---:|---:|---:|
| `0_empty_worker` | 0 | 0.00 | 0.00 | 0.00 | 7096.00 |
| `1_plus_tiny_conv` | 1 | 0.01 | 0.01 | 2.00 | 7070.00 |
| `2_plus_resnet18` | 2 | 44.70 | 44.69 | 96.00 | 6976.00 |
| `3_plus_resnet50` | 3 | 143.43 | 98.73 | 198.00 | 6874.00 |

## Experiment C — Static Fallback vs Measured Profile Estimates

Static fallback overestimated measured peak allocations by **`6.88×–13.86×`**, whereas measured profiles with `1.25×` safety margin tracked at **`1.25×–2.02×`**:
- `resnet18 fp32 bs=32`: measured `259.07 MiB`, static `1781.76 MiB` (`6.88×`), profile `323.84 MiB` (`1.25×`)
- `resnet50 fp32 bs=32`: measured `434.60 MiB`, static `3563.52 MiB` (`8.20×`), profile `543.26 MiB` (`1.25×`) — **3,020 MiB less over-reservation**
- `resnet50 fp16 bs=16`: measured `139.99 MiB`, static `1689.60 MiB` (`12.07×`), profile `174.99 MiB` (`1.25×`)

## Experiment D — Memory-Aware Dynamic Batching *(Simulated Synthetic Budgets)*

*Simulated per-sample workspace cost = `30 MiB`; clearly separated from physical GPU runs.*

| Simulated Budget (MiB) | Max BS | Mean BS | Batch Reductions | Throughput (rps) | P50 (ms) | P99 (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 2 | 2.00 | 31 | 1517.94 | 23.32 | 38.58 |
| 128 | 4 | 4.00 | 15 | 2183.79 | 17.92 | 26.23 |
| 256 | 8 | 8.00 | 7 | 2627.63 | 15.88 | 21.54 |
| 512 | 16 | 16.00 | 0 | 2125.62 | 16.06 | 22.79 |

## Experiment E — 20 Load/Warmup/Infer/Unload Cycles

| Model | Cycle 1 Post-Infer Alloc/Res | Cycle 20 Post-Infer Alloc/Res | Cycle 1 Unload Alloc/Res | Cycle 20 Unload Alloc/Res | Free VRAM (C1 → C20) |
|---|---|---|---|---|---|
| `tiny_conv` | `0.01 / 2.00 MiB` | `0.01 / 2.00 MiB` | **`0.00 / 0.00 MiB`** | **`0.00 / 0.00 MiB`** | `7072.0 → 7072.0 MiB` |
| `resnet18` | `44.69 / 96.00 MiB` | `44.69 / 96.00 MiB` | **`0.00 / 0.00 MiB`** | **`0.00 / 0.00 MiB`** | `7072.0 → 7072.0 MiB` |

Zero live tensor growth and zero caching allocator growth across 20 full cycles.

## Experiment F — Simulated OOM Recovery *(No Physical GPU Exhaustion)*

- Impossible request (`9,211.5 MiB` required > `7,070.0 MiB` effective free) cleanly rejected (`admitted=False`, `reservation_created=False`).
- Existing `tiny_conv` model remained healthy (`output_shape=(1,10)`, `worker_status="healthy"`, `worker_alive=True`).

## Experiment G — Overhead: Memory Management Enabled vs Disabled (ResNet-18 CUDA FP32)

| Enabled | `c` | rps | P50 (ms) | P95 (ms) | P99 (ms) | GPU% | Top-1 Agree | Max Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `False` | 1 | 88.56 | 10.51 | 15.93 | 17.47 | 12.7 | 1.00 | `0.0` |
| `True` | 1 | 82.94 | 11.32 | 16.29 | 20.52 | 11.5 | 1.00 | `0.0` |
| `False` | 8 | 378.82 | 16.04 | 65.81 | 65.89 | 16.9 | 1.00 | `7.15e-07` |
| `True` | 8 | 347.33 | 17.38 | 87.63 | 87.88 | 17.8 | 1.00 | `7.15e-07` |
| `False` | 16 | 434.11 | 30.17 | 66.80 | 67.32 | 32.7 | 1.00 | `7.15e-07` |
| `True` | 16 | 410.57 | 31.34 | 74.10 | 74.74 | 25.2 | 1.00 | `7.15e-07` |

Overhead remained modest (`5.4%` throughput delta at `c=16`, `1.17 ms` P50 delta) with zero synchronous telemetry IPC on candidate batches and `100.0%` Top-1 agreement.

## Phase 8.1 Revalidation — Independent Profile Accuracy & 5× Paired Overhead

- **Raw data (gitignored):** `benchmarks/results/phase-08/phase81_revalidation.json`
- **Script:** [bench_phase81_revalidation.py](../../scripts/bench_phase81_revalidation.py)

### Independent Profile Pass (Seed `42`) vs Validation Pass (Fresh Worker, Seed `1337`)

*Phase 2.5 exclusion preserved: ResNet-50 CUDA FP16 batch size 32 is excluded.*

- **Evaluated configurations:** `19`
- **Raw underestimation count (before safety margin):** `0 / 19`
- **Safety-adjusted (`1.25×`) underestimation count:** `0 / 19`
- **Mean / Max raw APE (predicted vs observed peak allocated):** `0.000%` / `0.000%`

| Arch | Prec | BS | Raw Pred (MiB) | Obs Peak Alloc (MiB) | Obs Peak Res (MiB) | Device Free Delta (MiB) | Safety-Adj 1.25× (MiB) | Raw APE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| resnet18 | fp16 | 1 | 28.46 | 28.46 | 46.00 | 76.00 | 35.57 | 0.000% |
| resnet18 | fp16 | 4 | 38.62 | 38.62 | 46.00 | 76.00 | 48.27 | 0.000% |
| resnet18 | fp16 | 8 | 53.76 | 53.76 | 62.00 | 92.00 | 67.20 | 0.000% |
| resnet18 | fp16 | 16 | 82.95 | 82.95 | 120.00 | 150.00 | 103.69 | 0.000% |
| resnet18 | fp16 | 32 | 144.40 | 144.40 | 232.00 | 262.00 | 180.50 | 0.000% |
| resnet18 | fp32 | 1 | 71.74 | 71.74 | 96.00 | 120.00 | 89.68 | 0.000% |
| resnet18 | fp32 | 4 | 74.90 | 74.90 | 96.00 | 120.00 | 93.63 | 0.000% |
| resnet18 | fp32 | 8 | 98.28 | 98.28 | 122.00 | 146.00 | 122.86 | 0.000% |
| resnet18 | fp32 | 16 | 153.88 | 153.88 | 222.00 | 246.00 | 192.35 | 0.000% |
| resnet18 | fp32 | 32 | 259.07 | 259.07 | 418.00 | 442.00 | 323.83 | 0.000% |
| resnet50 | fp16 | 1 | 55.42 | 55.42 | 76.00 | 106.00 | 69.27 | 0.000% |
| resnet50 | fp16 | 4 | 72.23 | 72.23 | 96.00 | 126.00 | 90.29 | 0.000% |
| resnet50 | fp16 | 8 | 94.81 | 94.81 | 130.00 | 160.00 | 118.52 | 0.000% |
| resnet50 | fp16 | 16 | 139.99 | 139.99 | 252.00 | 282.00 | 174.98 | 0.000% |
| resnet50 | fp32 | 1 | 125.64 | 125.64 | 168.00 | 192.00 | 157.05 | 0.000% |
| resnet50 | fp32 | 4 | 140.04 | 140.04 | 168.00 | 192.00 | 175.05 | 0.000% |
| resnet50 | fp32 | 8 | 181.95 | 181.95 | 220.00 | 244.00 | 227.43 | 0.000% |
| resnet50 | fp32 | 16 | 269.17 | 269.17 | 370.00 | 394.00 | 336.46 | 0.000% |
| resnet50 | fp32 | 32 | 434.60 | 434.60 | 664.00 | 688.00 | 543.25 | 0.000% |

*Scientific scope note:* `0.000%` APE reflects deterministic fixed-shape CNN allocation across identical software (`PyTorch 2.15.0+cu132`, `CUDA 13.2`) and hardware (`RTX 4060 Laptop GPU`). It does not remove the need for `1.25×` workspace safety margins or `512 MiB` device headroom to absorb caching-allocator rounding (`peak_reserved > peak_allocated`), CUDA runtime context overhead (`device_free_delta > peak_reserved`), fragmentation, or cross-driver changes.

### 5× Alternating Paired Overhead (`c=16`, `N=128`, `OFF/ON`, `ON/OFF`, …)

| Arch | Median OFF (rps) | OFF Min–Max | Median ON (rps) | ON Min–Max | Median Overhead | Median P50 (OFF → ON) | Median P99 (OFF → ON) | Refreshes / Run | Workspace Leak |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| resnet18 | 361.02 | 325.11–370.54 | 356.43 | 331.87–398.22 | `+1.27%` | 29.740 → 32.404 ms | 107.001 → 99.398 ms | `1` | `0 B` |
| resnet50 | 248.29 | 201.51–265.64 | 254.05 | 232.54–255.11 | `-2.32%` | 52.123 → 51.129 ms | 157.688 → 146.557 ms | `1` | `0 B` |

The 5× alternating paired benchmark indicates the earlier single-shot Exp G delta (`5.4%`) was largely run-to-run variance; steady-state overhead is `+1.27%` on `resnet18` and within noise floor (`-2.32%`) on `resnet50`, with exactly `1` snapshot refresh per run and `0` leaked workspace bytes across all `20` cells.

## Phase 8.2 Sustained 30s Paired Benchmark (`c=16`, `snapshot_max_age_ms=5000`)

- **Raw data (gitignored):** `benchmarks/results/phase-08/phase82_sustained_before_proactive.json` (reactive expiry) and `benchmarks/results/phase-08/phase82_sustained.json` (proactive refresh at `0.75 × max_age = 3750 ms`)
- **Script:** [bench_phase82_sustained.py](../../scripts/bench_phase82_sustained.py)
- **Protocol:** `2` alternating paired trials (`OFF/ON`, `ON/OFF`) × `30.0s` per cell × `2` architectures (`resnet18`, `resnet50` CUDA FP32).

### Reactive Expiry (BEFORE Proactive Refresh)

| Arch | Median OFF (rps) | Median ON (rps) | Median Overhead | Refreshes (ON) | Batch Reductions (ON) | Alloc Drift | WS Leak | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| resnet18 | 531.23 | 396.42 | `+25.38%` | `6` | `17–19` | `0 B` | `0 B` | `0` |
| resnet50 | 306.22 | 199.12 | `+34.98%` | `6` | `17–21` | `0 B` | `0 B` | `0` |

**Root cause confirmed via 10s per-second probe:** At `t = 5.0s`, reactive expiry transiently capped batches to `bs=1`, fracturing `bs=8` harmonic cadence into `{1: 126, 2: 56, 4: 56, 8: 234}` and dropping `resnet50` throughput from `312 rps` (`t=1..3s`) to `168–186 rps` (`t=5..9s`).

### Proactive Refresh at `0.75 × snapshot_max_age_ms` (AFTER)

| Arch | Median OFF (rps) | Median ON (rps) | Median Overhead | Median P50 (OFF → ON) | Median P99 (OFF → ON) | Refreshes (ON) | Profile Hits / Misses (ON) | Alloc Drift | WS Leak | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| resnet18 | 574.45 | 560.10 | **`+2.50%`** | 27.03 → 27.68 ms | 41.11 → 39.37 ms | `8` | `995–1,107` / `15,920–17,712` | `0 B` | `0 B` | `0` |
| resnet50 | 337.27 | 340.27 | **`-0.89%`** | 45.06 → 44.28 ms | 73.93 → 67.29 ms | `8` | `1,260–1,295` / `10,080–10,360` | `0 B` | `0 B` | `0` |

Proactive refresh eliminated the `5s` throughput cliff (`resnet50` 10s probe stayed pinned at `304–315 rps`, `meanBS=7.84`, `dist={1: 8, 3: 1, 8: 381}`, `red=0`) while preserving hard `bs=1` capping whenever telemetry genuinely fails or expires. Note: `reserved_after_mib` rose once from load-time pool (`96 → 196 MiB` `resnet18`, `168 → 220 MiB` `resnet50`) identically in both `OFF` and `ON` runs (`0 B` live allocated drift). Profile hits match exact `bs=1` checks per batch because worker load/warmup profiling covers `min_batch_size` (`bs=1`) only; larger unprofiled batch sizes (`bs=2..8`) miss exact 12-field provenance lookup and use conservative fallback estimates. Historical Phase 8/8.1/8.2 raw JSON files remain unchanged.
