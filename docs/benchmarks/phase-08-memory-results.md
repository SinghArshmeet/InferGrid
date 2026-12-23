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
