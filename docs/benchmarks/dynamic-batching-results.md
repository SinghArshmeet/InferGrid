# Phase 7 Dynamic Batching Benchmark Results

- **Hardware:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM), AMD Ryzen 7 7435HS, 24 GB RAM (WSL2 Ubuntu)
- **Software:** Python 3.12, PyTorch `2.15.0+cu132`, CUDA `13.2`, `allow_tf32=False`
- **Raw measurements (gitignored):** `benchmarks/results/phase-07/results.json`
- **Script:** [bench_phase7_batching.py](file:///home/paaji/projects/InferGrid/scripts/bench_phase7_batching.py)
- **Charts:** [docs/benchmarks/charts/phase-07/](file:///home/paaji/projects/InferGrid/docs/benchmarks/charts/phase-07/)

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

1. **Dynamic batching hurts `c=1`:** at single-client concurrency, waiting up to `max_queue_delay_ms=2ms` reduces throughput (`0.63×` R18, `0.79×` R50).
2. **Pipelining effect:** on ResNet-50 at `c=32`, dynamic batching with `avgBS=8` (`334.0 sps`) exceeded single-stream pre-batched `bs=32` (`288.6 sps`) because `max_in_flight_batches=4` overlapped IPC/host prep with GPU execution.
3. **Host-side IPC dominates small-batch overhead:** NVML GPU utilization only reached `27–58%` on FP32; binary serialization over pipes (`multiprocessing.Pipe`) and single-threaded Python packing remain the main non-GPU overhead before ONNX/TensorRT/shared-memory optimizations in later phases.
4. **Best measured configurations:** ResNet-18 FP32 `max_bs=8, delay=1–2ms` balances low P99 (`53.8 ms`) and high throughput (`495.4 sps` at `c=16`, peaking at `559.9 sps` at `c=32`); ResNet-50 FP32 `max_bs=16, delay=2ms` (`avgBS=8`) reaches `334.0 sps` at `c=32`.
