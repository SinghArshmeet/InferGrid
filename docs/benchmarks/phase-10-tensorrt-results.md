# Phase 10 Benchmark Results — Native TensorRT 11.5 vs PyTorch vs ONNX Runtime

> **Hardware:** NVIDIA GeForce RTX 4060 Laptop GPU (`sm_89`, `8,187.5 MiB` VRAM, driver `617.80`), AMD Ryzen 7 7435HS, WSL2 Ubuntu, Python `3.12.16`.  
> **Stack:** PyTorch `2.15.0+cu132` (CUDA `13.2`, cuDNN `92600`), ONNX Runtime `1.32.0`, TensorRT `11.5.0.63` (strongly typed, zero downgrades).  
> **Raw evidence:** gitignored `benchmarks/results/phase-10/` (`engine_builds.json`, `numerical_matrix.json`, `three_backend_bench.json`, `imagenetv2_trt_summary.json`).

## 1. Engine Compilation Matrix (Offline Subprocess, `WORKSPACE` Capped, Zero Warnings)
All 15 engines built cleanly on the first pass with **`0` warnings** and `peak_build_vram_mib` between `1,338` and `1,583 MiB`.

| Label | Profile | Mode | Cache Hit | Timing Cache Hit | Build Time (s) | Size (MiB) | Peak VRAM (MiB) |
|---|---|---|:---:|:---:|---:|---:|---:|
| `tiny_conv_fp32_strict` | `1-16-32` | `fp32_strict` | Yes | No | 3.46 | 0.09 | 1,356.7 |
| `tiny_conv_fp16_mixed` | `1-16-32` | `fp16_mixed_fp32_io` | No | Yes | 8.23 | 0.07 | 1,351.0 |
| `tiny_conv_fp16_pure` | `1-16-32` | `fp16_pure` | No | Yes | 2.54 | 0.06 | 1,338.2 |
| `resnet18_fp32_strict` | `1-16-32` | `fp32_strict` | No | Yes | 13.20 | 65.80 | 1,531.0 |
| `resnet18_fp32_tf32` | `1-16-32` | `fp32_tf32` | No | Yes | 13.58 | 50.57 | 1,582.6 |
| `resnet18_fp16_mixed` | `1-16-32` | `fp16_mixed_fp32_io` | No | Yes | 24.79 | 22.55 | 1,422.3 |
| `resnet18_fp16_pure` | `1-16-32` | `fp16_pure` | No | Yes | 4.14 | 22.54 | 1,374.7 |
| `resnet18_fp32_opt4` | `1-4-32` | `fp32_strict` | No | Yes | 11.41 | 72.80 | 1,510.4 |
| `resnet18_fp32_opt8` | `1-8-32` | `fp32_strict` | No | Yes | 11.73 | 65.83 | 1,510.4 |
| `resnet18_fp32_fixed1` | `1-1-1` | `fp32_strict` | No | Yes | 11.19 | 58.41 | 1,404.4 |
| `resnet18_fp32_fixed16` | `16-16-16` | `fp32_strict` | No | Yes | 12.95 | 72.78 | 1,419.2 |
| `resnet50_fp32_strict` | `1-16-32` | `fp32_strict` | No | Yes | 24.14 | 108.36 | 1,570.7 |
| `resnet50_fp32_tf32` | `1-16-32` | `fp32_tf32` | No | Yes | 23.24 | 107.92 | 1,572.7 |
| `resnet50_fp16_mixed` | `1-16-32` | `fp16_mixed_fp32_io` | No | Yes | 25.15 | 49.23 | 1,437.8 |
| `resnet50_fp16_pure` | `1-16-32` | `fp16_pure` | No | Yes | 6.87 | 49.16 | 1,410.9 |

## 2. Numerical Validation Matrix (Reference: PyTorch CPU FP32, Unchanged Phase 2.5 `combined_v1`)
FP32 tolerance: `atol=1e-5, rtol=1.3e-6`. FP16 tolerance: `atol=1e-2, rtol=1e-2`.

| Model | Config | `combined_v1` Pass | Worst `maxAbs` | Worst `fails` | Top-1 Agree | Status |
|---|---|---:|---:|---:|---:|---|
| `tiny_conv` | `trt_cuda_fp32_strict` | **6/6** | `5.96e-08` | 0 | 1.000 | `STANDARD`-eligible |
| `tiny_conv` | `trt_cuda_fp16_mixed` / `pure` | **6/6** | `1.84e-04` | 0 | 1.000 | `STANDARD`-eligible |
| `resnet18` | `pytorch_cuda_fp32` | **6/6** | `7.15e-06` | 0 | 1.000 | `STANDARD`-eligible |
| `resnet18` | `ort_cuda_fp32` (`EXHAUSTIVE`) | **6/6** | `8.58e-06` | 0 | 1.000 | `STANDARD`-eligible |
| `resnet18` | `trt_cuda_fp32_strict` | **6/6** | `1.05e-05` | 0 | 1.000 | `STANDARD`-eligible |
| `resnet18` | `trt_cuda_fp32_tf32` | 0/6 | `6.08e-03` | 31,698 | 1.000 | Diagnostic-only |
| `resnet18` | `trt_cuda_fp16_mixed` | 2/6 (`BS=1,2`) | `2.45e-02` | 18 | 1.000 | Diagnostic-only (`BS>=4`) |
| `resnet18` | `trt_cuda_fp16_pure` | 2/6 (`BS=1,2`) | `2.16e-02` | 22 | 1.000 | Diagnostic-only (`BS>=4`) |
| `resnet50` | `ort_cuda_fp32` (`EXHAUSTIVE`) | 4/6 (`BS=4..32`) | `3.23e-04` | 1,747 | 1.000 | Diagnostic-only (`BS=1,2`) |
| `resnet50` | **`trt_cuda_fp32_strict`** | **6/6** | **`4.65e-06`** | **0** | **1.000** | **`STANDARD`-eligible** |
| `resnet50` | `trt_cuda_fp32_tf32` | 0/6 | `1.01e-02` | 31,545 | 1.000 | Diagnostic-only |
| `resnet50` | `trt_cuda_fp16_mixed` / `pure` | 5/6 (`BS=1..16`) | `1.88e-02` | 1 (`BS=32`) | 1.000 | Diagnostic-only (`BS=32`) |

![Numerical Error](charts/phase-10/09_numerical_error_vs_bs.png)

## 3. Model-Only Three-Backend Matrix (5 Alternating Paired Repetitions, CUDA Events)

### Cached Load & Warmup Times
| Config | Load (ms) | Warmup (ms) | Engine Device Mem (MiB) | I/O Buffers (MiB) | PT Allocator (MiB) |
|---|---:|---:|---:|---:|---:|
| `resnet18_pt_fp32` | 848.9 | 772.5 | — | — | 44.69 (res 96.0) |
| `resnet18_ort_fp32` | 710.9 | 418.9 | — | — | outside PT |
| `resnet18_trt_fp32_strict` | 441.5 | 159.8 | 147.00 | 18.50 | 18.50 (IO only) |
| `resnet18_trt_fp16_mixed` | **67.8** | **9.0** | 73.50 | 18.50 | 18.50 (IO only) |
| `resnet18_trt_fp16_pure` | **47.2** | **9.2** | 73.50 | 9.25 | 9.25 (IO only) |
| `resnet50_pt_fp32` | 1,023.0 | 159.3 | — | — | 97.73 (res 168.0) |
| `resnet50_ort_fp32` | 978.7 | 232.6 | — | — | outside PT |
| `resnet50_trt_fp32_strict` | **269.4** | **27.8** | 257.25 | 18.50 | 18.50 (IO only) |
| `resnet50_trt_fp16_mixed` | **91.5** | **10.8** | 125.56 | 18.50 | 18.50 (IO only) |
| `resnet50_trt_fp16_pure` | **87.3** | **11.7** | 125.56 | 9.25 | 9.25 (IO only) |

### Median Latency & Throughput (`BS=1, 16, 32`)
| Model | BS | Backend / Precision | H2D (ms) | GPU Exec (ms) | D2H (ms) | Total (ms) | Throughput (SPS) |
|---|---:|---|---:|---:|---:|---:|---:|
| ResNet-18 | 1 | PyTorch FP32 | 0.26 | 4.728 | 0.13 | 5.403 | 185.1 |
| ResNet-18 | 1 | ORT FP32 (`EXHAUSTIVE`) | —* | 2.069 | —* | 2.171 | 460.7 |
| ResNet-18 | 1 | **TRT FP32 strict** | 0.19 | **1.243** | 0.09 | **2.030** | **492.5** |
| ResNet-18 | 1 | TRT FP16 mixed | 0.18 | **0.581** | 0.10 | **1.352** | **739.8** |
| ResNet-18 | 1 | TRT FP16 pure | 0.20 | 0.634 | 0.12 | 1.415 | 706.7 |
| ResNet-18 | 32 | PyTorch FP32 | 2.84 | 19.060 | 0.36 | 27.595 | 1,159.6 |
| ResNet-18 | 32 | PyTorch FP16 | 3.03 | 9.806 | 0.24 | 18.301 | 1,748.5 |
| ResNet-18 | 32 | ORT FP32 (`EXHAUSTIVE`) | —* | 21.292 | —* | 26.226 | 1,220.2 |
| ResNet-18 | 32 | **TRT FP32 strict** | 2.70 | **12.577** | 0.32 | **21.422** | **1,493.8** |
| ResNet-18 | 32 | TRT FP16 mixed | 2.60 | 3.370 | 0.22 | 12.207 | 2,621.4 |
| ResNet-18 | 32 | **TRT FP16 pure** | 1.50 | **3.298** | 0.13 | **6.806** | **4,701.5** |
| ResNet-50 | 1 | PyTorch FP32 | 0.28 | 13.698 | 0.18 | 14.378 | 69.5 |
| ResNet-50 | 1 | ORT FP32 (`DEFAULT`) | —* | 10.273 | —* | 10.426 | 95.9 |
| ResNet-50 | 1 | **TRT FP32 strict** | 0.24 | **3.341** | 0.10 | **4.187** | **238.8** |
| ResNet-50 | 1 | TRT FP16 pure | 0.16 | **1.241** | 0.09 | **1.980** | **505.1** |
| ResNet-50 | 32 | PyTorch FP32 | 2.89 | 63.483 | 0.43 | 68.810 | 465.1 |
| ResNet-50 | 32 | PyTorch FP16 | 3.10 | 28.956 | 0.35 | 34.502 | 927.5 |
| ResNet-50 | 32 | ORT FP32 (`DEFAULT`) | —* | 78.123 | —* | 79.925 | 400.4 |
| ResNet-50 | 32 | **TRT FP32 strict** | 2.80 | **32.046** | 0.39 | **37.745** | **847.8** |
| ResNet-50 | 32 | TRT FP16 mixed | 2.85 | 9.278 | 0.31 | 15.064 | 2,124.3 |
| ResNet-50 | 32 | **TRT FP16 pure** | 1.62 | **9.241** | 0.22 | **13.204** | **2,423.5** |

*\*ORT standard `session.run()` folds H2D/D2H into `model_exec_ms`.*

### Energy Efficiency (NVML Rep 0, `BS=32`)
- **ResNet-18:** `pt_fp32` `21.4 samples/J` (`54.2 W`) vs `trt_fp32_strict` `22.7 samples/J` (`63.7 W`) vs **`trt_fp16_pure` `84.3 samples/J` (`55.7 W`, `3.94×` PT FP32)**.
- **ResNet-50:** `pt_fp32` `6.7 samples/J` (`69.3 W`) vs `trt_fp32_strict` `8.9 samples/J` (`93.0 W`) vs **`trt_fp16_pure` `34.3 samples/J` (`73.1 W`, `5.12×` PT FP32)**.

![Throughput vs BS](charts/phase-10/02_throughput_vs_batch_size.png)
![Stage Breakdown](charts/phase-10/04_stage_breakdown_bs16.png)
![Compile vs Load](charts/phase-10/05_compile_vs_load_time.png)
![Memory Accounting](charts/phase-10/10_trt_memory_accounting.png)

## 4. Dynamic vs Fixed Optimization Profiles (ResNet-18 FP32 Strict)
- `fixed1 (1-1-1)` achieved **sub-millisecond GPU exec (`1.027 ms`, `total=1.807 ms`, `553.3 SPS`; `0.971 ms` in first run)**.
- `fixed16 (16-16-16)` achieved `exec=5.998 ms` (`1,714.2 SPS`) vs dynamic `1-16-32` at `BS=16`: `exec=6.511 ms` (`1,532.7 SPS`, `+11.8%` for fixed shape).
- Dynamic `1-8-32` balanced low-batch latency (`BS=1` `1.270 ms` exec) and peak throughput (`BS=32` `1,740.6 SPS`).

![Profiles](charts/phase-10/06_dynamic_vs_fixed_profiles.png)

## 5. Worker IPC, Dynamic Batching & Sustained 30s Stability (ResNet-18 CUDA)
| Backend | Batching | Concurrency | RPS | P50 (ms) | P95 (ms) | Eff. BS | Errors |
|---|---|---:|---:|---:|---:|---:|---:|
| PyTorch FP32 | Off / On | 16 / 64 | 133.1 / 482.2 | 118.9 / 130.0 | 131.7 / 167.8 | 1 / 32 | 0 / 0 |
| ORT FP32 | Off / On | 16 / 64 | 294.0 / 669.7 | 53.6 / 90.9 | 56.4 / 104.6 | 1 / 32 | 0 / 0 |
| **TRT FP32 strict** | **Off / On** | **16 / 64** | **291.8 / 508.0** | **53.7 / 123.0** | **61.9 / 144.3** | **1 / 32** | **0 / 0** |
| **TRT FP16 mixed** | **Off / On** | **16 / 64** | **409.0 / 684.8** | **34.8 / 73.9** | **57.5 / 120.7** | **1 / 32** | **0 / 0** |

**Sustained 30s (`c=32`, `batching=True`, `0` errors):**
- `resnet18_trt_fp32_strict`: `12,576` reqs, **`418.94 RPS`**, `p50=75.04 ms`, `p99=108.04 ms`, `33.0%` GPU util, `18.12 W`, `41°C`, peak VRAM `1,741.3 MiB`.
- `resnet18_trt_fp16_mixed`: `13,952` reqs, **`464.82 RPS`**, `p50=69.72 ms`, `p99=100.14 ms`, `31.0%` GPU util, **`8.67 W`**, `37°C`, peak VRAM `1,605.3 MiB`.

## 6. Authenticated Binary HTTP Benchmark (Live PostgreSQL 16 + Redis 7, `STANDARD` Only)

> **Phase 10.1 RCA Update:** The initial Phase 10 run observed `resnet50_onnxruntime` (`DEFAULT`) collapsing to `0.1 RPS` (`504`/`429`) at `c>=8`. Controlled A/B reproduction (`scripts/repro_phase101_r50_ort.py`) proved the root cause was an **undrained `65,536`-byte `stderr=subprocess.PIPE`** inside the Phase 10 benchmark harness overflowing on ORT's `53` `conv.cc:439 UpdateState` WARNING lines per unique batch size (`8,801` bytes/BS; `66,317` bytes at `c=8` vs `1,288,678` bytes / `7,314` lines to a regular file!). The `429`s were `QUEUE_FULL` backpressure behind the blocked worker — **not** Redis rate limiting. Fixing both the harness (`stderr` → file) and `ONNXRuntimeBackend` (`so.log_severity_level = 3`) restored **`100% HTTP 200` across all `3,840` requests**.

| Model / Backend | Peak RPS (conc) | P50 @ Peak (ms) | P95 @ Peak (ms) | Statuses |
|---|---:|---:|---:|---|
| `resnet18_onnxruntime` (`EXHAUSTIVE`) | **147.4** (`c=16`) | 95.96 | 198.12 | `200: 100%` |
| `resnet18_trt_fp32` | **143.0** (`c=32`) | 202.57 | 329.66 | `200: 100%` |
| `resnet18_pytorch` | 131.8 (`c=16`) | 102.47 | 166.95 | `200: 100%` |
| **`resnet50_trt_fp32`** | **133.1 (`c=16`)** | **105.46** | **184.96** | **`200: 100%` (+18.6% vs PT; `c=1`: `43.9` vs `28.8`)** |
| **`resnet50_onnxruntime` (`DEFAULT`)** | **129.0 (`c=16`)** | **102.62** | **188.75** | **`200: 100%` (was `0.1 RPS` before fix!)** |
| `resnet50_pytorch` | 112.2 (`c=32`) | 251.00 | 360.72 | `200: 100%` |

![Worker vs HTTP](charts/phase-10/07_worker_vs_http_rps.png)
![HTTP Tail Latency](charts/phase-10/08_http_tail_latency_c32.png)

## 7. Complete Image Preprocessing + Inference Pipeline (`BS=32`, Pillow → Tensor → GPU)
- **ResNet-18:** PT FP32 `526.3 SPS` · ORT FP32 `637.7 SPS` · **TRT FP32 strict `713.8 SPS`** · **TRT FP16 mixed `878.3 SPS`**
- **ResNet-50:** PT FP32 `335.0 SPS` · ORT FP32 `284.7 SPS` · **TRT FP32 strict `492.4 SPS` (`1.47×` PT)** · **TRT FP16 mixed `802.0 SPS` (`2.39×` PT)**

## 8. Real-World Accuracy (ImageNetV2 MatchedFrequency, `10,000` Images)
| Run ID | Top-1 [95% Wilson CI] | Top-5 | NLL | ECE | Brier | Agree vs PT FP32 | ΔTop-1 (McNemar `p`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `r18_trt_cuda_fp32_full` | **57.28%** [56.31, 58.25] | 79.89% | 1.9249 | 0.0665 | 0.5615 | **100.00%** (`0` chg) | +0.000 pp (`1.0000`) |
| `r18_trt_cuda_fp16_mixed_full`* | 57.30% [56.33, 58.27] | 79.87% | 1.9249 | 0.0663 | 0.5615 | 99.54% (`46` chg) | +0.020 pp (`0.8388`) |
| `r18_trt_cuda_fp16_pure_full`* | 57.24% [56.27, 58.21] | 79.85% | 1.9248 | 0.0669 | 0.5615 | 99.62% (`38` chg) | -0.040 pp (`0.4807`) |
| `r50_trt_cuda_fp32_full` | **69.89%** [68.98, 70.78] | 88.86% | 1.8742 | 0.3468 | 0.5675 | **100.00%** (`0` chg) | +0.000 pp (`1.0000`) |
| `r50_trt_cuda_fp16_mixed_full`* | 69.90% [68.99, 70.79] | 88.85% | 1.8730 | 0.3465 | 0.5671 | 99.68% (`32` chg) | +0.010 pp (`1.0000`) |
| `r50_trt_cuda_fp16_pure_full`* | 69.90% [68.99, 70.79] | 88.85% | 1.8730 | 0.3465 | 0.5671 | 99.68% (`32` chg) | +0.010 pp (`1.0000`) |

*\*Diagnostic-only for `STANDARD` deployment admission. Historical `logits.npz` absent from Phase 6.5 PT dirs, so paired metrics derive strictly from `predictions.csv`.*

![Accuracy vs Throughput](charts/phase-10/11_accuracy_vs_throughput.png)

## 9. 20-Cycle TensorRT GPU Memory Lifecycle Proof (`resnet18_fp32_strict`)
Measured directly via `torch.cuda.mem_get_info(0)` across 20 full `load -> warmup -> infer -> unload` cycles on RTX 4060 Laptop GPU (`8,187.5 MiB` total):
- Baseline used (before cycle 1): `1,091.5 MiB`
- Cycle 1 / Cycle 2 / Cycle 20 after unload: **`1,125.5 MiB` / `1,125.5 MiB` / `1,125.5 MiB`**
- Max / Min after unload across all 20 cycles: `1,125.5 MiB` / `1,125.5 MiB`
- **Net drift (cycle 1 → 20 and cycle 2 → 20): `0.00 MiB`**
- Peak used during inference (cycles 1–20): `1,371.5 MiB`

## 10. Aspiration Assessment (Honest Verdict)
| Aspiration | Target | Measured Result | Verdict |
|---|---|---|---|
| ResNet-18 `BS=1` latency | `< 2.0 ms` | **`1.807 ms` (`fixed1` FP32 strict)**, `1.352 ms` (`FP16 mixed`), `2.030 ms` (dynamic `1-16-32` FP32 strict) | **MET** |
| Worker throughput | `> 400 RPS` | **`409.0 RPS`** (`FP16 mixed` unbatched `c=16`), `291.8 RPS` (FP32 strict unbatched) | **MET (FP16m)** / partial (FP32) |
| Dynamic batching throughput | `> 500 RPS` | **`508.0 RPS` (FP32 strict `c=64`)**, **`684.8 RPS` (FP16 mixed `c=64`)** | **MET** |
| Authenticated HTTP throughput | `> 170 RPS` | **`147.4 RPS` (R18 ORT)**, **`143.0 RPS` (R18 TRT)**, **`133.1 RPS` (R50 TRT)**, **`129.0 RPS` (R50 ORT)** | **NOT MET** — bounded by single-process ASGI + `multiprocessing.Pipe` IPC, NOT GPU compute |
