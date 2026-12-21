# InferGrid Phase 2 Baseline — PyTorch CPU vs. GPU

Reference baseline collected on **2026-12-21** using strict FP32 (`allow_tf32=False`, `cudnn.benchmark=False`), `model.eval()`, `torch.inference_mode()`, `cpu_threads=8` (`interop=16`), fixed seed `42`, and NCHW RGB `224x224` synthetic inputs.

## Environment & Stack

- **GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (Ada Lovelace, CC `8.9`, driver `617.80`, 8187.50 MiB total / 7096.00 MiB free at CUDA verification)
- **CPU / Host:** AMD Ryzen 7 7435HS (8 cores / 16 threads), 11 GiB WSL2 RAM
- **OS / Kernel:** Ubuntu 26.04.1 LTS / `6.18.58.1-microsoft-standard-WSL2` (WSL2)
- **Software:** Python `3.12.16`, PyTorch `2.15.0+cu132`, torchvision `0.29.2+cu132`, CUDA `13.2`, cuDNN `9.26.0` (`92600`), NumPy `2.5.5`, `nvidia-ml-py 13.620.70`, `matplotlib 3.11.2`

## Executed Benchmark Runs

| Run ID | Model | Profile | Devices | Batch Sizes | Modes | Charts |
| --- | --- | --- | --- | --- | --- | --- |
| `20261221T221137Z_smoke_3c48c8` | ResNet-18 & ResNet-50 | `smoke` (3/10/1) | CPU, CUDA | `1, 4` | `model_only`, `end_to_end` | `--no-plots` |
| `20261221T221307Z_standard_711b9a` | ResNet-18 (`ResNet18_Weights.IMAGENET1K_V1`) | `standard` (10/50/3) | CPU, CUDA | `1, 2, 4, 8, 16, 32` | `model_only`, `end_to_end` | 14 files (7 PNG + 7 SVG) |
| `20261221T222232Z_standard_8cb7f6` | ResNet-50 (`ResNet50_Weights.IMAGENET1K_V2`) | `standard` (10/50/3) | CPU, CUDA | `1, 2, 4, 8` | `model_only`, `end_to_end` | 14 files (7 PNG + 7 SVG) |
| `20261221T222853Z_standard_4a71b2` | ResNet-50 (`ResNet50_Weights.IMAGENET1K_V2`) | `standard` (10/50/3) | CUDA | `1, 2, 4, 8, 16, 32` | `model_only`, `end_to_end` | 14 files (7 PNG + 7 SVG) |
| `20261221T223521Z_standard_dd5378` *(Phase 2.5)* | ResNet-50 (`ResNet50_Weights.IMAGENET1K_V2`) | `standard` (10/50/3) | CPU, CUDA | `16, 32` | `model_only`, `end_to_end` | 14 files (7 PNG + 7 SVG) |

**Completed in Phase 2.5:**
- Missing ResNet-50 CPU FP32 `bs=16, 32` (`model_only` and `end_to_end`) and matching CUDA runs completed in `20261221T223521Z_standard_dd5378` (see [phase-02-5.md](../audits/phase-02-5.md)).
- Optional `bs=64` and `EXTENDED` profile (30/200/5) remain unexecuted.

## Key Performance Takeaways (Median Latency, Sequential Throughput)

### ResNet-18 (`STANDARD`, run `20261221T221307Z_standard_711b9a`)
- **`model_only` `bs=1`:** CPU `29.553 ms` (`28.1 img/s`), CUDA FP32 `4.366 ms` (`195.3 img/s`, **6.77×**), CUDA FP16 `7.918 ms` (`113.5 img/s`, **3.73×**)
- **`model_only` `bs=8`:** CPU `157.967 ms` (`50.6 img/s`), CUDA FP32 `4.642 ms` (`1622.6 img/s`, **34.03×**), CUDA FP16 `6.542 ms` (`1139.5 img/s`, **24.15×**)
- **`model_only` `bs=16` (FP16 crossover):** CUDA FP32 `9.037 ms` (`1487.1 img/s`), CUDA FP16 **`5.324 ms` (`2429.0 img/s`, 1.70× faster than FP32)**
- **`model_only` `bs=32`:** CPU `701.042 ms` (`45.4 img/s`), CUDA FP32 `18.704 ms` (`1708.9 img/s`, **37.48×**), CUDA FP16 **`9.464 ms` (`3362.3 img/s`, 74.08× vs CPU, 1.98× vs FP32)**
- **`end_to_end` `bs=32`:** CUDA FP16 **`12.439 ms` (`2553.3 img/s`)** (~24% H2D+D2H/sync overhead vs `model_only`).

### ResNet-50 (`STANDARD`, runs `20261221T222232Z_standard_8cb7f6` & `20261221T222853Z_standard_4a71b2`)
- **`model_only` `bs=1`:** CPU `62.031 ms` (`15.8 img/s`), CUDA FP32 `11.958 ms` (`75.4 img/s`, **5.19×**), CUDA FP16 `16.451 ms` (`58.7 img/s`, **3.77×**)
- **`model_only` `bs=8`:** CPU `444.830 ms` (`18.0 img/s`), CUDA FP32 `14.296 ms` (`548.5 img/s`, **31.12×**), CUDA FP16 `14.858 ms` (`486.3 img/s`, **29.94×**)
- **`model_only` `bs=16` (FP16 crossover):** CUDA FP32 `30.527 ms` (`523.7 img/s`), CUDA FP16 **`14.237 ms` (`1026.0 img/s`, 2.14× faster than FP32)**
- **`model_only` `bs=32`:** CUDA FP32 `63.000 ms` (`508.1 img/s`), CUDA FP16 **`28.419 ms` (`1124.7 img/s`, 2.22× faster than FP32)**
- **`end_to_end` `bs=32`:** CUDA FP16 **`31.709 ms` (`1005.6 img/s`)** (~10.4% H2D+D2H/sync overhead vs `model_only`).

## Interpretation: Measured Facts vs. Derived Calculations vs. Hypotheses

### 1. Directly Measured Findings
- ResNet-18 `bs=1` `model_only`: CPU FP32 median `29.553 ms`, CUDA FP32 `4.366 ms`, CUDA FP16 `7.918 ms`.
- ResNet-18 `bs=16` `model_only`: CUDA FP32 median `9.037 ms`, CUDA FP16 median `5.324 ms`.
- ResNet-18 `bs=32` `model_only`: CPU FP32 median `701.042 ms`, CUDA FP32 `18.704 ms`, CUDA FP16 `9.464 ms`; peak PyTorch allocated VRAM `259.1 MiB` (FP32) vs `144.4 MiB` (FP16).
- ResNet-18 `bs=32` `end_to_end`: CUDA FP16 median `12.439 ms` (`2553.3 img/s` sequential).
- ResNet-50 `bs=1..8` `model_only`: CUDA FP16 median latencies (`13.758–16.845 ms`) exceeded CUDA FP32 (`11.173–14.323 ms`).
- ResNet-50 `bs=16..32` `model_only`: CUDA FP16 median latencies (`14.237 ms`, `28.419 ms`) were lower than CUDA FP32 (`30.527 ms`, `63.000 ms`).
- Variance (`std`) was higher at `bs=1..8` (`1.3–4.8 ms` on CUDA) than at `bs=32` (`0.11–0.30 ms` on CUDA `model_only`).

### 2. Derived Calculations (from Same-Run Measurements)
- **Median latency speedup** = `reference_median_ms / candidate_median_ms` (e.g., ResNet-18 `bs=32` `model_only`: FP32 vs CPU = `37.48×`, FP16 vs CPU = `74.08×`, FP16 vs FP32 = `1.98×`).
- **Sequential throughput speedup** = `candidate_img_per_s / reference_img_per_s` (e.g., ResNet-18 `bs=32` `model_only`: FP16/FP32 = `3362.3 / 1708.9 = 1.97×`; note that median latency speedup and throughput speedup differ when tail spikes affect total elapsed time!).
- **Mode gap (`end_to_end` − `model_only`)** at `bs=32` CUDA FP16: `+2.975 ms` (`~23.9%` of end-to-end median) on ResNet-18; `+3.290 ms` (`~10.4%` of end-to-end median) on ResNet-50.
- **Process VRAM reduction** at `bs=32` (FP16 vs FP32 peak allocated): `44.3%` lower on ResNet-18, `46.4%` lower on ResNet-50.

### 3. Hypotheses Requiring Profiler Evidence (NOT Proven Here)
- *Hypothesis:* Small-batch (`bs=1..8`) flat latency and FP16 slower-than-FP32 behavior are driven by CPU/Python eager dispatch, kernel-launch latency, and/or WSL2 `/dev/dxg` submission overhead. **Requires verification with Nsight Systems (`nsys`).**
- *Hypothesis:* The FP16 speedup crossover at `bs=16..32` reflects Ada Tensor Core utilization surpassing launch overhead. **Requires verification with Nsight Compute (`ncu`) kernel metrics.**
- *Hypothesis:* ResNet-50 FP32 throughput plateauing near `~508–524 img/s` at `bs=8..32` indicates FP32 compute/power saturation on the 100W laptop GPU. **Requires verification with `ncu` roofline and synchronized clock/power logs.**

## Numerical Correctness Findings (Pre-Declared Tolerances Kept Unchanged)

- **All `cuda_fp32` checks `bs=1..16` (ResNet-18) and `bs=1..8` (ResNet-50):** **`PASS`** (`max_abs_err <= 5.48e-6`, `cosine_sim = 1.000000`, `top1 = 1.000`, `top5 = 1.000`).
- **One `cuda_fp32` `FAIL`:** ResNet-18 `bs=32` — `top5_overlap = 0.994` (`159/160` top-5 slots matched; 1 near-tie rank-5 flip from an `8.583e-6` rounding difference while `cosine_sim = 1.000000` and `top1 = 1.000`).
- **All `cuda_fp16` checks:** **`FAIL`** strictly due to **`max_rel_error`** (`6.49` to `29.54` vs pre-declared `0.10` tolerance). All other FP16 metrics were well within tolerance (`max_abs_err <= 1.83e-2 <= 5e-2`, `mean_abs_err <= 2.47e-3 <= 5e-3`, `cosine_sim >= 0.999998`, `top1 = 1.000`, `top5 >= 0.994`). The `max_rel_error` spikes occur because unnormalized ImageNet logits cross zero, where tiny FP16 rounding differences divided by near-zero reference logits amplify relative error.

> Tolerances were **not** loosened. Future phases should supplement `max_rel_error` with `atol + rtol * |ref|` (like `torch.allclose`) alongside the existing strict metrics without removing historical checks.

## Peak Process GPU Memory (PyTorch Allocator)

| Model | BS | FP32 Peak Alloc (MiB) | FP32 Peak Reserved (MiB) | FP16 Peak Alloc (MiB) | FP16 Peak Reserved (MiB) |
| --- | --- | --- | --- | --- | --- |
| ResNet-18 | 1 | `71.7` | `96.0` | `28.5` | `66.0` |
| ResNet-18 | 8 | `98.3` | `120.0` | `53.1` | `66.0` |
| ResNet-18 | 32 | `259.1` | `282.0` | `144.4` | `198.0` |
| ResNet-50 | 1 | `125.6` | `168.0` | `55.4` | `120.0` |
| ResNet-50 | 8 | `181.9` | `224.0` | `94.8` | `118.0` |
| ResNet-50 | 32 | `434.6` | `532.0` | `232.8` | `374.0` |

## Chart Locations

- ResNet-18 `STANDARD`: `benchmarks/reports/20261221T221307Z_standard_711b9a/charts/` (7 PNG + 7 SVG)
- ResNet-50 `STANDARD` (CPU+CUDA `bs=1..8`): `benchmarks/reports/20261221T222232Z_standard_8cb7f6/charts/` (7 PNG + 7 SVG)
- ResNet-50 `STANDARD` (CUDA `bs=1..32`): `benchmarks/reports/20261221T222853Z_standard_4a71b2/charts/` (7 PNG + 7 SVG)
