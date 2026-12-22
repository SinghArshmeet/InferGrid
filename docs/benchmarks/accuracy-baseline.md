# Phase 6.5 — Real-World Accuracy & Performance Baseline

> **Dataset:** ImageNetV2 — `MatchedFrequency` (10,000 images, 1,000 numeric classes, 10/class, 0 corrupted).  
> **Source:** Hugging Face `vaishaal/ImageNetV2` commit `d626240be2538720e83103a0e1178d24aca8b12c`.  
> **Archive SHA-256 (local == HF Git LFS OID):** `f0c37fdf925916b19ea1323cd9a2208cdb6959ba2c32eef2a7fc393835c9ca7c`.  
> **Manifest SHA-256:** `d9b06e5b8a079cda2f1a14e6cfbc385378ff67fd9cb3d7dca4bc979846579e76`.  
> **Hardware:** NVIDIA GeForce RTX 4060 Laptop GPU (8,188 MiB, driver `617.80`), AMD Ryzen 7 7435HS, 11 GiB WSL2 RAM.  
> **Software:** PyTorch `2.15.0+cu132`, torchvision `0.29.2+cu132`, batch size `32` (final partial batch size `16` included in per-batch means), TF32 **disabled**.

> **Eligibility Notice:** All CUDA FP16 numbers below are **research/diagnostic evaluations only**. Passing classification accuracy does **not** override Phase 2.5 numerical validation or promote FP16 configurations to `STANDARD` production deployment.

## 1. Model Weights & Exact Preprocessing

| Model | Weight Enum | Checkpoint SHA-256 | Resize / Crop / Interp | Mean / Std |
| --- | --- | --- | --- | --- |
| ResNet-18 | `ResNet18_Weights.IMAGENET1K_V1` | `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec` | `256` / `224` / `bilinear` | `[0.485,0.456,0.406]` / `[0.229,0.224,0.225]` |
| ResNet-50 | `ResNet50_Weights.IMAGENET1K_V2` | `11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca` | **`232`** / `224` / `bilinear` | `[0.485,0.456,0.406]` / `[0.229,0.224,0.225]` |

## 2. FULL Matrix (`10,000` Unique Paired Images — Complete MatchedFrequency)

### 2.1 Classification Quality & Calibration

| Config | Top-1 (95% Wilson CI) | Top-5 (95% Wilson CI) | Macro P / R / F1 | Balanced Acc | Mean Conf | NLL | ECE (15 bins) | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet-18 CPU FP32 | **57.28%** [56.31, 58.25] | **79.89%** [79.09, 80.66] | 0.5933 / 0.5728 / 0.5681 | 0.5728 | 0.6393 | 1.9249 | **0.0665** | 0.5615 |
| ResNet-18 CUDA FP32 | **57.28%** [56.31, 58.25] | **79.89%** [79.09, 80.66] | 0.5933 / 0.5728 / 0.5681 | 0.5728 | 0.6393 | 1.9249 | **0.0665** | 0.5615 |
| ResNet-18 CUDA FP16* | **57.27%** [56.30, 58.24] | **79.86%** [79.06, 80.63] | 0.5933 / 0.5727 / 0.5681 | 0.5727 | 0.6394 | 1.9248 | **0.0667** | 0.5615 |
| ResNet-50 CPU FP32 | **69.89%** [68.98, 70.78] | **88.86%** [88.23, 89.46] | 0.7158 / 0.6989 / 0.6952 | 0.6989 | 0.3521 | 1.8742 | **0.3468** | 0.5675 |
| ResNet-50 CUDA FP32 | **69.89%** [68.98, 70.78] | **88.86%** [88.23, 89.46] | 0.7158 / 0.6989 / 0.6952 | 0.6989 | 0.3521 | 1.8742 | **0.3468** | 0.5675 |
| ResNet-50 CUDA FP16* | **69.94%** [69.03, 70.83] | **88.86%** [88.23, 89.46] | 0.7163 / 0.6994 / 0.6956 | 0.6994 | 0.3523 | 1.8736 | **0.3471** | 0.5674 |

\* Research/diagnostic only. **Observed calibration finding:** ResNet-50 (`IMAGENET1K_V2`) exhibits **underconfidence** (mean confidence `0.3521` vs. accuracy `69.89%`, **ECE = `0.3468`**). Modern regularization techniques used in `V2` training recipes (such as label smoothing, MixUp, and CutMix) are *possible explanations*, not experimentally proven causes in this study.

### 2.2 Paired Accuracy Preservation vs. CPU FP32 Reference (`accuracy_eval_v1`)

| Candidate | Δ Top-1 (pp) | Retention | Δ Top-5 (pp) | Top-1 Agree | Top-5 Overlap | Flips (C→I / I→C / I→I') | Mean / Max Logit Err | Cosine | Bootstrap 95% CI | McNemar (b, c, p) | Policy |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- | --- | --- |
| R18 CUDA FP32 | +0.000 | 100.000% | +0.000 | **100.00%** | 100.00% | 0 / 0 / 0 | 2e-6 / 3.8e-5 | 1.000000 | [+0.000, +0.000] pp | b=0, c=0, p=1.0 | PASS |
| R18 CUDA FP16* | -0.010 | 99.983% | -0.030 | **99.81%** | 99.80% | 5 / 4 / 10 | 0.004079 / 0.075688 | 0.999998 | [-0.070, +0.050] pp | b=5, c=4, p=1.0 | PASS |
| R50 CUDA FP32 | +0.000 | 100.000% | +0.000 | **100.00%** | 100.00% | 0 / 0 / 0 | 1e-6 / 6.5e-5 | 1.000000 | [+0.000, +0.000] pp | b=0, c=0, p=1.0 | PASS |
| R50 CUDA FP16* | +0.050† | 100.072% | +0.000 | **99.81%** | 99.69% | 1 / 6 / 12 | 0.001571 / 0.114394 | 0.999990 | [+0.000, +0.100] pp | b=1, c=6, p=0.125 | PASS |

† **Statistically inconclusive:** The observed `+0.050 pp` Top-1 difference for ResNet-50 CUDA FP16 (`b=1` ref-only, `c=6` cand-only, exact McNemar `p=0.125`, paired stratified bootstrap 95% CI `[+0.000, +0.100] pp`) does **not** establish a statistically significant accuracy improvement over CPU FP32.

### 2.3 Performance, Efficiency & Speedup Decomposition (Batch Size 32, Sequential Runs)

| Config | Load (s) | Elapsed (s) | img/s | Correct/s | Model P50 / P95 / P99 (ms/b) | E2E P50 / P95 / P99 (ms/b) | Peak Alloc / Res (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R18 CPU FP32 | 0.35 | 303.79 | 32.92 | 18.86 | 708.77 / 789.04 / 861.42 | 941.84 / 1078.40 / 1242.76 | N/A |
| R18 CUDA FP32 | 0.65 | 91.07 | 109.81 | 62.90 | 37.64 / 57.91 / 78.02 | 270.37 / 354.98 / 408.16 | 259.07 / 282.00 |
| R18 CUDA FP16* | 0.67 | 86.65 | 115.41 | 66.09 | 21.32 / 32.99 / 81.20 | 255.40 / 346.72 / 414.18 | **144.40 / 158.00** |
| R50 CPU FP32 | 0.65 | 787.84 | 12.69 | 8.87 | 2288.82 / 2469.26 / 2547.18 | 2502.03 / 2708.59 / 2856.46 | N/A |
| R50 CUDA FP32 | 1.24 | 101.15 | 98.86 | 69.09 | 78.21 / 82.07 / 86.13 | 308.10 / 373.75 / 455.63 | 434.60 / 532.00 |
| R50 CUDA FP16* | 1.07 | 99.51 | 100.49 | 70.29 | 75.86 / 81.38 / 84.34 | 303.14 / 373.64 / 429.69 | **231.83 / 310.00** |

#### Paired Per-Batch Mean Stage Breakdown (Consistent Denominator: `end_to_end_mean_ms`)

All percentages below divide **matched per-batch means** by `end_to_end_mean_ms` (never mixing medians with means).

| Config | Mean Load (ms) | Mean Prep (ms) | Mean H2D (ms) | Mean Model (ms) | Mean D2H (ms) | Mean E2E (ms) | `(Load + Prep) / E2E` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R18 CPU FP32 | 101.20 | 138.79 | 0.00 | 718.55 | 0.00 | 958.54 | 25.0% |
| R18 CUDA FP32 | 93.18 | 141.87 | 3.40 | 38.69 | 0.47 | 278.01 | **84.5%** |
| R18 CUDA FP16* | 95.23 | 139.76 | 3.03 | 24.10 | 0.60 | 264.16 | **89.0%** |
| R50 CPU FP32 | 93.61 | 127.66 | 0.00 | 2284.04 | 0.00 | 2505.32 | 8.8% |
| R50 CUDA FP32 | 90.13 | 140.82 | 3.08 | 77.03 | 0.44 | 311.91 | **74.0%** |
| R50 CUDA FP16* | 87.32 | 140.66 | 3.07 | 73.46 | 0.70 | 305.98 | **74.5%** |

#### Speedup Breakdown: Model-Only vs. Complete Pipeline Throughput vs. End-to-End P50

| Candidate vs. CPU FP32 | Model-Only P50 Speedup | Model-Only Mean Speedup | Pipeline Throughput Speedup (`img/s`) | End-to-End P50 Speedup |
| --- | ---: | ---: | ---: | ---: |
| R18 CUDA FP32 | 18.83× | 18.57× | **3.34×** | 3.48× |
| R18 CUDA FP16* | 33.24× | 29.81× | **3.51×** | 3.69× |
| R50 CUDA FP32 | 29.26× | 29.65× | **7.79×** | 8.12× |
| R50 CUDA FP16* | 30.17× | 31.09× | **7.92×** | 8.25× |

*Takeaway:* Disk loading plus CPU PIL preprocessing dominate CUDA mean batch time most strongly on ResNet-18 (`84.5%` FP32, `89.0%` FP16); on ResNet-50 they account for `74.0%` (FP32) and `74.5%` (FP16), while GPU forward execution accounts for roughly one quarter of mean batch time.

## 3. InferGrid Runtime & Authenticated HTTP Parity (`50` Real ImageNetV2 Images, ResNet-18 CUDA FP32, BS=1)

*Note: Authenticated API latencies below are **separate single-request (BS=1) API measurements** and must not be compared directly to the BS=32 offline pipeline throughput above.*

| Execution Tier | Top-1 | Agreement vs CPU Ref | Mean / Max Abs Logit Err | Cosine Similarity | P50 / P95 Latency (ms/req) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct PyTorch CPU FP32 | 64.00% | ref | 0 / 0 | 1.000000 | 25.10 / 27.01 |
| Isolated Worker (`RuntimeManager`, CUDA FP32) | 64.00% | **100.00%** | `1.95e-6` / `1.91e-5` | `0.99999999999957` | **9.42 / 14.56** |
| Authenticated HTTP API (`/api/v1/inference/{id}`) | 64.00% | **100.00%** | `1.95e-6` / `1.91e-5` | `0.99999999999957` | 196.34 / 221.81 |

- **Zero duplicate normalization verified** (`normalize_input=False` on `ModelSpec`).
- **Observed HTTP overhead:** The authenticated HTTP API adds **`186.92 ms` total observed P50 overhead** relative to isolated worker IPC (`196.34 ms` vs. `9.42 ms`). Individual components (authentication, Redis rate limiting, routing/DB lookup, Pydantic validation, and JSON serialization of `150,528` floats) have **not yet been separately profiled**.
- **Checkpoint compatibility finding:** Torchvision's legacy `resnet18-f37072fd.pth` omits the 20 BatchNorm `num_batches_tracked` buffers that InferGrid's strict state-dict loader enforces; canonical PyTorch 2.15 `state_dict()` export was used for parity without loosening production loader checks.

## 4. Curated Charts

All 14 charts (PNG + SVG, 28 files, `1.7 MB` total) live under [`docs/benchmarks/charts/phase-06-5/`](./charts/phase-06-5/):
`01_top1_accuracy`, `02_top5_accuracy`, `03_macro_f1`, `04_prediction_agreement`, `05_accuracy_degradation_pp`, `06_throughput_vs_accuracy`, `07_latency_vs_accuracy`, `08_vram_vs_accuracy`, `09_confidence_distribution`, `10_reliability_diagram`, `11_top_confusions`, `12_per_class_distribution`, `13_correct_predictions_per_sec`, `14_backend_summary`.
