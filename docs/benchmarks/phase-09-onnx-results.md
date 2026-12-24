# Phase 9 Benchmark & Validation Results — ONNX Runtime vs PyTorch

- **Hardware:** NVIDIA GeForce RTX 4060 Laptop GPU (`8188 MiB`), AMD Ryzen 7 7435HS, 24 GB RAM (WSL2 Ubuntu)
- **Software:** PyTorch `2.15.0+cu132`, CUDA `13.2`, cuDNN `9.26.0`, Driver `617.80`, ONNX `1.24.0`, ONNX Runtime `1.32.0`, `nvidia-curand 10.4.5.76`
- **Precision policy:** Strict IEEE FP32 (`allow_tf32=False`, ORT `use_tf32=0`)
- **Raw data (gitignored):** `benchmarks/results/phase-09/phase9_onnx.json`, `benchmarks/results/phase-09/phase9_imagenetv2_summary.json`
- **Scripts:** [export_phase9_onnx.py](../../scripts/export_phase9_onnx.py), [bench_phase9_onnx.py](../../scripts/bench_phase9_onnx.py), [eval_phase9_imagenetv2.py](../../scripts/eval_phase9_imagenetv2.py), [plot_phase9_onnx.py](../../scripts/plot_phase9_onnx.py)
- **Charts:** [docs/benchmarks/charts/phase-09/](charts/phase-09/) (16 PNG + SVG pairs: 01–12 Phase 9 + 13–16 Phase 9.1)

## 1. Execution-Provider Verification (ORT Profiler)

| Model | Active Providers | `CUDAExecutionProvider` Nodes | CPU Fallback Nodes | Status |
|---|---|---|---|---|
| ResNet-18 | `['CUDAExecutionProvider', 'CPUExecutionProvider']` | **`147 / 147`** | `0` | Production-eligible |
| ResNet-50 | `['CUDAExecutionProvider', 'CPUExecutionProvider']` | **`366 / 366`** | `0` | BS=1,2 diagnostic-only under `EXHAUSTIVE` |

## 2. Numerical Parity vs PyTorch CPU FP32 (`allow_tf32=False`)

*Important Ada Lovelace finding:* ORT defaults `use_tf32=1`, which inflated `resnet18 ort_cuda bs=4` `maxAbs` to **`4.233e-03`** (`comb_v1=False`). Explicitly setting `use_tf32=0` dropped errors **~1,000×** to **`4.888e-06`** (`comb_v1=True`).

| Arch | Backend | BS=1 `maxAbs` | BS=2 `maxAbs` | BS=4 `maxAbs` | BS=8 `maxAbs` | BS=16 `maxAbs` | BS=32 `maxAbs` |
|---|---|---:|---:|---:|---:|---:|---:|
| resnet18 | pytorch_cuda | `3.10e-06` (PASS) | `5.25e-06` (PASS) | `5.42e-06` (PASS) | `5.48e-06` (PASS) | `5.48e-06` (PASS) | `8.58e-06` (PASS) |
| resnet18 | ort_cpu | `4.29e-06` (PASS) | `4.29e-06` (PASS) | `4.77e-06` (PASS) | `5.48e-06` (PASS) | `5.72e-06` (PASS) | `6.68e-06` (PASS) |
| resnet18 | ort_cuda (`EXHAUSTIVE`) | `3.82e-06` (PASS) | `4.89e-06` (PASS) | `4.89e-06` (PASS) | `6.44e-06` (PASS) | `6.44e-06` (PASS) | `7.87e-06` (PASS) |
| resnet50 | pytorch_cuda | `3.22e-06` (PASS) | `3.34e-06` (PASS) | `3.22e-06` (PASS) | `3.28e-06` (PASS) | `4.29e-06` (PASS) | `4.47e-06` (PASS) |
| resnet50 | ort_cpu | `2.27e-06` (PASS) | `2.27e-06` (PASS) | `2.86e-06` (PASS) | `3.10e-06` (PASS) | `3.34e-06` (PASS) | `3.46e-06` (PASS) |
| resnet50 | ort_cuda (`EXHAUSTIVE`) | `2.59e-04` (**FAIL**)* | `2.69e-04` (**FAIL**)* | `3.93e-06` (PASS) | `3.93e-06` (PASS) | `4.05e-06` (PASS) | `3.82e-06` (PASS) |
| resnet50 | ort_cuda (`DEFAULT`)† | `2.74e-06` (PASS) | `2.86e-06` (PASS) | `3.34e-06` (PASS) | `3.34e-06` (PASS) | `3.82e-06` (PASS) | `3.82e-06` (PASS) |

*\*Diagnostic-only (`combined_v1` `atol=1e-5, rtol=1.3e-6` preserved unchanged; `831/1000` failing at BS=1, `1659/2000` failing at BS=2, Top-1/Top-5 agreement `1.000`). **Phase 9.1 controlled ablation:** caused specifically by cuDNN 9.26 frontend plan selection under `EXHAUSTIVE` and `HEURISTIC` with `use_tf32=0` at `bs=1, 2` (`bs=3..32` all pass with `0` errors). Independent of graph optimization level, `cudnn_conv_use_max_workspace`, I/O binding, `do_copy_in_default_stream`, and `use_deterministic_compute`. Deterministic across 3 fresh sessions (`max_inter_session_diff=0.000e+00`).*

*†`cudnn_conv_algo_search="DEFAULT"` eliminates both cuDNN frontend errors and passes `combined_v1` on all `bs=1..32` (`0` failing elements, `0.000e+00` inter-session diff), at the cost of ORT Conv fallback kernels (`+9%` to `+64%` higher latency: `bs=1` `10.02 vs 6.10 ms`, `bs=2` `10.41 vs 7.07 ms`, `bs=4` `12.62 vs 10.54 ms`, `bs=8` `20.54 vs 18.83 ms`, `bs=16` `39.34 vs 31.70 ms`, `bs=32` `77.55 vs 63.96 ms`). `EXHAUSTIVE` remains the default with strict fail-closed `STANDARD` rejection on `bs=1, 2`.*

## 3. Graph Optimization Ablation (`bs=8`)

| Arch | Device | `disabled` P50 (img/s) | `basic` P50 (img/s) | `extended` P50 (img/s) | `all` P50 (img/s) |
|---|---|---:|---:|---:|---:|
| resnet18 | cpu | 202.03 ms (39.6) | 140.84 ms (56.8) | 180.31 ms (44.4) | **64.59 ms (123.9)** |
| resnet18 | cuda | 7.10 ms (1126.6) | 5.48 ms (1459.4) | 5.33 ms (1500.5) | **5.29 ms (1512.1)** |
| resnet50 | cpu | 547.43 ms (14.6) | 414.50 ms (19.3) | 335.26 ms (23.9) | **158.92 ms (50.3)** |
| resnet50 | cuda | 15.27 ms (524.0) | 14.98 ms (534.1) | **14.92 ms (536.3)** | 14.98 ms (534.0) |

## 4. Performance Matrix (`5` Alternating Paired Reps, FP32, Experimental/Model-Only)

| Arch | BS | PT CPU P50 (img/s) | ORT CPU P50 (img/s) | PT CUDA P50 (img/s) | ORT CUDA P50 (img/s) | ORT IOBind P50 (E2E img/s) |
|---|---:|---:|---:|---:|---:|---:|
| resnet18 | 1 | 28.68 ms (34.4) | **14.16 ms (69.3)** | 5.51 ms (161.2) | **2.57 ms (359.7)** | 2.66 ms (326.6) |
| resnet18 | 4 | 79.09 ms (50.2) | **33.79 ms (116.7)** | 5.31 ms (614.9) | **4.01 ms (925.8)** | 3.31 ms (977.9) |
| resnet18 | 8 | 146.59 ms (54.2) | **57.15 ms (138.1)** | 6.34 ms (978.5) | **5.29 ms (1350.9)** | 4.69 ms (1290.7) |
| resnet18 | 32 | — | — | 19.07 ms (1301.6) | 21.28 ms (1397.9) | **18.38 ms (1382.6)** |
| resnet50 | 1* | 66.91 ms (14.9) | **20.17 ms (48.8)** | 12.45 ms (75.5) | **5.11 ms (190.1)** | 6.10 ms (151.7) |
| resnet50 | 4 | 204.09 ms (19.6) | **75.47 ms (52.7)** | 12.87 ms (285.1) | **8.18 ms (470.3)** | 7.80 ms (457.5) |
| resnet50 | 8 | 388.08 ms (20.6) | **164.77 ms (48.3)** | 15.32 ms (459.8) | 14.96 ms (507.7) | **14.12 ms (498.1)** |
| resnet50 | 16 | 983.48 ms (16.2) | **351.54 ms (45.3)** | 30.92 ms (458.9) | 31.98 ms (478.8) | **30.15 ms (476.6)** |
| resnet50 | 32 | 2196.90 ms (14.6) | **739.83 ms (43.1)** | 63.65 ms (460.4) | 64.65 ms (481.3) | **61.69 ms (479.1)** |

*\*`resnet50 ort_cuda bs=1` is diagnostic-only under `EXHAUSTIVE` and excluded from `STANDARD` production claims. Missing CPU `resnet18 bs=32` cell in Phase 9 table was not collected in that run (unavailable).*

*Honest trade-offs:* ORT session initialization is slower than PyTorch load (`R18`: `289–325 vs 168–242 ms`; `R50`: `631–761 vs 361–514 ms`).

## 5. Worker IPC & Dynamic Batching — Phase 9 vs Phase 9.1 Re-Validation

### Phase 9 Single-Shot Run (`c=16`, `N=256`, CUDA FP32, `mean BS=11.00`)

| Arch | Config | Throughput (rps) | P50 (ms) | P99 (ms) | Mean BS | Errors |
|---|---|---:|---:|---:|---:|---:|
| resnet18 | PyTorch Single | 138.69 | 113.75 | 136.51 | 1.00 | 0 |
| resnet18 | ORT Single | **301.39 (`2.17×`)** | **51.88** | **65.13** | 1.00 | 0 |
| resnet18 | PyTorch Batched | 393.85 | 31.09 | 125.81 | 11.00 | 0 |
| resnet18 | ORT Batched | **404.72 (`+2.8%`)** | **29.02** | **124.58** | 11.00 | 0 |
| resnet50 | PyTorch Single | 66.71 | 239.66 | 283.28 | 1.00 | 0 |
| resnet50 | ORT Single | **158.02 (`2.37×`)** | **95.69** | **134.38** | 1.00 | 0 |
| resnet50 | PyTorch Batched | **257.84** | 50.30 | **171.76** | 11.00 | 0 |
| resnet50 | ORT Batched | 234.95 (`-8.9%`)* | **47.15** | 269.00 | 11.00 | 0 |

### Phase 9.1 `5×` Alternating Paired Re-Validation (`c=16`, `N=256`, `mean BS=16.00`)

The Phase 9 `-8.9%` ResNet-50 dynamic batching regression was **refuted** on matched warmed `mean BS=16.00` workloads — ORT CUDA beat PyTorch CUDA across all 5 alternating repetitions on both ResNet-50 and ResNet-18 control:

| Arch | Mode | RPS (mean ± std) | [Min, Max] | Q P50 | InPrep | H2D | Exec | D2H | Worker | IPC+Host |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| resnet50 | PyTorch CUDA | `315.19 ± 6.30` | `[305.72, 321.79]` | 0.61 ms | 1.21 ms | 2.13 ms | 31.57 ms | 0.39 ms | 35.69 ms | 12.74 ms |
| resnet50 | **ORT CUDA Std** | **`329.80 ± 4.07` (`+4.6%`)** | `[325.15, 335.61]` | 0.56 ms | 1.16 ms | —* | 32.30 ms* | —* | **33.56 ms** | 12.74 ms |
| resnet50 | **ORT CUDA I/O Bind** | **`329.31 ± 2.78` (`+4.5%`)** | `[324.79, 331.30]` | 0.54 ms | 1.14 ms | 2.13 ms | **30.31 ms** | 0.30 ms | 34.01 ms | 12.21 ms |
| resnet18 | PyTorch CUDA | `550.70 ± 20.54` | `[515.40, 567.71]` | 0.59 ms | 1.22 ms | 2.18 ms | 10.58 ms | 0.24 ms | 14.58 ms | 12.24 ms |
| resnet18 | **ORT CUDA Std** | **`567.82 ± 20.44` (`+3.1%`)** | `[532.74, 586.00]` | 0.52 ms | 1.19 ms | —* | 12.51 ms* | —* | **13.79 ms** | 12.37 ms |
| resnet18 | **ORT CUDA I/O Bind** | **`560.98 ± 5.71` (`+1.9%`)** | `[552.81, 567.91]` | 0.52 ms | 1.16 ms | 2.11 ms | 10.59 ms | 0.25 ms | 14.23 ms | 12.32 ms |

*\*ORT standard `session.run()` fuses H2D and D2H internally inside `model_exec_ms`; individual transfer legs are reported as `0.00` (not separately instrumented).*

## 6. Authenticated Binary HTTP Benchmarks (Phase 9.1, Live PG16 + Redis7)

Endpoint: `POST /api/v1/inference/{model_id}/binary` (`Accept: application/octet-stream`), JWT auth, RBAC, persistent deployment routing, isolated benchmark-only rate limits (`login=500/min`, `api=50k/min`, `inference=500k/min`; **production defaults unchanged**). `3` alternating paired trials per concurrency, `0` errors / `0` rejections across all `63` trials.

- **Live `STANDARD` eligibility enforcement:** `resnet50` ORT CUDA `EXHAUSTIVE` deployment with `validation_batch_size=1` failed with `precision_not_validated`; a `BS=4`-validated deployment returned **`HTTP 409`** for `BS=1` binary requests and **`HTTP 200`** (`X-Backend: onnxruntime`) for `BS=4`. Accordingly, `resnet50` ORT CUDA `EXHAUSTIVE` is **excluded** from `STANDARD` BS=1 HTTP throughput claims.

| Concurrency | R18 PyTorch RPS (P50 / P99) | R18 ORT RPS (P50 / P99) | R50 PyTorch RPS (P50 / P99) | Max DB Pool Acquire P95 | Mean BS |
|---:|---:|---:|---:|---:|---:|
| 1 | `21.64 ± 1.25` (44.5 / 61.2 ms) | `21.13 ± 1.45` (46.5 / 62.0 ms) | `16.72 ± 0.36` (58.0 / 77.6 ms) | `0.014 ms` | 1.00 |
| 2 | `35.66 ± 0.57` (54.1 / 70.3 ms) | `34.21 ± 3.72` (56.5 / 81.4 ms) | `28.49 ± 1.36` (67.8 / 100.0 ms) | `0.015 ms` | 1.48–1.69 |
| 4 | `46.03 ± 7.51` (84.8 / 113.9 ms) | `46.55 ± 3.53` (80.0 / 114.3 ms) | `41.79 ± 3.59` (92.5 / 121.6 ms) | `0.016 ms` | 1.27–1.38 |
| 8 | `45.16 ± 3.55` (162.7 / 244.8 ms) | `46.45 ± 2.35` (157.1 / 241.3 ms) | `39.85 ± 6.97` (169.5 / 341.1 ms) | **`24.29 ms`** | 1.25–1.38 |
| 16 | `49.10 ± 0.78` (293.1 / 477.3 ms) | `47.83 ± 4.17` (310.6 / 467.9 ms) | `44.61 ± 0.43` (317.0 / 562.6 ms) | **`47.25 ms`** | 1.28–1.37 |
| 32 | `49.23 ± 5.71` (617.5 / 904.0 ms) | `51.32 ± 2.06` (560.0 / 910.1 ms) | `49.31 ± 4.53` (587.3 / 949.8 ms) | **`110.77 ms`** | 1.52–1.56 |
| 64 | `51.14 ± 3.86` (993.0 / 2257.8 ms) | `55.05 ± 0.98` (976.8 / 2139.4 ms) | `51.07 ± 1.79` (1006.8 / 2188.3 ms) | **`762.52 ms`** | 1.59–1.62 |

**Bottleneck finding:** All three deployed models converge to the **same `~50–55 rps` HTTP ceiling** starting at `c=8` — **~10× below runtime throughput (`551–568 rps` R18, `315–330 rps` R50)** — as SQLAlchemy's default pool (`pool_size=5, max_overflow=10`) saturates (`db_pool_acquire_p95`: `0.016 ms → 762.5 ms`), starving the `2.0 ms` dynamic batch window (`mean BS = 1.25–1.62`).

## 7. GPU Memory Lifecycle & VRAM Ablation (Phase 9.1)

Isolated subprocess `ResNet-50 BS=32` NVML delta above identical `1717.68 MiB` baseline:

| Configuration | After `BS=32` (MiB) | Delta (MiB) | Residual After `del sess; gc.collect()` |
|---|---:|---:|---:|
| PyTorch CUDA FP32 (`alloc=116.23, res=532.0, peak=434.6`) | `2366.30` | `+648.62` | — |
| ORT `EXHAUSTIVE`/`HEURISTIC`/`DEFAULT`, `enable_mem_pattern=1`, `maxws=0/1` | `2652.30` | **`+934.62`** | `+96.62 MiB` |
| **ORT `EXHAUSTIVE`, `enable_mem_pattern=0`, `maxws=0`** | **`2308.30`** | **`+590.62` (`-58 MiB` vs PT)** | `+96.62 MiB` |
| ORT `EXHAUSTIVE`, `enable_mem_pattern=1`, `kNextPowerOfTwo` | `2854.30` | `+1136.62` | `+96.62 MiB` |

**Root cause confirmed:** ORT's `enable_mem_pattern=1` static arena planning explains **`+344 MiB`** of the `ResNet-50 BS=32` gap (not conv algo search or `cudnn_conv_use_max_workspace`, both `0 MiB` delta).

- **20-cycle `resnet18` ORT CUDA lifecycle:** `base=1808.38 MiB`, `after_load=[1950.38, 1983.09] MiB`, `after_unload=[1812.38, 1845.09] MiB` (`c1=1812.38`, `c20=1843.72`; previous run `c1=1830.75 → c20=1806.34`, `-24.41 MiB`), worker RSS `[1317.6, 1398.8] MiB` — ~138 MiB reclaimed per unload with host-desktop NVML noise within ±15–30 MiB.
- **5-cycle `resnet50` ORT CUDA lifecycle:** `after_unload=[1813.97, 1842.16] MiB` (`c1=1842.16 → c5=1813.97`, `-28.19 MiB`).
- **Coexistence (`PyTorch + ORT` in one worker):** `pt_gpu_alloc_mib=44.69`, `ort_gpu_alloc_mib=None`, `ort_gpu_reserved_mib=None`, `co_resident_vram_mib=2067.97`, `top1_agree=True`, `max_abs_diff=3.099e-06`.
- **Worker crash recovery:** `SIGKILL` PID `67652` → restarted PID `68133` (`worker_restarts=1`), reloaded ORT CUDA, `max_abs_diff_vs_pre_crash=0.0`.
- **Conservative fallback estimates (`resnet50 fp32`, `97.42 MiB` ONNX):** `BS=1`: `1024.0 MiB`, `BS=32`: `3563.52 MiB`.

## 8. Real-World Accuracy — ImageNetV2 MatchedFrequency (`10,000` Images)

All 4 runs verified `status=completed`, `10,000` unique `sample_id`s, `resume_count=0`, `manifest.json` & `preprocessing.json` exact match with Phase 6.5 PyTorch baselines, `100.00%` paired Top-1 & Top-5 agreement (`0` changed predictions), stratified bootstrap 95% CI `[0.0, 0.0]` (`1,000` iters, seed `42`), exact binomial McNemar `b=0, c=0, p=1.0`.

| Run | Arch | Backend | Device | Top-1 (95% Wilson CI) | Top-5 | Macro-F1 | NLL | ECE | Brier | Measured Logit Diff vs CPU Ref* |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Historical | resnet18 | PyTorch | CPU | `0.5728` [0.5631, 0.5825] | `0.7989` | `0.5681` | `1.9249` | `0.0665` | `0.5615` | ref |
| Historical | resnet18 | PyTorch | CUDA | `0.5728` [0.5631, 0.5825] | `0.7989` | `0.5681` | `1.9249` | `0.0665` | `0.5615` | `mean=2.44e-06` |
| Phase 9 | resnet18 | ORT | CPU | **`0.5728`** [0.5631, 0.5825] | **`0.7989`** | **`0.5681`** | **`1.9249`** | **`0.0665`** | **`0.5615`** | `mean=1.79e-06, max=3.24e-05` |
| Phase 9 | resnet18 | ORT | CUDA | **`0.5728`** [0.5631, 0.5825] | **`0.7989`** | **`0.5681`** | **`1.9249`** | **`0.0665`** | **`0.5615`** | *unavailable (no ref `logits.npz`)* |
| Historical | resnet50 | PyTorch | CPU | `0.6989` [0.6898, 0.7078] | `0.8886` | `0.6952` | `1.8742` | `0.3468` | `0.5675` | ref |
| Historical | resnet50 | PyTorch | CUDA | `0.6989` [0.6898, 0.7078] | `0.8886` | `0.6952` | `1.8742` | `0.3468` | `0.5675` | `mean=6.44e-07` |
| Phase 9 | resnet50 | ORT | CPU | **`0.6989`** [0.6898, 0.7078] | **`0.8886`** | **`0.6952`** | **`1.8742`** | **`0.3468`** | **`0.5675`** | `mean=6.42e-07, max=5.97e-05` |
| Phase 9 | resnet50 | ORT | CUDA | **`0.6989`** [0.6898, 0.7078] | **`0.8886`** | **`0.6952`** | **`1.8742`** | **`0.3468`** | **`0.5675`** | *unavailable (no ref `logits.npz`)* |

*\*Caveat identified in Phase 9.1 audit: `r{18,50}_ort_cuda_fp32_full/comparison.json` passed `reference_run_dir=r{18,50}_cuda_fp32_full`, which lack `logits.npz` on disk, so their stored `mean_abs_logit_error: 0.0` / `max_abs_logit_error: 0.0` are default placeholders — NOT measured zero logit deltas. Prediction-level agreement (`1.0000`, `0` changed predictions) and calibration metrics are fully computed from all `10,000` recorded predictions.*
