# Phase 9 Benchmark & Validation Results — ONNX Runtime vs PyTorch

- **Hardware:** NVIDIA GeForce RTX 4060 Laptop GPU (`8188 MiB`), AMD Ryzen 7 7435HS, 24 GB RAM (WSL2 Ubuntu)
- **Software:** PyTorch `2.15.0+cu132`, CUDA `13.2`, cuDNN `9.26.0`, Driver `617.80`, ONNX `1.24.0`, ONNX Runtime `1.32.0`, `nvidia-curand 10.4.5.76`
- **Precision policy:** Strict IEEE FP32 (`allow_tf32=False`, ORT `use_tf32=0`)
- **Raw data (gitignored):** `benchmarks/results/phase-09/phase9_onnx.json`, `benchmarks/results/phase-09/phase9_imagenetv2_summary.json`
- **Scripts:** [export_phase9_onnx.py](../../scripts/export_phase9_onnx.py), [bench_phase9_onnx.py](../../scripts/bench_phase9_onnx.py), [eval_phase9_imagenetv2.py](../../scripts/eval_phase9_imagenetv2.py), [plot_phase9_onnx.py](../../scripts/plot_phase9_onnx.py)
- **Charts:** [docs/benchmarks/charts/phase-09/](charts/phase-09/) (12 PNG + SVG pairs)

## 1. Execution-Provider Verification (ORT Profiler)

| Model | Active Providers | `CUDAExecutionProvider` Nodes | CPU Fallback Nodes |
|---|---|---|---|
| ResNet-18 | `['CUDAExecutionProvider', 'CPUExecutionProvider']` | **`147 / 147`** | `0` |
| ResNet-50 | `['CUDAExecutionProvider', 'CPUExecutionProvider']` | **`366 / 366`** | `0` |

## 2. Numerical Parity vs PyTorch CPU FP32 (`allow_tf32=False`)

*Important Ada Lovelace finding:* ORT defaults `use_tf32=1`, which inflated `resnet18 ort_cuda bs=4` `maxAbs` to **`4.233e-03`** (`comb_v1=False`). Explicitly setting `use_tf32=0` dropped errors **~1,000×** to **`4.888e-06`** (`comb_v1=True`).

| Arch | Backend | BS=1 `maxAbs` | BS=2 `maxAbs` | BS=4 `maxAbs` | BS=8 `maxAbs` | BS=16 `maxAbs` | BS=32 `maxAbs` |
|---|---|---:|---:|---:|---:|---:|---:|
| resnet18 | pytorch_cuda | `3.10e-06` (PASS) | `5.25e-06` (PASS) | `5.42e-06` (PASS) | `5.48e-06` (PASS) | `5.48e-06` (PASS) | `8.58e-06` (PASS) |
| resnet18 | ort_cpu | `4.29e-06` (PASS) | `4.29e-06` (PASS) | `4.77e-06` (PASS) | `5.48e-06` (PASS) | `5.72e-06` (PASS) | `6.68e-06` (PASS) |
| resnet18 | ort_cuda | `3.82e-06` (PASS) | `4.89e-06` (PASS) | `4.89e-06` (PASS) | `6.44e-06` (PASS) | `6.44e-06` (PASS) | `7.87e-06` (PASS) |
| resnet50 | pytorch_cuda | `3.22e-06` (PASS) | `3.34e-06` (PASS) | `3.22e-06` (PASS) | `3.28e-06` (PASS) | `4.29e-06` (PASS) | `4.47e-06` (PASS) |
| resnet50 | ort_cpu | `2.27e-06` (PASS) | `2.27e-06` (PASS) | `2.86e-06` (PASS) | `3.10e-06` (PASS) | `3.34e-06` (PASS) | `3.46e-06` (PASS) |
| resnet50 | ort_cuda | `2.59e-04` (FAIL)* | `2.69e-04` (FAIL)* | `3.93e-06` (PASS) | `3.93e-06` (PASS) | `4.05e-06` (PASS) | `3.82e-06` (PASS) |

*\*`resnet50 ort_cuda bs=1, 2` emitted `[cudnn_frontend] Error: No execution plans support the graph.`; Top-1 and Top-5 agreement remained `1.000`, while `combined_v1` (`atol=1e-5, rtol=1.3e-6`) honestly marked both `FAIL`.*

## 3. Graph Optimization Ablation (`bs=8`)

| Arch | Device | `disabled` P50 (img/s) | `basic` P50 (img/s) | `extended` P50 (img/s) | `all` P50 (img/s) |
|---|---|---:|---:|---:|---:|
| resnet18 | cpu | 202.03 ms (39.6) | 140.84 ms (56.8) | 180.31 ms (44.4) | **64.59 ms (123.9)** |
| resnet18 | cuda | 7.10 ms (1126.6) | 5.48 ms (1459.4) | 5.33 ms (1500.5) | **5.29 ms (1512.1)** |
| resnet50 | cpu | 547.43 ms (14.6) | 414.50 ms (19.3) | 335.26 ms (23.9) | **158.92 ms (50.3)** |
| resnet50 | cuda | 15.27 ms (524.0) | 14.98 ms (534.1) | **14.92 ms (536.3)** | 14.98 ms (534.0) |

## 4. Performance Matrix (`5` Alternating Paired Reps, FP32)

| Arch | BS | PT CPU P50 (img/s) | ORT CPU P50 (img/s) | PT CUDA P50 (img/s) | ORT CUDA P50 (img/s) | ORT IOBind P50 (E2E img/s) |
|---|---:|---:|---:|---:|---:|---:|
| resnet18 | 1 | 28.68 ms (34.4) | **14.16 ms (69.3)** | 5.51 ms (161.2) | **2.57 ms (359.7)** | 2.66 ms (326.6) |
| resnet18 | 4 | 79.09 ms (50.2) | **33.79 ms (116.7)** | 5.31 ms (614.9) | **4.01 ms (925.8)** | 3.31 ms (977.9) |
| resnet18 | 8 | 146.59 ms (54.2) | **57.15 ms (138.1)** | 6.34 ms (978.5) | **5.29 ms (1350.9)** | 4.69 ms (1290.7) |
| resnet18 | 32 | — | — | 19.07 ms (1301.6) | 21.28 ms (1397.9) | **18.38 ms (1382.6)** |
| resnet50 | 1 | 66.91 ms (14.9) | **20.17 ms (48.8)** | 12.45 ms (75.5) | **5.11 ms (190.1)** | 6.10 ms (151.7) |
| resnet50 | 4 | 204.09 ms (19.6) | **75.47 ms (52.7)** | 12.87 ms (285.1) | **8.18 ms (470.3)** | 7.80 ms (457.5) |
| resnet50 | 8 | 388.08 ms (20.6) | **164.77 ms (48.3)** | 15.32 ms (459.8) | 14.96 ms (507.7) | **14.12 ms (498.1)** |
| resnet50 | 16 | 983.48 ms (16.2) | **351.54 ms (45.3)** | 30.92 ms (458.9) | 31.98 ms (478.8) | **30.15 ms (476.6)** |
| resnet50 | 32 | 2196.90 ms (14.6) | **739.83 ms (43.1)** | 63.65 ms (460.4) | 64.65 ms (481.3) | **61.69 ms (479.1)** |

*Honest trade-offs:* ORT session initialization is slower than PyTorch load (`R18`: `289–325 vs 168–242 ms`; `R50`: `631–761 vs 361–514 ms`), and device-wide NVML VRAM is higher at `bs=32` (`R50`: `2,730 MiB` vs PyTorch `2,338 MiB`). I/O binding trims pure device exec (`64.65 → 61.69 ms` on `R50 bs=32`) while E2E matches standard (`66.80 vs 66.49 ms`) due to per-call `H2D (2.84 ms)` + `D2H (0.30 ms)`.

## 5. Worker IPC & Dynamic Batching (`c=16`, `N=256`, CUDA FP32)

| Arch | Config | Throughput (rps) | P50 (ms) | P99 (ms) | Mean BS | Errors |
|---|---|---:|---:|---:|---:|---:|
| resnet18 | PyTorch Single | 138.69 | 113.75 | 136.51 | 1.00 | 0 |
| resnet18 | ORT Single | **301.39 (`2.17×`)** | **51.88** | **65.13** | 1.00 | 0 |
| resnet18 | PyTorch Batched | 393.85 | 31.09 | 125.81 | 11.00 | 0 |
| resnet18 | ORT Batched | **404.72 (`+2.8%`)** | **29.02** | **124.58** | 11.00 | 0 |
| resnet50 | PyTorch Single | 66.71 | 239.66 | 283.28 | 1.00 | 0 |
| resnet50 | ORT Single | **158.02 (`2.37×`)** | **95.69** | **134.38** | 1.00 | 0 |
| resnet50 | PyTorch Batched | **257.84** | 50.30 | **171.76** | 11.00 | 0 |
| resnet50 | ORT Batched | 234.95 (`-8.9%`) | **47.15** | 269.00 | 11.00 | 0 |

## 6. Real-World Accuracy — ImageNetV2 MatchedFrequency (`10,000` Images)

| Run | Arch | Backend | Device | Top-1 | Top-5 | Macro-F1 | NLL | ECE | Brier |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| Historical | resnet18 | PyTorch | CPU | `0.5728` | `0.7989` | `0.5681` | `1.9249` | `0.0665` | `0.5615` |
| Historical | resnet18 | PyTorch | CUDA | `0.5728` | `0.7989` | `0.5681` | `1.9249` | `0.0665` | `0.5615` |
| Phase 9 | resnet18 | ORT | CPU | **`0.5728`** | **`0.7989`** | **`0.5681`** | **`1.9249`** | **`0.0665`** | **`0.5615`** |
| Phase 9 | resnet18 | ORT | CUDA | **`0.5728`** | **`0.7989`** | **`0.5681`** | **`1.9249`** | **`0.0665`** | **`0.5615`** |
| Historical | resnet50 | PyTorch | CPU | `0.6989` | `0.8886` | `0.6952` | `1.8742` | `0.3468` | `0.5675` |
| Historical | resnet50 | PyTorch | CUDA | `0.6989` | `0.8886` | `0.6952` | `1.8742` | `0.3468` | `0.5675` |
| Phase 9 | resnet50 | ORT | CPU | **`0.6989`** | **`0.8886`** | **`0.6952`** | **`1.8742`** | **`0.3468`** | **`0.5675`** |
| Phase 9 | resnet50 | ORT | CUDA | **`0.6989`** | **`0.8886`** | **`0.6952`** | **`1.8742`** | **`0.3468`** | **`0.5675`** |

Zero Top-1, Top-5, F1, NLL, ECE, or Brier degradation across all `40,000` newly evaluated ONNX Runtime FP32 predictions.
