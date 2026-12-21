# InferGrid Benchmark Report — `20261221T223521Z_standard_dd5378`

- **Timestamp (UTC):** 2026-12-21T22:35:26.235969+00:00
- **Completed:** True (Interrupted: False)
- **Profile:** `standard` (warmup=10, iterations=50, repetitions=3)
- **TF32 Allowed:** `False`
- **CPU Threads:** `8` (interop=16)
- **Seed / Input Shape:** `42` / `[3, 224, 224]`
- **GPU:** `NVIDIA GeForce RTX 4060 Laptop GPU` (CC `8.9`, driver `617.80`)
- **Stack:** Python `3.12.16`, PyTorch `2.15.0+cu132`, CUDA `13.2`, cuDNN `92600`, NumPy `2.5.5`
- **OS / Kernel:** `Ubuntu 26.04.1 LTS` / `6.18.58.1-microsoft-standard-WSL2` (WSL=True)

## Summary Results (Sequential Throughput)

| Model | Mode | BS | Device | Prec | Status | Median (ms) | P95 (ms) | P99 (ms) | Std (ms) | Tput (img/s) | Peak Alloc (MiB) | Peak Res (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| resnet50 | model_only | 16 | cpu | fp32 | completed | 1045.906 | 1067.420 | 1107.716 | 15.981 | 15.3 | N/A | N/A |
| resnet50 | model_only | 16 | cuda | fp32 | completed | 30.477 | 31.689 | 32.711 | 0.490 | 523.0 | 269.2 | 340.0 |
| resnet50 | model_only | 16 | cuda | fp16 | completed | 13.638 | 20.519 | 29.419 | 3.121 | 1071.8 | 140.0 | 260.0 |
| resnet50 | end_to_end | 16 | cpu | fp32 | completed | 1037.454 | 1060.629 | 1115.442 | 18.124 | 15.4 | N/A | N/A |
| resnet50 | end_to_end | 16 | cuda | fp32 | completed | 32.844 | 33.460 | 33.869 | 0.368 | 486.3 | 269.2 | 340.0 |
| resnet50 | end_to_end | 16 | cuda | fp16 | completed | 18.162 | 20.350 | 21.626 | 1.016 | 866.0 | 140.0 | 240.0 |
| resnet50 | model_only | 32 | cpu | fp32 | completed | 2354.607 | 2529.631 | 2691.912 | 76.186 | 13.5 | N/A | N/A |
| resnet50 | model_only | 32 | cuda | fp32 | completed | 62.980 | 63.191 | 63.861 | 0.184 | 507.8 | 434.6 | 532.0 |
| resnet50 | model_only | 32 | cuda | fp16 | completed | 28.484 | 28.646 | 28.989 | 0.127 | 1122.2 | 232.8 | 374.0 |
| resnet50 | end_to_end | 32 | cpu | fp32 | completed | 2322.393 | 2356.177 | 2401.439 | 21.029 | 13.8 | N/A | N/A |
| resnet50 | end_to_end | 32 | cuda | fp32 | completed | 66.644 | 67.652 | 68.271 | 0.493 | 479.4 | 434.6 | 532.0 |
| resnet50 | end_to_end | 32 | cuda | fp16 | completed | 31.790 | 34.478 | 54.693 | 30.182 | 919.5 | 232.8 | 354.0 |

*P99 values marked with `*` are exploratory (sample count < 100).*

## Speedup & Precision Comparisons (Median Latency)

| Model | Mode | BS | CPU FP32 (ms) | CUDA FP32 (ms) | CUDA FP16 (ms) | FP32 vs CPU | FP16 vs CPU | FP16 vs FP32 | FP16/FP32 Tput |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| resnet50 | end_to_end | 16 | 1037.454 | 32.844 | 18.162 | 31.59x | 57.12x | 1.81x | 1.78x |
| resnet50 | end_to_end | 32 | 2322.393 | 66.644 | 31.790 | 34.85x | 73.05x | 2.10x | 1.92x |
| resnet50 | model_only | 16 | 1045.906 | 30.477 | 13.638 | 34.32x | 76.69x | 2.23x | 2.05x |
| resnet50 | model_only | 32 | 2354.607 | 62.980 | 28.484 | 37.39x | 82.66x | 2.21x | 2.21x |

## Numerical Correctness (vs CPU FP32)

| Model | BS | Candidate | Max Abs Err | Mean Abs Err | Max Rel Err | Cosine Sim | Top-1 | Top-5 | Pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| resnet50 | 16 | cuda_fp32 | 4.292e-06 | 3.504e-07 | 7.370e-02 | 1.000000 | 1.000 | 1.000 | FAIL |
| resnet50 | 16 | cuda_fp16 | 1.306e-02 | 1.160e-03 | 4.660e+01 | 0.999999 | 1.000 | 1.000 | FAIL |
| resnet50 | 32 | cuda_fp32 | 4.470e-06 | 3.854e-07 | 8.040e-02 | 1.000000 | 1.000 | 1.000 | FAIL |
| resnet50 | 32 | cuda_fp16 | 1.590e-02 | 1.149e-03 | 4.068e+01 | 0.999999 | 1.000 | 1.000 | FAIL |

*Note: Correctness measures numerical agreement on seeded synthetic inputs, not dataset accuracy.*
