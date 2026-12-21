# InferGrid Benchmark Report — `20261221T221307Z_standard_711b9a`

- **Timestamp (UTC):** 2026-12-21T22:13:11.659728+00:00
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
| resnet18 | model_only | 1 | cpu | fp32 | completed | 29.553 | 66.569 | 124.191 | 21.464 | 28.1 | N/A | N/A |
| resnet18 | model_only | 1 | cuda | fp32 | completed | 4.366 | 8.534 | 14.448 | 2.101 | 195.3 | 71.7 | 96.0 |
| resnet18 | model_only | 1 | cuda | fp16 | completed | 7.918 | 14.992 | 19.487 | 3.752 | 113.5 | 28.5 | 66.0 |
| resnet18 | end_to_end | 1 | cpu | fp32 | completed | 26.196 | 30.080 | 32.871 | 2.196 | 37.9 | N/A | N/A |
| resnet18 | end_to_end | 1 | cuda | fp32 | completed | 5.376 | 12.843 | 18.302 | 3.516 | 146.0 | 71.7 | 96.0 |
| resnet18 | end_to_end | 1 | cuda | fp16 | completed | 11.658 | 22.218 | 29.649 | 5.400 | 75.6 | 28.5 | 66.0 |
| resnet18 | model_only | 2 | cpu | fp32 | completed | 45.139 | 48.745 | 51.335 | 2.101 | 44.0 | N/A | N/A |
| resnet18 | model_only | 2 | cuda | fp32 | completed | 4.135 | 11.037 | 19.894 | 3.417 | 410.9 | 72.8 | 94.0 |
| resnet18 | model_only | 2 | cuda | fp16 | completed | 6.057 | 12.531 | 14.010 | 2.552 | 292.1 | 30.7 | 68.0 |
| resnet18 | end_to_end | 2 | cpu | fp32 | completed | 44.284 | 56.156 | 67.407 | 5.682 | 43.7 | N/A | N/A |
| resnet18 | end_to_end | 2 | cuda | fp32 | completed | 5.430 | 10.067 | 13.500 | 1.897 | 330.2 | 72.8 | 94.0 |
| resnet18 | end_to_end | 2 | cuda | fp16 | completed | 8.696 | 12.008 | 15.027 | 1.626 | 223.8 | 30.7 | 68.0 |
| resnet18 | model_only | 4 | cpu | fp32 | completed | 79.986 | 94.796 | 135.091 | 10.024 | 48.5 | N/A | N/A |
| resnet18 | model_only | 4 | cuda | fp32 | completed | 4.379 | 11.857 | 16.559 | 3.111 | 763.4 | 74.9 | 122.0 |
| resnet18 | model_only | 4 | cuda | fp16 | completed | 5.765 | 12.175 | 12.931 | 2.715 | 607.7 | 38.6 | 66.0 |
| resnet18 | end_to_end | 4 | cpu | fp32 | completed | 77.874 | 83.773 | 86.125 | 3.147 | 51.2 | N/A | N/A |
| resnet18 | end_to_end | 4 | cuda | fp32 | completed | 5.502 | 10.006 | 11.802 | 1.736 | 666.8 | 74.9 | 122.0 |
| resnet18 | end_to_end | 4 | cuda | fp16 | completed | 8.453 | 10.085 | 11.727 | 0.945 | 469.6 | 38.6 | 66.0 |
| resnet18 | model_only | 8 | cpu | fp32 | completed | 157.967 | 162.812 | 166.861 | 2.781 | 50.6 | N/A | N/A |
| resnet18 | model_only | 8 | cuda | fp32 | completed | 4.642 | 6.040 | 6.051 | 0.630 | 1622.6 | 98.3 | 120.0 |
| resnet18 | model_only | 8 | cuda | fp16 | completed | 6.542 | 9.941 | 11.867 | 1.633 | 1139.5 | 53.1 | 66.0 |
| resnet18 | end_to_end | 8 | cpu | fp32 | completed | 157.358 | 164.473 | 169.569 | 4.305 | 50.7 | N/A | N/A |
| resnet18 | end_to_end | 8 | cuda | fp32 | completed | 6.453 | 8.198 | 11.958 | 1.324 | 1210.4 | 98.3 | 120.0 |
| resnet18 | end_to_end | 8 | cuda | fp16 | completed | 8.411 | 11.547 | 16.186 | 1.661 | 931.9 | 53.1 | 66.0 |
| resnet18 | model_only | 16 | cpu | fp32 | completed | 330.580 | 348.381 | 353.935 | 7.789 | 48.1 | N/A | N/A |
| resnet18 | model_only | 16 | cuda | fp32 | completed | 9.037 | 15.975 | 16.232 | 3.023 | 1487.1 | 153.9 | 166.0 |
| resnet18 | model_only | 16 | cuda | fp16 | completed | 5.324 | 11.638 | 14.344 | 2.481 | 2429.0 | 83.0 | 124.0 |
| resnet18 | end_to_end | 16 | cpu | fp32 | completed | 335.217 | 353.107 | 365.458 | 8.939 | 47.4 | N/A | N/A |
| resnet18 | end_to_end | 16 | cuda | fp32 | completed | 10.459 | 11.454 | 13.242 | 0.568 | 1504.7 | 153.9 | 166.0 |
| resnet18 | end_to_end | 16 | cuda | fp16 | completed | 9.197 | 12.232 | 15.242 | 1.388 | 1706.8 | 83.0 | 124.0 |
| resnet18 | model_only | 32 | cpu | fp32 | completed | 701.042 | 726.957 | 775.524 | 15.989 | 45.4 | N/A | N/A |
| resnet18 | model_only | 32 | cuda | fp32 | completed | 18.704 | 18.817 | 19.165 | 0.111 | 1708.9 | 259.1 | 282.0 |
| resnet18 | model_only | 32 | cuda | fp16 | completed | 9.464 | 9.662 | 11.153 | 0.301 | 3362.3 | 144.4 | 198.0 |
| resnet18 | end_to_end | 32 | cpu | fp32 | completed | 708.388 | 765.750 | 845.779 | 39.562 | 44.7 | N/A | N/A |
| resnet18 | end_to_end | 32 | cuda | fp32 | completed | 22.103 | 23.386 | 23.715 | 0.569 | 1438.2 | 259.1 | 282.0 |
| resnet18 | end_to_end | 32 | cuda | fp16 | completed | 12.439 | 13.178 | 15.329 | 0.533 | 2553.3 | 144.4 | 178.0 |

*P99 values marked with `*` are exploratory (sample count < 100).*

## Speedup & Precision Comparisons (Median Latency)

| Model | Mode | BS | CPU FP32 (ms) | CUDA FP32 (ms) | CUDA FP16 (ms) | FP32 vs CPU | FP16 vs CPU | FP16 vs FP32 | FP16/FP32 Tput |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| resnet18 | end_to_end | 1 | 26.196 | 5.376 | 11.658 | 4.87x | 2.25x | 0.46x | 0.52x |
| resnet18 | end_to_end | 2 | 44.284 | 5.430 | 8.696 | 8.16x | 5.09x | 0.62x | 0.68x |
| resnet18 | end_to_end | 4 | 77.874 | 5.502 | 8.453 | 14.15x | 9.21x | 0.65x | 0.70x |
| resnet18 | end_to_end | 8 | 157.358 | 6.453 | 8.411 | 24.39x | 18.71x | 0.77x | 0.77x |
| resnet18 | end_to_end | 16 | 335.217 | 10.459 | 9.197 | 32.05x | 36.45x | 1.14x | 1.13x |
| resnet18 | end_to_end | 32 | 708.388 | 22.103 | 12.439 | 32.05x | 56.95x | 1.78x | 1.78x |
| resnet18 | model_only | 1 | 29.553 | 4.366 | 7.918 | 6.77x | 3.73x | 0.55x | 0.58x |
| resnet18 | model_only | 2 | 45.139 | 4.135 | 6.057 | 10.92x | 7.45x | 0.68x | 0.71x |
| resnet18 | model_only | 4 | 79.986 | 4.379 | 5.765 | 18.27x | 13.87x | 0.76x | 0.80x |
| resnet18 | model_only | 8 | 157.967 | 4.642 | 6.542 | 34.03x | 24.15x | 0.71x | 0.70x |
| resnet18 | model_only | 16 | 330.580 | 9.037 | 5.324 | 36.58x | 62.09x | 1.70x | 1.63x |
| resnet18 | model_only | 32 | 701.042 | 18.704 | 9.464 | 37.48x | 74.08x | 1.98x | 1.97x |

## Numerical Correctness (vs CPU FP32)

| Model | BS | Candidate | Max Abs Err | Mean Abs Err | Max Rel Err | Cosine Sim | Top-1 | Top-5 | Pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| resnet18 | 1 | cuda_fp32 | 3.099e-06 | 7.365e-07 | 1.565e-03 | 1.000000 | 1.000 | 1.000 | PASS |
| resnet18 | 1 | cuda_fp16 | 1.226e-02 | 2.360e-03 | 7.007e+00 | 0.999998 | 1.000 | 1.000 | FAIL |
| resnet18 | 2 | cuda_fp32 | 5.245e-06 | 9.211e-07 | 2.137e-03 | 1.000000 | 1.000 | 1.000 | PASS |
| resnet18 | 2 | cuda_fp16 | 1.290e-02 | 2.474e-03 | 6.836e+00 | 0.999998 | 1.000 | 1.000 | FAIL |
| resnet18 | 4 | cuda_fp32 | 5.424e-06 | 8.872e-07 | 3.111e-03 | 1.000000 | 1.000 | 1.000 | PASS |
| resnet18 | 4 | cuda_fp16 | 1.290e-02 | 2.267e-03 | 6.492e+00 | 0.999998 | 1.000 | 1.000 | FAIL |
| resnet18 | 8 | cuda_fp32 | 5.484e-06 | 8.350e-07 | 3.264e-03 | 1.000000 | 1.000 | 1.000 | PASS |
| resnet18 | 8 | cuda_fp16 | 1.561e-02 | 2.387e-03 | 2.946e+01 | 0.999998 | 1.000 | 1.000 | FAIL |
| resnet18 | 16 | cuda_fp32 | 5.484e-06 | 8.481e-07 | 3.264e-03 | 1.000000 | 1.000 | 1.000 | PASS |
| resnet18 | 16 | cuda_fp16 | 1.833e-02 | 2.329e-03 | 2.735e+01 | 0.999998 | 1.000 | 1.000 | FAIL |
| resnet18 | 32 | cuda_fp32 | 8.583e-06 | 1.018e-06 | 9.562e-03 | 1.000000 | 1.000 | 0.994 | FAIL |
| resnet18 | 32 | cuda_fp16 | 1.833e-02 | 2.376e-03 | 2.954e+01 | 0.999998 | 1.000 | 0.994 | FAIL |

*Note: Correctness measures numerical agreement on seeded synthetic inputs, not dataset accuracy.*
