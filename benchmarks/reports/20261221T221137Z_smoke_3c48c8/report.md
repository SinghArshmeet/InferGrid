# InferGrid Benchmark Report — `20261221T221137Z_smoke_3c48c8`

- **Timestamp (UTC):** 2026-12-21T22:11:42.496162+00:00
- **Completed:** True (Interrupted: False)
- **Profile:** `smoke` (warmup=3, iterations=10, repetitions=1)
- **TF32 Allowed:** `False`
- **CPU Threads:** `8` (interop=16)
- **Seed / Input Shape:** `42` / `[3, 224, 224]`
- **GPU:** `NVIDIA GeForce RTX 4060 Laptop GPU` (CC `8.9`, driver `617.80`)
- **Stack:** Python `3.12.16`, PyTorch `2.15.0+cu132`, CUDA `13.2`, cuDNN `92600`, NumPy `2.5.5`
- **OS / Kernel:** `Ubuntu 26.04.1 LTS` / `6.18.58.1-microsoft-standard-WSL2` (WSL=True)

## Summary Results (Sequential Throughput)

| Model | Mode | BS | Device | Prec | Status | Median (ms) | P95 (ms) | P99 (ms) | Std (ms) | Tput (img/s) | Peak Alloc (MiB) | Peak Res (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| resnet18 | model_only | 1 | cpu | fp32 | completed | 24.620 | 27.175 | 27.335* | 1.342 | 40.1 | N/A | N/A |
| resnet18 | model_only | 1 | cuda | fp32 | completed | 6.080 | 7.752 | 7.893* | 0.805 | 154.2 | 71.7 | 96.0 |
| resnet18 | model_only | 1 | cuda | fp16 | completed | 10.247 | 14.747 | 15.896* | 2.275 | 90.9 | 28.5 | 66.0 |
| resnet18 | end_to_end | 1 | cpu | fp32 | completed | 25.332 | 26.348 | 26.431* | 0.598 | 39.3 | N/A | N/A |
| resnet18 | end_to_end | 1 | cuda | fp32 | completed | 4.484 | 4.972 | 5.040* | 0.336 | 221.9 | 71.7 | 96.0 |
| resnet18 | end_to_end | 1 | cuda | fp16 | completed | 8.343 | 9.379 | 9.393* | 0.797 | 120.3 | 28.5 | 66.0 |
| resnet18 | model_only | 4 | cpu | fp32 | completed | 75.182 | 76.759 | 77.055* | 0.980 | 53.1 | N/A | N/A |
| resnet18 | model_only | 4 | cuda | fp32 | completed | 3.673 | 5.749 | 6.926* | 1.134 | 993.3 | 74.9 | 122.0 |
| resnet18 | model_only | 4 | cuda | fp16 | completed | 5.409 | 6.012 | 6.203* | 0.299 | 722.7 | 38.6 | 66.0 |
| resnet18 | end_to_end | 4 | cpu | fp32 | completed | 76.016 | 78.021 | 78.134* | 1.175 | 52.3 | N/A | N/A |
| resnet18 | end_to_end | 4 | cuda | fp32 | completed | 16.376 | 17.066 | 17.124* | 4.714 | 302.9 | 74.9 | 122.0 |
| resnet18 | end_to_end | 4 | cuda | fp16 | completed | 8.080 | 8.668 | 8.750* | 0.866 | 508.8 | 38.6 | 66.0 |
| resnet50 | model_only | 1 | cpu | fp32 | completed | 60.046 | 65.104 | 67.269* | 2.687 | 16.4 | N/A | N/A |
| resnet50 | model_only | 1 | cuda | fp32 | completed | 11.247 | 15.254 | 16.975* | 2.100 | 84.0 | 125.6 | 168.0 |
| resnet50 | model_only | 1 | cuda | fp16 | completed | 12.444 | 13.374 | 13.728* | 0.552 | 79.8 | 55.4 | 120.0 |
| resnet50 | end_to_end | 1 | cpu | fp32 | completed | 61.108 | 62.354 | 62.480* | 0.983 | 16.4 | N/A | N/A |
| resnet50 | end_to_end | 1 | cuda | fp32 | completed | 13.853 | 22.453 | 22.552* | 4.613 | 62.6 | 125.6 | 168.0 |
| resnet50 | end_to_end | 1 | cuda | fp16 | completed | 16.739 | 20.422 | 21.690* | 1.765 | 57.6 | 55.4 | 118.0 |
| resnet50 | model_only | 4 | cpu | fp32 | completed | 210.966 | 225.091 | 230.952* | 7.183 | 18.7 | N/A | N/A |
| resnet50 | model_only | 4 | cuda | fp32 | completed | 10.225 | 11.693 | 11.950* | 0.792 | 384.3 | 140.0 | 188.0 |
| resnet50 | model_only | 4 | cuda | fp16 | completed | 12.932 | 17.037 | 17.618* | 1.852 | 290.3 | 72.2 | 118.0 |
| resnet50 | end_to_end | 4 | cpu | fp32 | completed | 211.525 | 262.862 | 285.708* | 25.679 | 18.1 | N/A | N/A |
| resnet50 | end_to_end | 4 | cuda | fp32 | completed | 16.620 | 29.042 | 32.965* | 6.396 | 212.6 | 140.0 | 188.0 |
| resnet50 | end_to_end | 4 | cuda | fp16 | completed | 17.325 | 20.733 | 21.373* | 1.616 | 223.7 | 72.2 | 118.0 |

*P99 values marked with `*` are exploratory (sample count < 100).*

## Speedup & Precision Comparisons (Median Latency)

| Model | Mode | BS | CPU FP32 (ms) | CUDA FP32 (ms) | CUDA FP16 (ms) | FP32 vs CPU | FP16 vs CPU | FP16 vs FP32 | FP16/FP32 Tput |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| resnet18 | end_to_end | 1 | 25.332 | 4.484 | 8.343 | 5.65x | 3.04x | 0.54x | 0.54x |
| resnet18 | end_to_end | 4 | 76.016 | 16.376 | 8.080 | 4.64x | 9.41x | 2.03x | 1.68x |
| resnet18 | model_only | 1 | 24.620 | 6.080 | 10.247 | 4.05x | 2.40x | 0.59x | 0.59x |
| resnet18 | model_only | 4 | 75.182 | 3.673 | 5.409 | 20.47x | 13.90x | 0.68x | 0.73x |
| resnet50 | end_to_end | 1 | 61.108 | 13.853 | 16.739 | 4.41x | 3.65x | 0.83x | 0.92x |
| resnet50 | end_to_end | 4 | 211.525 | 16.620 | 17.325 | 12.73x | 12.21x | 0.96x | 1.05x |
| resnet50 | model_only | 1 | 60.046 | 11.247 | 12.444 | 5.34x | 4.83x | 0.90x | 0.95x |
| resnet50 | model_only | 4 | 210.966 | 10.225 | 12.932 | 20.63x | 16.31x | 0.79x | 0.76x |

## Numerical Correctness (vs CPU FP32)

| Model | BS | Candidate | Max Abs Err | Mean Abs Err | Max Rel Err | Cosine Sim | Top-1 | Top-5 | Pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| resnet18 | 1 | cuda_fp32 | 3.099e-06 | 7.365e-07 | 1.565e-03 | 1.000000 | 1.000 | 1.000 | PASS |
| resnet18 | 1 | cuda_fp16 | 1.226e-02 | 2.360e-03 | 7.007e+00 | 0.999998 | 1.000 | 1.000 | FAIL |
| resnet18 | 4 | cuda_fp32 | 5.424e-06 | 8.872e-07 | 3.111e-03 | 1.000000 | 1.000 | 1.000 | PASS |
| resnet18 | 4 | cuda_fp16 | 1.290e-02 | 2.267e-03 | 6.492e+00 | 0.999998 | 1.000 | 1.000 | FAIL |
| resnet50 | 1 | cuda_fp32 | 3.219e-06 | 4.660e-07 | 4.486e-03 | 1.000000 | 1.000 | 1.000 | PASS |
| resnet50 | 1 | cuda_fp16 | 9.374e-03 | 1.201e-03 | 1.095e+01 | 0.999999 | 1.000 | 1.000 | FAIL |
| resnet50 | 4 | cuda_fp32 | 3.219e-06 | 3.661e-07 | 4.225e-03 | 1.000000 | 1.000 | 1.000 | PASS |
| resnet50 | 4 | cuda_fp16 | 9.804e-03 | 1.102e-03 | 1.212e+01 | 0.999999 | 1.000 | 1.000 | FAIL |

*Note: Correctness measures numerical agreement on seeded synthetic inputs, not dataset accuracy.*
