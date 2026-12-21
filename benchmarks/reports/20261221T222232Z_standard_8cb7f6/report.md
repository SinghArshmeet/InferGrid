# InferGrid Benchmark Report — `20261221T222232Z_standard_8cb7f6`

- **Timestamp (UTC):** 2026-12-21T22:22:37.979224+00:00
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
| resnet50 | model_only | 1 | cpu | fp32 | completed | 62.031 | 72.772 | 92.334 | 6.702 | 15.8 | N/A | N/A |
| resnet50 | model_only | 1 | cuda | fp32 | completed | 11.958 | 20.478 | 30.306 | 4.226 | 75.4 | 125.6 | 168.0 |
| resnet50 | model_only | 1 | cuda | fp16 | completed | 16.451 | 22.228 | 24.298 | 3.307 | 58.7 | 55.4 | 120.0 |
| resnet50 | end_to_end | 1 | cpu | fp32 | completed | 64.652 | 85.591 | 125.018 | 11.937 | 14.7 | N/A | N/A |
| resnet50 | end_to_end | 1 | cuda | fp32 | completed | 13.064 | 18.925 | 27.992 | 3.175 | 72.1 | 125.6 | 168.0 |
| resnet50 | end_to_end | 1 | cuda | fp16 | completed | 17.527 | 20.917 | 25.611 | 2.069 | 55.8 | 55.4 | 118.0 |
| resnet50 | model_only | 2 | cpu | fp32 | completed | 108.274 | 122.452 | 138.048 | 8.245 | 18.2 | N/A | N/A |
| resnet50 | model_only | 2 | cuda | fp32 | completed | 13.287 | 16.241 | 17.913 | 1.514 | 148.0 | 127.6 | 168.0 |
| resnet50 | model_only | 2 | cuda | fp16 | completed | 14.848 | 19.868 | 37.414 | 4.046 | 125.6 | 60.9 | 118.0 |
| resnet50 | end_to_end | 2 | cpu | fp32 | completed | 115.333 | 182.338 | 296.347 | 39.285 | 15.7 | N/A | N/A |
| resnet50 | end_to_end | 2 | cuda | fp32 | completed | 12.338 | 19.596 | 26.454 | 3.416 | 145.5 | 127.6 | 168.0 |
| resnet50 | end_to_end | 2 | cuda | fp16 | completed | 18.171 | 21.435 | 22.297 | 1.445 | 108.8 | 60.9 | 118.0 |
| resnet50 | model_only | 4 | cpu | fp32 | completed | 213.824 | 236.487 | 261.541 | 11.190 | 18.4 | N/A | N/A |
| resnet50 | model_only | 4 | cuda | fp32 | completed | 11.976 | 19.835 | 26.823 | 3.648 | 303.1 | 140.0 | 188.0 |
| resnet50 | model_only | 4 | cuda | fp16 | completed | 15.082 | 23.065 | 30.313 | 3.649 | 252.0 | 72.2 | 118.0 |
| resnet50 | end_to_end | 4 | cpu | fp32 | completed | 214.759 | 223.504 | 245.170 | 8.516 | 18.5 | N/A | N/A |
| resnet50 | end_to_end | 4 | cuda | fp32 | completed | 12.590 | 18.158 | 27.020 | 3.233 | 297.5 | 140.0 | 188.0 |
| resnet50 | end_to_end | 4 | cuda | fp16 | completed | 17.588 | 19.252 | 20.705 | 0.816 | 225.5 | 72.2 | 118.0 |
| resnet50 | model_only | 8 | cpu | fp32 | completed | 444.830 | 455.475 | 468.279 | 7.078 | 18.0 | N/A | N/A |
| resnet50 | model_only | 8 | cuda | fp32 | completed | 14.296 | 15.179 | 21.505 | 1.341 | 548.5 | 181.9 | 224.0 |
| resnet50 | model_only | 8 | cuda | fp16 | completed | 14.858 | 24.193 | 36.623 | 4.719 | 486.3 | 94.8 | 118.0 |
| resnet50 | end_to_end | 8 | cpu | fp32 | completed | 447.326 | 458.237 | 476.212 | 7.395 | 17.9 | N/A | N/A |
| resnet50 | end_to_end | 8 | cuda | fp32 | completed | 15.502 | 22.489 | 26.386 | 2.310 | 488.1 | 181.9 | 224.0 |
| resnet50 | end_to_end | 8 | cuda | fp16 | completed | 17.628 | 20.258 | 23.564 | 1.528 | 448.9 | 94.8 | 118.0 |

*P99 values marked with `*` are exploratory (sample count < 100).*

## Speedup & Precision Comparisons (Median Latency)

| Model | Mode | BS | CPU FP32 (ms) | CUDA FP32 (ms) | CUDA FP16 (ms) | FP32 vs CPU | FP16 vs CPU | FP16 vs FP32 | FP16/FP32 Tput |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| resnet50 | end_to_end | 1 | 64.652 | 13.064 | 17.527 | 4.95x | 3.69x | 0.75x | 0.77x |
| resnet50 | end_to_end | 2 | 115.333 | 12.338 | 18.171 | 9.35x | 6.35x | 0.68x | 0.75x |
| resnet50 | end_to_end | 4 | 214.759 | 12.590 | 17.588 | 17.06x | 12.21x | 0.72x | 0.76x |
| resnet50 | end_to_end | 8 | 447.326 | 15.502 | 17.628 | 28.86x | 25.38x | 0.88x | 0.92x |
| resnet50 | model_only | 1 | 62.031 | 11.958 | 16.451 | 5.19x | 3.77x | 0.73x | 0.78x |
| resnet50 | model_only | 2 | 108.274 | 13.287 | 14.848 | 8.15x | 7.29x | 0.89x | 0.85x |
| resnet50 | model_only | 4 | 213.824 | 11.976 | 15.082 | 17.85x | 14.18x | 0.79x | 0.83x |
| resnet50 | model_only | 8 | 444.830 | 14.296 | 14.858 | 31.12x | 29.94x | 0.96x | 0.89x |

## Numerical Correctness (vs CPU FP32)

| Model | BS | Candidate | Max Abs Err | Mean Abs Err | Max Rel Err | Cosine Sim | Top-1 | Top-5 | Pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| resnet50 | 1 | cuda_fp32 | 3.219e-06 | 4.660e-07 | 4.486e-03 | 1.000000 | 1.000 | 1.000 | PASS |
| resnet50 | 1 | cuda_fp16 | 9.374e-03 | 1.201e-03 | 1.095e+01 | 0.999999 | 1.000 | 1.000 | FAIL |
| resnet50 | 2 | cuda_fp32 | 3.338e-06 | 3.663e-07 | 4.580e-03 | 1.000000 | 1.000 | 1.000 | PASS |
| resnet50 | 2 | cuda_fp16 | 9.558e-03 | 1.083e-03 | 9.781e+00 | 0.999999 | 1.000 | 1.000 | FAIL |
| resnet50 | 4 | cuda_fp32 | 3.219e-06 | 3.661e-07 | 4.225e-03 | 1.000000 | 1.000 | 1.000 | PASS |
| resnet50 | 4 | cuda_fp16 | 9.804e-03 | 1.102e-03 | 1.212e+01 | 0.999999 | 1.000 | 1.000 | FAIL |
| resnet50 | 8 | cuda_fp32 | 3.278e-06 | 3.819e-07 | 4.225e-03 | 1.000000 | 1.000 | 1.000 | PASS |
| resnet50 | 8 | cuda_fp16 | 1.129e-02 | 1.130e-03 | 1.148e+01 | 0.999999 | 1.000 | 1.000 | FAIL |

*Note: Correctness measures numerical agreement on seeded synthetic inputs, not dataset accuracy.*
