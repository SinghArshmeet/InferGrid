# InferGrid Benchmark Report — `20261221T222853Z_standard_4a71b2`

- **Timestamp (UTC):** 2026-12-21T22:28:57.835920+00:00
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
| resnet50 | model_only | 1 | cuda | fp32 | completed | 11.173 | 16.370 | 23.948 | 2.867 | 82.4 | 125.6 | 168.0 |
| resnet50 | model_only | 1 | cuda | fp16 | completed | 13.758 | 20.488 | 23.596 | 2.927 | 66.5 | 55.4 | 120.0 |
| resnet50 | end_to_end | 1 | cuda | fp32 | completed | 11.327 | 21.738 | 28.292 | 3.940 | 79.0 | 125.6 | 168.0 |
| resnet50 | end_to_end | 1 | cuda | fp16 | completed | 17.660 | 20.103 | 22.479 | 1.227 | 56.0 | 55.4 | 118.0 |
| resnet50 | model_only | 2 | cuda | fp32 | completed | 11.469 | 17.052 | 21.931 | 2.559 | 166.0 | 127.6 | 168.0 |
| resnet50 | model_only | 2 | cuda | fp16 | completed | 14.920 | 20.045 | 26.387 | 2.750 | 129.4 | 60.9 | 118.0 |
| resnet50 | end_to_end | 2 | cuda | fp32 | completed | 11.859 | 17.449 | 22.653 | 2.772 | 158.0 | 127.6 | 168.0 |
| resnet50 | end_to_end | 2 | cuda | fp16 | completed | 17.254 | 18.738 | 20.952 | 0.930 | 114.7 | 60.9 | 118.0 |
| resnet50 | model_only | 4 | cuda | fp32 | completed | 11.378 | 19.592 | 27.071 | 3.826 | 311.6 | 140.0 | 188.0 |
| resnet50 | model_only | 4 | cuda | fp16 | completed | 14.701 | 23.837 | 39.906 | 4.848 | 244.8 | 72.2 | 118.0 |
| resnet50 | end_to_end | 4 | cuda | fp32 | completed | 12.806 | 22.097 | 27.781 | 3.758 | 284.2 | 140.0 | 188.0 |
| resnet50 | end_to_end | 4 | cuda | fp16 | completed | 17.891 | 20.894 | 24.316 | 1.488 | 218.9 | 72.2 | 118.0 |
| resnet50 | model_only | 8 | cuda | fp32 | completed | 14.323 | 19.857 | 23.654 | 2.120 | 520.9 | 181.9 | 224.0 |
| resnet50 | model_only | 8 | cuda | fp16 | completed | 16.845 | 22.784 | 28.954 | 3.121 | 451.7 | 94.8 | 118.0 |
| resnet50 | end_to_end | 8 | cuda | fp32 | completed | 16.540 | 23.207 | 28.762 | 2.907 | 457.5 | 181.9 | 224.0 |
| resnet50 | end_to_end | 8 | cuda | fp16 | completed | 18.151 | 20.500 | 22.426 | 1.202 | 434.4 | 94.8 | 118.0 |
| resnet50 | model_only | 16 | cuda | fp32 | completed | 30.527 | 30.809 | 30.950 | 0.161 | 523.7 | 269.2 | 340.0 |
| resnet50 | model_only | 16 | cuda | fp16 | completed | 14.237 | 22.100 | 28.143 | 3.234 | 1026.0 | 140.0 | 260.0 |
| resnet50 | end_to_end | 16 | cuda | fp32 | completed | 32.876 | 34.502 | 35.100 | 0.568 | 484.6 | 269.2 | 340.0 |
| resnet50 | end_to_end | 16 | cuda | fp16 | completed | 18.627 | 20.627 | 22.903 | 1.137 | 849.2 | 140.0 | 240.0 |
| resnet50 | model_only | 32 | cuda | fp32 | completed | 63.000 | 63.258 | 63.581 | 0.211 | 508.1 | 434.6 | 532.0 |
| resnet50 | model_only | 32 | cuda | fp16 | completed | 28.419 | 28.621 | 28.828 | 0.123 | 1124.7 | 232.8 | 374.0 |
| resnet50 | end_to_end | 32 | cuda | fp32 | completed | 66.375 | 67.455 | 68.548 | 0.574 | 481.2 | 434.6 | 532.0 |
| resnet50 | end_to_end | 32 | cuda | fp16 | completed | 31.709 | 32.308 | 33.499 | 0.564 | 1005.6 | 232.8 | 354.0 |

*P99 values marked with `*` are exploratory (sample count < 100).*

## Speedup & Precision Comparisons (Median Latency)

| Model | Mode | BS | CPU FP32 (ms) | CUDA FP32 (ms) | CUDA FP16 (ms) | FP32 vs CPU | FP16 vs CPU | FP16 vs FP32 | FP16/FP32 Tput |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| resnet50 | end_to_end | 1 | N/A | 11.327 | 17.660 | N/Ax | N/Ax | 0.64x | 0.71x |
| resnet50 | end_to_end | 2 | N/A | 11.859 | 17.254 | N/Ax | N/Ax | 0.69x | 0.73x |
| resnet50 | end_to_end | 4 | N/A | 12.806 | 17.891 | N/Ax | N/Ax | 0.72x | 0.77x |
| resnet50 | end_to_end | 8 | N/A | 16.540 | 18.151 | N/Ax | N/Ax | 0.91x | 0.95x |
| resnet50 | end_to_end | 16 | N/A | 32.876 | 18.627 | N/Ax | N/Ax | 1.76x | 1.75x |
| resnet50 | end_to_end | 32 | N/A | 66.375 | 31.709 | N/Ax | N/Ax | 2.09x | 2.09x |
| resnet50 | model_only | 1 | N/A | 11.173 | 13.758 | N/Ax | N/Ax | 0.81x | 0.81x |
| resnet50 | model_only | 2 | N/A | 11.469 | 14.920 | N/Ax | N/Ax | 0.77x | 0.78x |
| resnet50 | model_only | 4 | N/A | 11.378 | 14.701 | N/Ax | N/Ax | 0.77x | 0.79x |
| resnet50 | model_only | 8 | N/A | 14.323 | 16.845 | N/Ax | N/Ax | 0.85x | 0.87x |
| resnet50 | model_only | 16 | N/A | 30.527 | 14.237 | N/Ax | N/Ax | 2.14x | 1.96x |
| resnet50 | model_only | 32 | N/A | 63.000 | 28.419 | N/Ax | N/Ax | 2.22x | 2.21x |

## Numerical Correctness (vs CPU FP32)

| Model | BS | Candidate | Max Abs Err | Mean Abs Err | Max Rel Err | Cosine Sim | Top-1 | Top-5 | Pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

*Note: Correctness measures numerical agreement on seeded synthetic inputs, not dataset accuracy.*
