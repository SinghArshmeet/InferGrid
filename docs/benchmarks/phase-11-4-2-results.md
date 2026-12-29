# Phase 11.4.2 — Multi-Backend Native CUDA Benchmark Results

All measurements were executed on **RTX 4060 Laptop GPU (`sm_89`, `8,188 MiB`, driver `617.80`)**, **PyTorch `2.15.0+cu132`**, **CUDA `13.2`**, **ONNX Runtime GPU `1.32.0` (`CUDAExecutionProvider`, `DEFAULT` conv algo, zero-copy DLPack `IOBinding`)**, and **TensorRT `11.5.0.63` (`fp32_strict`, ephemeral HMAC-signed `trt_manifest_v2` copies)**. All execution ran through the spawned `RuntimeManager` worker IPC boundary under strict `STANDARD` admission (`allow_tf32=False`).

Raw JSON output: gitignored `benchmarks/results/phase-11-4-2/phase1142_multibackend.json`. Reproduce via `PYTHONPATH=. uv run --group gpu python scripts/bench_phase1142_multibackend.py`.

---

## 1. Paired 144-Config Numerical Parity Matrix

`2 models × 6 batch sizes (1, 2, 4, 8, 16, 32) × 3 backends × 4 modes = 144` configurations, paired on identical inputs per `(model, batch_size)` (with `DEFAULT` used for ORT ResNet-50 BS=1,2 where `EXHAUSTIVE` remains diagnostic-only). **144 / 144 passed.**

| Model | Backend | Mode | Max \|logit − own std\| | Max \|logit − PT FP32\| | Max \|prob − FP64\| | Min Top-1 Agree | Min Top-5 Exact | In / Out (B/img) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| ResNet-18 | PyTorch | `standard` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `1.0000` | `1.0000` | 602,112 / 4,000 |
| ResNet-18 | PyTorch | `preprocess_only` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `1.0000` | `1.0000` | 150,528 / 4,000 |
| ResNet-18 | PyTorch | `postprocess_only` | `0.00e+00` | `0.00e+00` | `5.96e-08` | `1.0000` | `1.0000` | 602,112 / 60 |
| ResNet-18 | PyTorch | `combined` | `0.00e+00` | `0.00e+00` | `5.96e-08` | `1.0000` | `1.0000` | 150,528 / 60 |
| ResNet-18 | ORT CUDA | `standard` | `0.00e+00` | `6.91e-06` | `0.00e+00` | `1.0000` | `1.0000` | 602,112 / 4,000 |
| ResNet-18 | ORT CUDA | `preprocess_only` | `0.00e+00` | `6.91e-06` | `0.00e+00` | `1.0000` | `1.0000` | 150,528 / 4,000 |
| ResNet-18 | ORT CUDA | `postprocess_only` | `0.00e+00` | `6.91e-06` | `5.96e-08` | `1.0000` | `1.0000` | 602,112 / 60 |
| ResNet-18 | ORT CUDA | `combined` | `0.00e+00` | `6.91e-06` | `5.96e-08` | `1.0000` | `1.0000` | 150,528 / 60 |
| ResNet-18 | TensorRT | `standard` | `0.00e+00` | `7.63e-06` | `0.00e+00` | `1.0000` | `1.0000` | 602,112 / 4,000 |
| ResNet-18 | TensorRT | `preprocess_only` | `0.00e+00` | `7.63e-06` | `0.00e+00` | `1.0000` | `1.0000` | 150,528 / 4,000 |
| ResNet-18 | TensorRT | `postprocess_only` | `0.00e+00` | `7.63e-06` | `5.96e-08` | `1.0000` | `1.0000` | 602,112 / 60 |
| ResNet-18 | TensorRT | `combined` | `0.00e+00` | `7.63e-06` | `5.96e-08` | `1.0000` | `1.0000` | 150,528 / 60 |
| ResNet-50 | PyTorch | `standard` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `1.0000` | `1.0000` | 602,112 / 4,000 |
| ResNet-50 | PyTorch | `preprocess_only` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `1.0000` | `1.0000` | 150,528 / 4,000 |
| ResNet-50 | PyTorch | `postprocess_only` | `0.00e+00` | `0.00e+00` | `1.12e-08` | `1.0000` | `1.0000` | 602,112 / 60 |
| ResNet-50 | PyTorch | `combined` | `0.00e+00` | `0.00e+00` | `1.12e-08` | `1.0000` | `1.0000` | 150,528 / 60 |
| ResNet-50 | ORT CUDA | `standard` | `0.00e+00` | `4.53e-06` | `0.00e+00` | `1.0000` | `1.0000` | 602,112 / 4,000 |
| ResNet-50 | ORT CUDA | `preprocess_only` | `0.00e+00` | `4.53e-06` | `0.00e+00` | `1.0000` | `1.0000` | 150,528 / 4,000 |
| ResNet-50 | ORT CUDA | `postprocess_only` | `0.00e+00` | `4.53e-06` | `7.45e-09` | `1.0000` | `1.0000` | 602,112 / 60 |
| ResNet-50 | ORT CUDA | `combined` | `0.00e+00` | `4.53e-06` | `7.45e-09` | `1.0000` | `1.0000` | 150,528 / 60 |
| ResNet-50 | TensorRT | `standard` | `0.00e+00` | `4.65e-06` | `0.00e+00` | `1.0000` | `1.0000` | 602,112 / 4,000 |
| ResNet-50 | TensorRT | `preprocess_only` | `0.00e+00` | `4.65e-06` | `0.00e+00` | `1.0000` | `1.0000` | 150,528 / 4,000 |
| ResNet-50 | TensorRT | `postprocess_only` | `0.00e+00` | `4.65e-06` | `1.49e-08` | `1.0000` | `1.0000` | 602,112 / 60 |
| ResNet-50 | TensorRT | `combined` | `0.00e+00` | `4.65e-06` | `1.49e-08` | `1.0000` | `1.0000` | 150,528 / 60 |

**Input/Output Transfer Reduction:** `4.0×` input reduction (`602.1 MB → 150.5 MB` per 1,000 images) and `66.7×` output reduction (`4,000 KB → 60 KB` per 1,000 images).

![Numerical agreement](charts/phase-11-4-2/10_numerical_agreement.png)
![Transfer reduction](charts/phase-11-4-2/05_transfer_reduction.png)

---

## 2. Real ImageNetV2 End-to-End Pipeline (1,000 Samples, BS=32, 5 Alternating Trials)

Identical 1,000 unique ImageNetV2 samples evaluated across all 3 backends and 4 modes. Every backend matched classification accuracy identically:
- **ResNet-18:** `Top-1 = 58.20%`, `Top-5 = 79.10%`, `Top-1 agree = 100.00%`, `Top-5 exact = 100.00%` (all 12 configs).
- **ResNet-50:** `Top-1 = 71.10%`, `Top-5 = 88.40%`, `Top-1 agree = 100.00%`, `Top-5 exact = 100.00%` (all 12 configs).

| Model | Backend | Mode | Median Total (ms) | img/s | Speedup vs Std | Model Exec (ms) | Native Pre (ms) | Native Post (ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| ResNet-18 | PyTorch | `standard` | 1,635.0 | 611.6 | 1.00× | 597.1 | 0.0 | 0.0 |
| ResNet-18 | PyTorch | `preprocess_only` | 931.5 | 1,073.5 | **1.76×** | 598.1 | 62.4 | 0.0 |
| ResNet-18 | PyTorch | `postprocess_only` | 1,664.1 | 600.9 | 0.98× | 598.5 | 0.0 | 48.0 |
| ResNet-18 | PyTorch | `combined` | 973.4 | 1,027.3 | **1.68×** | 599.3 | 65.2 | 53.2 |
| ResNet-18 | ORT CUDA | `standard` | 2,101.5 | 475.9 | 1.00× | 915.3 | 0.0 | 0.0 |
| ResNet-18 | ORT CUDA | `preprocess_only` | 1,304.3 | 766.7 | **1.61×** | 918.2 | 63.5 | 0.0 |
| ResNet-18 | ORT CUDA | `postprocess_only` | 2,222.4 | 450.0 | 0.95× | 916.7 | 0.0 | 48.9 |
| ResNet-18 | ORT CUDA | `combined` | 1,297.2 | 770.9 | **1.62×** | 919.8 | 65.2 | 51.1 |
| ResNet-18 | TensorRT | `standard` | 1,841.7 | 543.0 | 1.00× | 396.5 | 0.0 | 0.0 |
| ResNet-18 | TensorRT | `preprocess_only` | 796.9 | 1,254.8 | **2.31×** | 415.7 | 65.5 | 0.0 |
| ResNet-18 | TensorRT | `postprocess_only` | 1,866.8 | 535.7 | 0.99× | 397.0 | 0.0 | 50.5 |
| ResNet-18 | TensorRT | `combined` | 785.6 | **1,272.8** | **2.34×** | 414.9 | 62.8 | 51.1 |
| ResNet-50 | PyTorch | `standard` | 2,998.2 | 333.5 | 1.00× | 1,983.7 | 0.0 | 0.0 |
| ResNet-50 | PyTorch | `preprocess_only` | 2,335.6 | 428.2 | **1.28×** | 1,988.7 | 63.9 | 0.0 |
| ResNet-50 | PyTorch | `postprocess_only` | 3,049.2 | 328.0 | 0.98× | 1,980.0 | 0.0 | 54.5 |
| ResNet-50 | PyTorch | `combined` | 2,357.2 | 424.2 | **1.27×** | 1,982.6 | 62.7 | 52.1 |
| ResNet-50 | ORT CUDA | `standard` | 3,362.4 | 297.4 | 1.00× | 2,350.7 | 0.0 | 0.0 |
| ResNet-50 | ORT CUDA | `preprocess_only` | 2,648.1 | 377.6 | **1.27×** | 2,355.9 | 64.4 | 0.0 |
| ResNet-50 | ORT CUDA | `postprocess_only` | 3,413.6 | 292.9 | 0.98× | 2,346.0 | 0.0 | 54.0 |
| ResNet-50 | ORT CUDA | `combined` | 2,677.9 | 373.4 | **1.26×** | 2,358.3 | 64.3 | 56.2 |
| ResNet-50 | TensorRT | `standard` | 2,316.7 | 431.6 | 1.00× | 986.5 | 0.0 | 0.0 |
| ResNet-50 | TensorRT | `preprocess_only` | 1,350.7 | **740.4** | **1.72×** | 1,006.2 | 64.8 | 0.0 |
| ResNet-50 | TensorRT | `postprocess_only` | 2,345.9 | 426.3 | 0.99× | 997.0 | 0.0 | 60.9 |
| ResNet-50 | TensorRT | `combined` | 1,464.4 | 682.9 | **1.58×** | 1,008.7 | 63.8 | 130.0* |

*\*Honest note:* ResNet-50 TensorRT `combined` measured `postprocess_ms_p50 = 130.0 ms` (vs `60.9 ms` in `postprocess_only`), explaining why `preprocess_only` (`740.4 img/s`, `1.72×`) beat `combined` (`682.9 img/s`, `1.58×`). `postprocess_only` alone is `0.95×–0.99×` across all 6 model/backend pairs on BS=32 ImageNetV2 because `C=1,000` logits (`4 KB/img`) are tiny relative to the `torch.isfinite().all().item()` host sync (`0.2776 ms`/call).

![Three-backend throughput](charts/phase-11-4-2/01_three_backend_throughput.png)
![Preprocessing acceleration](charts/phase-11-4-2/03_preprocessing_acceleration.png)
![Postprocessing acceleration](charts/phase-11-4-2/04_postprocessing_acceleration.png)

---

## 3. Worker Concurrency Benchmarks (`c = 1, 8, 16, 32`)

| Model | Backend | `c` | Std RPS | Pre RPS | Post RPS | Comb RPS | Comb/Std | Comb P50 / P95 / P99 (ms) | Sampled GPU Telemetry |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| ResNet-18 | PyTorch | 1 | 84.9 | 98.3 | 80.4 | 80.8 | 0.95× | 11.2 / 17.9 / 17.9 | 10% util, 2220 MHz, 22.9 W, 48 °C |
| ResNet-18 | PyTorch | 8 | 239.8 | 655.3 | 365.3 | 561.6 | **2.34×** | 12.6 / 16.4 / 16.6 | 15% util, 2220 MHz, 23.4 W, 48 °C |
| ResNet-18 | PyTorch | 16 | 378.0 | 781.9 | 500.6 | 785.4 | **2.08×** | 18.5 / 20.3 / 20.7 | 15% util, 2220 MHz, 24.4 W, 43 °C |
| ResNet-18 | PyTorch | 32 | 601.4 | 903.3 | 642.2 | **944.3** | **1.57×** | 29.2 / 35.6 / 36.2 | 42% util, 2220 MHz, 26.5 W, 43 °C |
| ResNet-18 | ORT CUDA | 1 | 77.6 | 77.3 | 73.4 | 73.5 | 0.95× | 12.8 / 18.9 / 18.9 | 31% util, 2265 MHz, 28.9 W, 46 °C |
| ResNet-18 | ORT CUDA | 8 | 212.0 | 411.6 | 313.3 | 429.8 | **2.03×** | 17.0 / 20.1 / 20.4 | 31% util, 2265 MHz, 29.1 W, 44 °C |
| ResNet-18 | ORT CUDA | 16 | 297.4 | 536.4 | 378.8 | 542.9 | **1.83×** | 27.2 / 31.0 / 31.8 | 18% util, 2265 MHz, 29.4 W, 44 °C |
| ResNet-18 | ORT CUDA | 32 | 274.0 | 665.2 | 390.5 | **603.5** | **2.20×** | 50.2 / 51.6 / 52.0 | 75% util, 1815 MHz, 29.8 W, 49 °C |
| ResNet-18 | TensorRT | 1 | 111.7 | 120.8 | 105.3 | 125.8 | **1.13×** | 7.8 / 8.5 / 8.5 | 19% util, 1530 MHz, 15.3 W, 42 °C |
| ResNet-18 | TensorRT | 8 | 393.3 | 556.9 | 368.6 | 588.2 | **1.50×** | 12.0 / 15.5 / 15.7 | 21% util, 1530 MHz, 15.6 W, 42 °C |
| ResNet-18 | TensorRT | 16 | 473.8 | 762.2 | 400.7 | 750.0 | **1.58×** | 19.3 / 21.5 / 21.9 | 21% util, 1530 MHz, 16.3 W, 41 °C |
| ResNet-18 | TensorRT | 32 | 454.9 | 836.6 | 380.5 | **871.0** | **1.91×** | 34.0 / 36.7 / 37.0 | 40% util, 1530 MHz, 17.6 W, 41 °C |
| ResNet-50 | PyTorch | 1 | 44.4 | 47.8 | 52.3 | 50.1 | 1.13× | 18.6 / 29.4 / 29.4 | 17% util, 2580 MHz, 42.9 W, 47 °C |
| ResNet-50 | PyTorch | 8 | 207.5 | 266.0 | 278.8 | 368.2 | **1.77×** | 20.3 / 22.7 / 23.0 | 17% util, 2580 MHz, 42.0 W, 47 °C |
| ResNet-50 | PyTorch | 16 | 285.4 | 333.3 | 343.7 | 429.9 | **1.51×** | 34.5 / 38.9 / 39.1 | 52% util, 2580 MHz, 38.8 W, 47 °C |
| ResNet-50 | PyTorch | 32 | 346.5 | 437.7 | 325.6 | 434.7 | **1.25×** | 70.2 / 76.8 / 77.1 | 81% util, 2580 MHz, 48.7 W, 56 °C |
| ResNet-50 | ORT CUDA | 1 | 60.3 | 61.2 | 55.8 | 60.0 | 0.99× | 16.3 / 19.2 / 19.2 | 40% util, 2580 MHz, 50.0 W, 56 °C |
| ResNet-50 | ORT CUDA | 8 | 189.2 | 303.8 | 243.0 | 295.3 | **1.56×** | 25.8 / 26.9 / 27.5 | 30% util, 2580 MHz, 49.0 W, 49 °C |
| ResNet-50 | ORT CUDA | 16 | 241.9 | 341.7 | 266.4 | 333.7 | **1.38×** | 46.3 / 47.9 / 48.2 | 47% util, 2580 MHz, 50.3 W, 49 °C |
| ResNet-50 | ORT CUDA | 32 | 270.2 | 364.9 | 270.3 | 359.7 | **1.33×** | 86.2 / 87.6 / 87.8 | 70% util, 2580 MHz, 53.8 W, 60 °C |
| ResNet-50 | TensorRT | 1 | 91.2 | 102.2 | 79.2 | 88.1 | 0.97× | 10.4 / 17.8 / 17.8 | 20% util, 2490 MHz, 39.1 W, 50 °C |
| ResNet-50 | TensorRT | 8 | 340.6 | 503.2 | 317.2 | 496.1 | **1.46×** | 14.8 / 17.4 / 17.7 | 20% util, 2580 MHz, 39.1 W, 50 °C |
| ResNet-50 | TensorRT | 16 | 362.0 | 619.3 | 356.6 | 614.0 | **1.70×** | 24.5 / 25.2 / 25.5 | 23% util, 2580 MHz, 41.9 W, 45 °C |
| ResNet-50 | TensorRT | 32 | 385.9 | **666.5** | 398.3 | **656.0** | **1.70×** | 46.2 / 47.5 / 47.8 | 42% util, 2580 MHz, 44.6 W, 45 °C |

**Key Observations:**
- **ResNet-18 `c=32`:** PyTorch `combined` (`944.3 RPS`, `29.2 ms` P50) slightly edged TensorRT (`871.0 RPS`, `34.0 ms` P50) here while TensorRT ran at a lower laptop boost clock (`1530 MHz / 17.6 W` vs PyTorch `2220 MHz / 26.5 W`). On ImageNetV2 BS=32 (where GPU stayed active across consecutive batches), **TensorRT was fastest** (`1,272.8 img/s`, `2.34×`).
- **ResNet-50 `c=32`:** **TensorRT dominated** at `656.0 RPS` (`666.5` `preprocess_only`, `46.2 ms` P50) vs PyTorch `434.7 RPS` (`70.2 ms`) and ORT `DEFAULT` `359.7 RPS` (`86.2 ms`).
- **ORT CUDA `DEFAULT` fallback:** `nsys` confirmed `implicit_convolve_sgemm` (`33.1%`) and `precomputed_convolve_sgemm` (`25.3%`) matching ORT's `OP Conv(...) running in Fallback mode` warning, which explains why ORT `DEFAULT` trailed PyTorch and TensorRT while still gaining `1.33×–2.20×` from native preprocessing/combined execution.

![Standard vs Native](charts/phase-11-4-2/02_standard_vs_native.png)
![Latency vs concurrency](charts/phase-11-4-2/07_latency_vs_concurrency.png)
![P95 P99 latency](charts/phase-11-4-2/08_p95_p99_latency.png)
![GPU utilization](charts/phase-11-4-2/09_gpu_utilization.png)

---

## 4. Memory Breakdown & 20-Cycle Load/Unload Leak Audit

| Backend | Cycle 1 Alloc (MiB) | Cycle 20 Alloc (MiB) | Alloc Drift | Cycle 1 Free (MiB) | Cycle 20 Free (MiB) | Free Drift |
|---|---:|---:|---:|---:|---:|---:|
| PyTorch CUDA | 0.00 | 0.00 | **`+0.00 MiB`** | 7,072.0 | 7,072.0 | **`+0.0 MiB`** |
| ORT CUDA | 0.00 | 0.00 | **`+0.00 MiB`** | 7,056.0 | 7,056.0 | **`+0.0 MiB`** |
| TensorRT 11.5 | 0.00 | 0.00 | **`+0.00 MiB`** | 7,048.0 | 7,048.0 | **`+0.0 MiB`** |

Post-benchmark idle telemetry: `P5`, `660 MHz` SM, `810 MHz` mem, `33 °C`, `4.46 W`, `1%` util, `1,123 MiB` used.

![Memory by backend](charts/phase-11-4-2/06_memory_by_backend.png)
![Workspace memory overhead](charts/phase-11-4-2/11_workspace_memory_overhead.png)
![20-cycle memory drift](charts/phase-11-4-2/12_load_unload_memory_drift.png)
