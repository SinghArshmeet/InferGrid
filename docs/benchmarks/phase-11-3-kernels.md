# Phase 11.3 Benchmark Report — Advanced CUDA Kernels

**Hardware & Software Environment**
- GPU: NVIDIA GeForce RTX 4060 Laptop GPU (`sm_89`, `8,188 MiB` VRAM, `24 MB` L2 cache, datasheet DRAM ~`256 GB/s`)
- PyTorch: `2.15.0+cu132`, CUDA Toolkit: `13.2`, cuBLAS: `13.4.1.3`, C++17 (`gcc-14` / `nvcc`), Python `3.12.16`
- Precision policy: **strict IEEE FP32 (`allow_tf32 = False`, `CUBLAS_PEDANTIC_MATH`)** across all GEMM, softmax, Top-K, and evaluation comparisons
- Methodology: GPU warmed before timing (`25 × 2048²` FP32 GEMMs), alternating randomized execution order per trial, `5` trials × `30` reps (bounded reps for `2048²`/`4096²` GEMM and huge `N` naive reduction), `nvidia-smi` clocks/P-state/temp/power logged throughout.
- Note on laptop GPU clocks: `nvidia-smi` recorded `P8 (210/405 MHz)` pre-warmup, `P0` immediately after warmup, `P4 (1005/8001 MHz)` at the end of `kernels_bench.json`, and `P5 (270 MHz)` vs `P0 (1890 MHz)` between the ResNet-18 and ResNet-50 ImageNetV2 runs. Laptop GPUs dynamically downclock within milliseconds during host sync gaps; these transitions are reported transparently rather than hidden.
- Raw JSON artifacts are stored in gitignored `benchmarks/results/phase-11-3/`. All 15 PNG + SVG charts in [charts/phase-11-3/](charts/phase-11-3/) were generated strictly from measured JSON data by [plot_phase113.py](../../../scripts/plot_phase113.py).

---

## 1. Parallel FP32 Reductions (Sum & Max)

Implementation: [reduce.cu](../../../native/cuda/reduce.cu) | Wrapper: [reduce.py](../../../engine/native/reduce.py)

| N (FP32) | Bytes | Naive (ms) | SharedTree (ms) | WarpShuffle (ms) | Hierarchical (ms) | Hier Eff. BW (GB/s) | PyTorch Sum (ms) | PyTorch BW (GB/s) | NumPy CPU (ms) | CPU FP64 (ms) | Hier Rel. Err vs FP64 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 4 KB | 0.0299 | — | 0.0539 | 0.0355 | 0.1 | 0.0371 | 0.1 | 0.0529 | 0.2440 | `5.98e-08` |
| 16,384 | 64 KB | 0.0322 | — | 0.0300 | 0.0330 | 2.0 | 0.0262 | 2.5 | 0.0457 | 0.3283 | `6.18e-07` |
| 262,144 | 1 MB | 0.0504 | — | 0.0450 | 0.0293 | 35.8 | 0.0378 | 27.8 | 0.1317 | 0.6292 | `7.79e-08` |
| 1,000,000 | 4 MB | 0.0770 | — | 0.0479 | 0.0293 | 136.3 | 0.0363 | 110.2 | 0.3775 | 1.6331 | `9.12e-08` |
| 4,194,304 | 16 MB | 0.2648 | — | 0.0892 | **0.0396** | **423.4** *(L2)* | 0.0784 | 214.1 | 1.4090 | 5.7511 | `1.01e-06` |
| 16,777,216 | 64 MB | 0.7893 | — | 0.2979 | 0.3070 | 218.6 *(DRAM)* | **0.2752** | **243.9** | 5.4822 | 21.6293 | `4.91e-07` |
| 25,000,000 | 100 MB | 1.1583 | — | 0.4443 | 0.4472 | 223.6 *(DRAM)* | **0.4085** | **244.8** | 8.6636 | 32.2721 | `1.06e-06` |

*(Full `shared_tree` and E2E PCIe numbers are plotted in Charts 01–04. E2E `reduce_cuda` at `N=25M` is `21.496 ms`, of which `16.015 ms` is H2D PCIe transfer.)*

**Key Findings**
- **L2 vs DRAM cliff:** At `N = 4.19M` (`16 MB < 24 MB` L2), `hierarchical` hits `423.4 GB/s` — **6.7× faster than naive** and **2.0× faster than PyTorch CUDA**. Above L2 (`64–100 MB`), throughput drops cleanly to physical GDDR6 bandwidth: `hierarchical` achieves **`223.6 GB/s` (`87.3%` of datasheet `256 GB/s`)**, while PyTorch CUDA's vectorized reduction reaches **`244.8 GB/s` (`95.6%`)**. We report honestly that PyTorch wins on DRAM-bound reductions.
- **Block-size sweep:** At `N = 25M`, `hierarchical` peaks at **`block_size = 512` (`0.4114 ms`, `243.1 GB/s`)**, matching PyTorch's `0.4085 ms` within `<1%`, whereas `warp_shuffle` degrades at `block_size = 1024` (`0.7259 ms`, `137.8 GB/s`) due to excessive block launches and second-stage reduction pressure.
- **Max accuracy:** `max_abs_err = 0.00e+00` across all sizes vs CPU FP64.

Charts: `01_reduction_latency`, `02_reduction_bandwidth`, `03_reduction_block_sweep`, `04_reduction_error`

---

## 2. FP32 Row-Major GEMM (Strict IEEE FP32, TF32 OFF)

Implementation: [gemm.cu](../../../native/cuda/gemm.cu) | Wrapper: [gemm.py](../../../engine/native/gemm.py)

| Shape (M×N×K) | Role | Min AI (FLOP/B) | Naive (GF/s) | Tiled 8 | Tiled 16 | Tiled 32 | Reg-Blocked (64×64) | cuBLAS Pedantic | PyTorch CUDA FP32 | NumPy CPU | PyTorch CPU |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128×128×128 | square | 21.3 | 228.3 | 156.4 | 106.9 | 132.6 | 196.0 | 86.3 | 27.6 | 3.0 | 0.4 |
| 256×256×256 | square | 42.7 | 826.8 | 651.5 | 749.0 | 684.2 | **1,340.9** | 770.1 | 717.0 | 1.8 | 2.8 |
| 512×512×512 | square | 85.3 | 939.4 | 692.1 | 823.6 | 793.1 | 3,721.0 | **5,328.1** | 3,813.0 | 21.1 | 19.4 |
| 1024×1024×1024 | square | 170.7 | 970.7 | 709.8 | 854.6 | 826.7 | 4,462.5 | **8,535.4** | 8,435.8 | 31.6 | 108.1 |
| 2048×2048×2048 | square | 341.3 | 984.3 | 710.9 | 860.7 | 828.7 | 4,753.8 | 9,365.4 | **9,431.3** | 101.2 | 231.3 |
| 4096×4096×4096 | square | 682.7 | 808.0 | 472.2 | 862.5 | 784.0 | 4,437.5 | 9,089.7 | **9,364.0** | — | — |
| 32×1000×512 | `resnet18_fc` | 14.6 | 722.3 | 655.1 | 654.4 | 495.4 | 955.2 | **1,035.6** | 612.4 | 2.1 | 1.9 |
| 32×1000×2048 | `resnet50_fc` | 15.3 | 676.2 | 673.1 | 664.3 | 535.1 | 985.5 | 1,538.3 | **1,603.8** | 3.4 | 13.0 |
| 1×1000×2048 | `bs1_resnet50_fc` | 0.50 | 39.4 | 68.3 | 35.8 | 16.9 | 31.8 | **85.3** | 58.3 | 0.4 | 7.6 |
| 128×512×1024 | `rect_mlp` | 46.5 | 570.5 | 438.1 | 703.6 | 436.2 | 1,305.6 | **2,818.8** | 1,594.5 | 5.9 | 44.1 |

**Key Findings**
- **Register blocking delivers the real jump:** At `2048³`, basic shared-memory tiling (`860.7 GFLOP/s`) is actually slightly *slower* than coalesced naive (`984.3 GFLOP/s`) because Ada L1/L2 already caches `A`/`B` tiles while `__syncthreads()` adds barrier stalls with only `1×1` output reuse per thread. Adding `4×4` thread register blocking jumps to **`4,753.8 GFLOP/s` (`4.83×` vs naive, `50.8%` of cuBLAS pedantic FP32)**. At `4096³`, register blocking achieves **`4,437.5 GFLOP/s` (`5.49×` vs naive, `48.8%` of cuBLAS)**.
- **Memory-bound GEMV limitation:** On `1×1000×2048` (`AI = 0.50 FLOP/B`), `register_blocked` (`31.8 GFLOP/s`) underperforms `tiled_8` (`68.3`), `naive` (`39.4`), and `cublas` (`85.3`) because `64×64` thread blocks waste `63/64` rows on `M = 1`.
- **Small-matrix launch overhead:** At `128³`–`256³`, custom kernels exceed cuBLAS/PyTorch because cuBLAS library dispatch overhead dominates microsecond kernels.
- **Bitwise FMA verification:** Max absolute error vs `cublas_pedantic_fp32` is `<= 1.0e-4` across all shapes. Notably, at `2048³` and `4096³` all custom kernels match cuBLAS **`0.0e+00`** (confirmed non-zero norm `30,900.86`, `cb - np = 1.45e-4`): cuBLAS selects a sequential-K `ampere_sgemm` kernel for those shapes whereas at `512³`/`1024³` it selects a split-K path (`cublasLt::splitKreduce_kernel`, directly observed in `nsys`), introducing `3.1e-5`–`6.5e-5` rounding differences.

Charts: `05_gemm_gflops_square`, `06_gemm_tile_sensitivity`, `07_gemm_rectangular`, `08_gemm_roofline`

---

## 3. Batched Softmax & Fused Softmax + Top-K

Implementation: [postprocess.cu](../../../native/cuda/postprocess.cu) | Wrapper: [postprocess.py](../../../engine/native/postprocess.py)

### Softmax (`B=32`, resident kernel median latency in ms)

| Classes C | MultiStage (3 launches) | SharedMem | WarpShuffle | FusedOnline (1 pass) | PyTorch CUDA | FusedOnline Max Abs Err vs FP64 |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.0462 | — | 0.0137 | **0.0129** | 0.0211 | `1.19e-07` |
| 100 | 0.0437 | — | 0.0174 | **0.0143** | 0.0226 | `1.19e-07` |
| 1,000 | 0.0402 | — | **0.0133** | 0.0143 | 0.0248 | `1.19e-07` |
| 1,024 | 0.0403 | — | **0.0137** | 0.0143 | 0.0255 | `1.19e-07` |
| 4,096 | 0.0453 | — | **0.0165** | 0.0173 | 0.0245 | `1.79e-07` |
| 10,000 | 0.0512 | — | 0.0387 | 0.0275 | **0.0257** | `1.19e-07` |

*(Row-sum max errors are `<= 2.98e-07` across all configurations.)*

### Top-K & Fused Softmax+Top-K (`B=32`, resident kernel median ms)

| Config (B, C, K) | PyTorch SM+TopK (2 launches) | Separate CUDA (2 launches) | Fused CUDA (1 launch, 0 inter. B) | Top-K Logits Only (1 launch) | Speedup vs PyTorch |
|---|---:|---:|---:|---:|---:|
| (32, 1000, 1) | 0.0600 | 0.0195 | **0.0143** | 0.0092 | **4.20×** |
| (32, 1000, 5) | 0.0750 | 0.0328 | **0.0266** | 0.0215 | **2.82×** |
| (32, 1000, 10) | 0.0837 | 0.0543 | **0.0502** | 0.0440 | **1.67×** |
| (32, 4096, 5) | 0.1546 | 0.0768 | **0.0553** | 0.0451 | **2.80×** |
| (32, 10000, 5) | 0.3977 | 0.1423 | **0.1188** | 0.0952 | **3.35×** |

Notice how `O(K²)` `s_picked` exclusion scanning scales linearly-to-quadratically with `K`: `fused_cuda` widens its lead at `K=1` (`4.20×`) and narrows toward `K=10` (`1.67×`). At `B=32, C=10000, K=5`, standalone E2E `fused_cuda` (`1.084 ms`) beats `separate_cuda` (`3.017 ms`) by **`2.78×`** by avoiding the `[32, 10000]` FP32 intermediate allocation (`1.28 MB`).

Charts: `09_softmax_latency_by_c`, `10_softmax_latency_by_b`, `11_softmax_error`, `12_topk_fused_vs_separate`, `13_topk_traffic_and_launches`

---

## 4. Nsight Systems (`nsys`) Trace Summary

Captured via `$HOME/opt/cuda-13.2/bin/nsys profile --stats=true ./native/build/test_phase113_cpp` (temporary `.nsys-rep` / `.sqlite` removed after stats extraction):
- Verified actual cuBLAS kernel selection: `ampere_sgemm_64x32_sliced1x4_nn` and `cublasLt::splitKreduce_kernel<32,16,...>`.
- Verified all custom kernels executed with expected launch counts (e.g., `reduce_warp_shuffle_kernel`, `reduce_grid_stride_kernel`, `gemm_reg_blocked_kernel`, `softmax_*`, `topk_or_fused_kernel`).
- Observed `100` H2D copies (`0.660 MB`, `126.2 µs` total) and `97` D2H copies (`0.370 MB`, `221.3 µs` total) across the standalone C++ test binary.
- `ncu` (Nsight Compute) remains blocked by Windows GPU performance-counter permissions (`ERR_NVGPUCTRPERM`); Windows security settings were **not** modified.

---

## 5. Paired ImageNetV2 Postprocessing Evaluation (`1,000` Unique Samples, 5 Alternating Trials)

Script: [eval_phase113_imagenetv2.py](../../../scripts/eval_phase113_imagenetv2.py) | `batch_size = 32`, strict FP32 (`TF32 = False`), paired pre-cached logits eliminating JPEG decode jitter.

| Model (Fwd Infer ms) | Method | Kernel (ms) | Total (ms) | Throughput (img/s) | D2H Bytes | Top-1 / Top-5 Acc | Exact Agree (T1 / T5) | Max Prob Err vs FP64 | Post-Run SMI |
|---|---|---:|---:|---:|---:|---|---|---:|---|
| **ResNet-18** (`1,259.22 ms`) | PyTorch SM+Top5 | 7.03 | 16.10 | 62,099 | 60,000 B | 58.20% / 79.10% | 100% / 100% | `5.36e-07` | P5 (270 MHz) |
| | CUDA SM + CPU Top5 | 4.15 | 126.22 | 7,923 | 4,000,000 B | 58.20% / 79.10% | 100% / 100% | `2.98e-07` | |
| | Separate CUDA | 2.58 | 15.03 | 66,519 | 60,000 B | 58.20% / 79.10% | 100% / 100% | `2.98e-07` | |
| | **Fused CUDA** | **1.96** | **14.98** | **66,773** | **60,000 B** | 58.20% / 79.10% | **100% / 100%** | **`2.98e-07`** | |
| | Top-5 Logits Only | 1.44 | 13.68 | 73,107 | 60,000 B | 58.20% / 79.10% | 100% / 100% | — | |
| **ResNet-50** (`2,257.60 ms`) | PyTorch SM+Top5 | 6.83 | 17.09 | 58,516 | 60,000 B | 71.10% / 88.40% | 100% / 100% | `2.38e-07` | P0 (1890 MHz) |
| | CUDA SM + CPU Top5 | 2.73 | 102.43 | 9,762 | 4,000,000 B | 71.10% / 88.40% | 100% / 100% | `1.79e-07` | |
| | Separate CUDA | 2.16 | 11.83 | 84,517 | 60,000 B | 71.10% / 88.40% | 100% / 100% | `1.79e-07` | |
| | **Fused CUDA** | **1.11** | **10.85** | **92,175** | **60,000 B** | 71.10% / 88.40% | **100% / 100%** | **`1.79e-07`** | |
| | Top-5 Logits Only | 0.80 | 10.88 | 91,900 | 60,000 B | 71.10% / 88.40% | 100% / 100% | — | |

**Amdahl's Law Reality Check**
- Fused CUDA postprocessing achieves **`3.59×` (R18) / `6.15×` (R50) faster kernels** than PyTorch and **`8.43×` / `9.44×` faster total** than full-softmax D2H + CPU Top-5, cutting D2H bytes by **`66.7×`** (`4.0 MB → 60 KB`).
- Relative to full model forward inference (`1,259 ms` R18 / `2,258 ms` R50), PyTorch's GPU postprocessing is only **`0.56%` (R18) / `0.30%` (R50)** of GPU forward time — so fusing postprocessing is a huge win against *naive CPU-side sorting/full-prob transfer* (`10.0%` / `4.5%` of forward time saved), while modest against an already GPU-resident PyTorch Top-K baseline (`0.4%` / `0.25%` of forward time).
- Exact accuracy & agreement: **`100.00%` Top-1 AND Top-5 agreement** on all `1,000` samples across both models, with strictly lower max probability error than PyTorch (`2.98e-7` vs `5.36e-7` R18; `1.79e-7` vs `2.38e-7` R50).

Charts: `14_imagenetv2_postproc_latency`, `15_imagenetv2_agreement_accuracy`

---

## 6. Phase 11.3.1 Deep-Dive Verification Addenda

### 6.1 `tiled_16` vs `naive` GEMM (`ptxas` Evidence, `sm_89`)
Compiled with `nvcc -O3 -arch=sm_89 -Xptxas=-v`: **0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads** across *all* Phase 11.3 kernels (`gemm.cu`, `reduce.cu`, `postprocess.cu`).

| Kernel | Regs / Thread | Barriers | Shared Mem | `2048³` GFLOP/s |
|---|---:|---:|---:|---:|
| `gemm_naive_kernel` | 31 | 0 | 0 B | 984.3 |
| `gemm_tiled_kernel<16>` | 38 | 1 (2 `__syncthreads()`/tile) | 2,176 B | 860.7 |
| `gemm_tiled_kernel<32>` | 38 | 1 | 8,448 B | 828.7 |
| `gemm_reg_blocked_kernel<64,64,16,4,4>` | 65 | 1 | 8,320 B | **4,753.8** |

`tiled_16` trails `naive` at `2048³` **not** from register spills or lower occupancy, but from: (a) 2 `__syncthreads()` barriers per `K=16` tile (`256` block-wide barriers/output), (b) extra shared-mem load/store round-trips with only `1` output/thread reuse while Ada L1/L2 already caches coalesced naive reads, and (c) per-tile boundary predicates executed inside the K-loop.

### 6.2 Rigorous Explanation of `2048³` / `4096³` Exact `0.0e+00` Agreement vs `cublas_pedantic_fp32`
Evaluated against an **independent FP64 matrix multiply** on a `16×16` output slice without assuming identical implementations:

| Shape | `\|cuBLAS - FP64\|` | `\|reg_blocked - FP64\|` | `\|cuBLAS - naive\|` (max ULP) | `\|cuBLAS - NumPy\|` |
|---:|---:|---:|---:|---:|
| `512³` | `7.63e-06` | `1.34e-05` | `3.43e-05` (`198,859` ULP) | `2.29e-05` |
| `1024³` | `5.72e-06` | `2.48e-05` | `7.44e-05` (`2,713,411` ULP) | `2.86e-05` |
| `2048³` | `6.29e-05` | `6.29e-05` | **`0.00e+00` (`0` ULP)** | `1.49e-04` |
| `4096³` | `1.37e-04` | `1.37e-04` | **`0.00e+00` (`0` ULP)** | `3.28e-04` |

Both `cublas_pedantic_fp32` and our custom kernels differ from true FP64 arithmetic (`6.29e-5` / `1.37e-4`), proving non-trivial independent FP32 rounding, while agreeing with **each other** to `0` ULP at `2048³` and `4096³` because both perform sequential `p = 0..K-1` IEEE-754 `fmaf` accumulation. At `512³`/`1024³`, cuBLAS selects a split-K reduction (`cublasLt::splitKreduce_kernel`, confirmed in `nsys`), changing summation order and introducing `3.4e-5`–`7.4e-5` differences.

### 6.3 Fused CUDA vs Optimized GPU-Resident PyTorch References
Warm-clock, alternating 5-trial × 30-rep median kernel latencies (ms):

| Config (B, C, K) | `pt_sm_then_topk` | `pt_topk_then_lse` | `pt_logsm_topk_exp` | `cuda_separate` | **`cuda_fused`** | `cuda_topk_only` |
|---|---:|---:|---:|---:|---:|---:|
| (32, 1000, 1) | 0.0943 | 0.4273 | 0.0914 | 0.0323 | **0.0203** | 0.0188 |
| (32, 1000, 5) | 0.0852 | 0.4624 | 0.1900 | 0.0359 | **0.0240** | 0.0204 |
| (32, 1000, 10) | 0.0772 | 0.4779 | 0.1479 | 0.0379 | **0.0286** | 0.0314 |
| (32, 4096, 5) | 0.0855 | 0.3684 | 0.1327 | 0.0420 | **0.0307** | 0.0256 |
| (32, 10000, 5) | 0.6880 | 0.6125 | 0.4862 | 0.0809 | **0.0625** | 0.0573 |
| (64, 1000, 5) | 0.0997 | 0.3988 | 0.1271 | 0.0358 | **0.0236** | 0.0205 |

`cuda_fused` outperforms all three GPU-resident PyTorch formulations by **`3.55×`–`19.3×`** at `(32, 1000, 5)` and **`7.78×`–`11.0×`** at `(32, 10000, 5)`.

### 6.4 Raw Benchmark Completeness Audit
Verified directly from `benchmarks/results/phase-11-3/kernels_bench.json` and `imagenetv2_postprocess.json`:
- Reductions: `7` sizes × `8` impls × `5` trials (30 reps each; bounded `5` reps for `naive` at `16.8M`/`25M`), plus `20` block-sweep configs × `5` trials.
- GEMM: `10` shapes (`5` trials for `≤1024`, `4` for `2048`/`32×1000×2048`/`1×1000×2048`, `3` for `4096`, `1` bounded rep for `naive@4096`).
- Softmax: `27` `(B, C)` configs × `5` trials; Top-K/Fused: `17` `(B, C, K)` configs × `5` trials.
- ImageNetV2: `1,000` unique samples × `2` models × `5` methods × `5` alternating trials (`tf32_enabled = False`).

