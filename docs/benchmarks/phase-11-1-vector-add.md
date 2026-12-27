# Phase 11.1 / 11.1.1 Benchmark Results — FP32 `vector_add` (`sm_89`)

Measured on **NVIDIA GeForce RTX 4060 Laptop GPU** (`sm_89`, `8,187.5 MiB` VRAM, warp `32`), **Ryzen 7 7435HS**, WSL2 Ubuntu 26.04.1, CUDA Toolkit `13.2.86`, `g++-14` `14.3.0`, PyTorch `2.15.0+cu132`, warmup `10`, repeats `30` (`15` at `N=25M`).

**Bandwidth methodology:**
- Useful memory traffic for FP32 `C = A + B` (2 reads + 1 write): `3 * N * 4 = 12 * N` bytes.
- Decimal **GB/s** divides by `10^9` B/s; binary **GiB/s** divides by `2^30` B/s.
- **L2-cache vs physical DRAM regime:** For `N <= 1M` (`<= 12 MB` working set), arrays fit inside RTX 4060's `24 MB` L2 cache, so effective bandwidth can **exceed** physical GDDR6 bandwidth. Only `N >= 10M` (`120–300 MB` working set) reflects **DRAM-dominated** streaming bandwidth (~`220–230 GB/s` vs ~`256 GB/s` nominal GDDR6 peak).

Charts in [`docs/benchmarks/charts/phase-11/`](charts/phase-11/) are regenerated directly from `benchmarks/results/phase-11/vector_add_bench.json` (gitignored raw dump).

## 1. End-to-End & Kernel-Only Comparison (`block_size = 256`)

| `N` | NumPy CPU med (P95 / CV) | C++17 CPU med (CV) | CUDA One-Shot E2E (P95) | CUDA Workspace E2E (P95 / CV) | PyTorch WS Prealloc E2E (P95 / CV) | PyTorch Alloc Fresh-Out E2E (P95) | CUDA Kernel-Only (P95 / CV) | Effective BW (GB/s / GiB/s) | PyTorch Kernel (GB/s) | Max Err |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1K` | `0.0010` (`0.0013` / `0.17`) | `0.0003` (`0.07`) | `1.2990` (`1.6371`) | `0.3447` (`0.5559` / `0.44`) | `0.2718` (`0.4196` / `0.51`) | `0.6310` (`0.8267`) | `0.0604` (`0.0850` / `0.54`) | `0.2` / `0.2` | `0.1496` (`0.1`) | `0.00e+00` |
| `10K` | `0.0037` (`0.0043` / `0.11`) | `0.0021` (`0.13`) | `1.3301` (`2.1588`) | `0.1650` (`0.3215` / `0.31`) | `0.1977` (`0.3441` / `0.26`) | `0.2602` (`0.4275`) | `0.0111` (`0.0238` / `0.44`) | `10.8` / `10.1` | `0.0421` (`2.9`) | `0.00e+00` |
| `100K` | `0.0198` (`0.0235` / `0.20`) | `0.0196` (`0.20`) | `1.4923` (`2.0220`) | `0.4704` (`0.9553` / `0.39`) | `0.4535` (`0.5490` / `0.11`) | `0.5686` (`0.8169`) | `0.0672` (`0.1136` / `0.45`) | `17.9` / `16.6` | `0.0692` (`17.3`) | `0.00e+00` |
| `1M` | `0.3028` (`0.4538` / `0.16`) | `0.4497` (`0.17`) | `5.0424` (`6.3252`) | `1.5603` (`1.8464` / `0.08`) | `1.7572` (`2.4610` / `0.16`) | `1.7736` (`2.5207`) | `0.0312` (`0.0832` / `0.65`) | `384.2` / `357.8` *(L2)* | `0.0593` (`202.3`) | `0.00e+00` |
| `5M` | `2.7556` (`3.1386` / `0.08`) | `3.0740` (`0.06`) | `11.3889` (`14.4677`) | `7.1941` (`10.9609` / `0.19`) | `7.7860` (`9.7562` / `0.11`) | `7.2259` (`8.3698`) | `0.3175` (`0.3584` / `0.07`) | `189.0` / `176.0` | `0.3292` (`182.3`) | `0.00e+00` |
| `10M` | `9.3027` (`10.8280` / `0.06`) | `9.5108` (`0.10`) | `29.9728` (`42.8216`) | `24.6442` (`31.7528` / `0.12`) | `14.4189` (`17.0646` / `0.09`) | `43.5871` (`74.3218`) | `0.5412` (`0.6575` / `0.08`) | `221.7` / `206.5` *(DRAM)* | `0.5489` (`218.6`) | `0.00e+00` |
| `25M` | `20.5766` (`24.9671` / `0.08`) | `21.8460` (`0.46`) | `56.5528` (`63.8453`) | `43.3192` (`62.4808` / `0.12`) | `34.8122` (`45.0503` / `0.10`) | `108.1210` (`144.7374`) | `1.3373` (`1.5575` / `0.05`) | `224.3` / `208.9` *(DRAM)* | `1.3230` (`226.8`) | `0.00e+00` |

*(All times in **milliseconds**.)*

## 2. Root Cause of the Phase 11.1 `112.8 ms` PyTorch E2E Anomaly at `N=25M`
Independent stage breakdown confirmed:
- `from_numpy().to(dev)` (H2D, 2× `100 MB`): **`25.89 ms`** median
- `ag + bg` (kernel): **`1.59 ms`** median
- `cg.cpu().numpy()` (fresh `100 MB` CPU tensor allocation + OS page-faulting + pageable D2H): **`122.48 ms`** median (P95 `366.96 ms`)!
- When both CPU and GPU buffers are **pre-allocated** (true apples-to-apples with `VectorAddWorkspace`), PyTorch E2E drops from `108–132 ms` → **`34.81 ms`** (`N=25M`) and `43.59 ms` → **`14.42 ms`** (`N=10M`).
- **Correction:** Phase 11.1's `46.2 ms vs 112.8 ms` comparison was *not* apples-to-apples because the timed PyTorch loop allocated a fresh `100 MB` CPU array every iteration. With matched pre-allocated buffers, PyTorch (`34.81 ms`) is slightly faster than our non-pinned `VectorAddWorkspace` (`43.32 ms`) on H2D+k+D2H, while **kernel-only DRAM bandwidth is essentially tied** (`1.3373 ms / 224.3 GB/s` custom vs `1.3230 ms / 226.8 GB/s` PyTorch — within ~`1%`).

## 3. Block-Size Sweep (Kernel-Only CUDA Events)

| `block_size` | `N=1M` med (P95 / CV) / L2 BW | `N=10M` med (P95 / CV) / DRAM BW | `N=25M` med (P95 / CV) / DRAM BW |
|---:|---:|---:|---:|
| `64` | `0.0451 ms` (`0.0572` / `0.270`) / `266.3 GB/s` | `0.5427 ms` (`0.6175` / `0.060`) / `221.1 GB/s` | `1.3527 ms` (`1.5862` / `0.053`) / `221.8 GB/s` |
| `128` | `0.0276 ms` (`0.0973` / `0.783`) / `434.0 GB/s` | `0.5268 ms` (`0.5960` / `0.050`) / `227.8 GB/s` | `1.3341 ms` (`1.5606` / `0.050`) / `224.9 GB/s` |
| `256` | `0.0276 ms` (`0.0819` / `0.600`) / `434.0 GB/s` | `0.5197 ms` (`0.5816` / `0.139`) / `230.9 GB/s` | `1.3588 ms` (`1.5022` / `0.036`) / `220.8 GB/s` |
| `512` | `0.0296 ms` (`0.0850` / `0.573`) / `405.6 GB/s` | `0.5140 ms` (`0.6042` / `0.099`) / `233.4 GB/s` | `1.3691 ms` (`1.4295` / `0.026`) / `219.1 GB/s` |
| `1024` | `0.0415 ms` (`0.1024` / `0.508`) / `289.4 GB/s` | `0.5376 ms` (`0.6461` / `0.120`) / `223.2 GB/s` | `1.3087 ms` (`1.5206` / `0.053`) / `229.2 GB/s` |

## 4. Key Takeaways
- **No host-to-host CPU/GPU crossover up to `25M` elements:** Both custom workspace (`43.32 ms`) and PyTorch pre-allocated workspace (`34.81 ms`) are slower than NumPy (`20.58 ms`) and C++17 CPU (`21.85 ms`) because PCIe transfers dominate a `0.083 FLOP/byte` elementwise kernel.
- **No single universal winner across block sizes:** On DRAM-bound `N=25M`, all block sizes `64..1024` fall tightly in **`1.31–1.37 ms` (`219–229 GB/s`)** — Phase 11.1's `1.79 ms` dip at `bs=256` was laptop clock/run variance, not an intrinsic `bs=256` defect. For L2-resident `N=1M`, `128–256` lead (`0.0276 ms`), with high relative jitter (`CV=0.51–0.78`) near WSL2 event resolution.
- **Reusable buffers eliminate `cudaMalloc`/`cudaFree`:** Saves `~13 ms` at `25M` (`56.55 -> 43.32 ms`) and `~1.0 ms` at `1K` (`1.30 -> 0.34 ms`).
- **Nsight Systems trace (`test_vector_add_cpp`):** `130` `vector_add_kernel` instances at `1.31 µs` median (`1.25–1.54 µs`), `260` H2D copies (`0.70 µs` med), `130` D2H copies (`2.27 µs` med).
