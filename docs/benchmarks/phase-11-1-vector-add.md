# Phase 11.1 Benchmark Results — FP32 `vector_add` (`sm_89`)

Measured on **NVIDIA GeForce RTX 4060 Laptop GPU** (`sm_89`, `8,187.5 MiB` VRAM, warp `32`), **Ryzen 7 7435HS**, WSL2 Ubuntu 26.04.1, CUDA Toolkit `13.2.86`, `g++-14` `14.3.0`, PyTorch `2.15.0+cu132`, warmup `10`, repeats `30` (`15` at `N=25M`).

Formula for useful memory traffic (FP32, 2 reads + 1 write): `3 * N * 4 = 12 * N` bytes.
- Decimal **GB/s** divides by `10^9` B/s.
- Binary **GiB/s** divides by `2^30` B/s.

All charts in [`docs/benchmarks/charts/phase-11/`](charts/phase-11/) are generated directly from `benchmarks/results/phase-11/vector_add_bench.json` (gitignored raw dump).

## 1. End-to-End & Kernel-Only Comparison (`block_size = 256`)

| `N` | NumPy CPU med (P95) | C++17 CPU med | CUDA One-Shot E2E | CUDA Workspace E2E | CUDA Kernel-Only (P95) | Effective BW (GB/s / GiB/s) | PyTorch CUDA Kernel | PyTorch E2E (alloc) | Max Abs Err |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1K` | `0.0010 ms` (`0.0012`) | `0.0003 ms` | `1.3747 ms` | `0.1855 ms` | `0.0133 ms` (`0.0223`) | `0.9` / `0.8` | `0.0549 ms` | `0.3330 ms` | `0.00e+00` |
| `10K` | `0.0040 ms` (`0.0071`) | `0.0022 ms` | `1.5643 ms` | `0.2426 ms` | `0.0492 ms` (`0.0830`) | `2.4` / `2.3` | `0.0788 ms` | `0.3025 ms` | `0.00e+00` |
| `100K` | `0.0200 ms` (`0.0239`) | `0.0191 ms` | `2.1140 ms` | `0.3657 ms` | `0.0113 ms` (`0.0399`) | `106.5` / `99.2` | `0.0693 ms` | `0.6043 ms` | `0.00e+00` |
| `1M` | `0.2641 ms` (`0.3805`) | `0.3109 ms` | `5.0520 ms` | `1.6832 ms` | `0.0226 ms` (`0.0647`) | **`531.5` / `495.0`** *(L2)* | `0.0148 ms` | `1.7151 ms` | `0.00e+00` |
| `5M` | `2.7527 ms` (`3.4272`) | `2.8133 ms` | `12.3136 ms` | `7.6647 ms` | `0.3347 ms` (`0.3816`) | `179.3` / `167.0` | `0.3215 ms` | `8.2449 ms` | `0.00e+00` |
| `10M` | `7.5522 ms` (`8.2442`) | `8.4564 ms` | `24.2777 ms` | `18.2293 ms` | `0.5453 ms` (`0.6451`) | `220.1` / `205.0` | `0.5841 ms` | `14.7199 ms` | `0.00e+00` |
| `25M` | `19.6798 ms` (`21.2013`) | `21.5942 ms` | `57.7739 ms` | `46.2069 ms` | `1.3690 ms` (`1.5502`) | `219.1` / `204.1` | `1.3425 ms` | `112.8065 ms` | `0.00e+00` |

## 2. Stage Breakdown — One-Shot vs Reusable Workspace (`ms` median)

| `N` | One-Shot Alloc | One-Shot H2D | One-Shot Kernel | One-Shot D2H | One-Shot Free | WS H2D | WS Kernel | WS D2H | Py Binding OH (WS) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1K` | `0.6110` | `0.0358` | `0.0179` | `0.0813` | `0.3969` | `0.0241` | `0.0154` | `0.0593` | `0.0097` |
| `10K` | `0.6337` | `0.0987` | `0.0800` | `0.1232` | `0.3879` | `0.0502` | `0.0168` | `0.0763` | `0.0095` |
| `100K` | `0.7740` | `0.1780` | `0.0984` | `0.2164` | `0.4781` | `0.0883` | `0.0639` | `0.1578` | `0.0144` |
| `1M` | `1.9184` | `1.0212` | `0.0775` | `0.5730` | `1.1797` | `0.9095` | `0.0767` | `0.6373` | `0.0241` |
| `5M` | `2.1262` | `4.8180` | `0.2357` | `2.5575` | `1.3819` | `4.7475` | `0.3196` | `2.5297` | `0.0427` |
| `10M` | `2.1657` | `9.3131` | `0.5286` | `7.9948` | `1.6073` | `9.1847` | `0.6660` | `7.9186` | `0.0917` |
| `25M` | `4.2181` | `22.4708` | `1.4959` | `20.4145` | `3.3859` | `22.7162` | `1.3914` | `21.4772` | `0.0992` |

## 3. Block-Size Sweep (Kernel-Only CUDA Events)

| `block_size` | `N=1M` med (CV) / BW | `N=10M` med (CV) / BW | `N=25M` med (CV) / BW |
|---:|---:|---:|---:|
| `64` | `0.0470 ms` (`0.528`) / `255.1 GB/s` | `0.5432 ms` (`0.114`) / `220.9 GB/s` | `1.7930 ms` (`0.049`) / `167.3 GB/s` |
| `128` | `0.0333 ms` (`0.593`) / `360.6 GB/s` | `0.5324 ms` (`0.123`) / `225.4 GB/s` | `1.7787 ms` (`0.026`) / `168.7 GB/s` |
| `256` | **`0.0215 ms`** (`0.212`) / **`558.0 GB/s`** | `0.5325 ms` (`0.123`) / `225.4 GB/s` | `1.7971 ms` (`0.056`) / `166.9 GB/s` |
| `512` | `0.0234 ms` (`0.192`) / `513.0 GB/s` | **`0.5192 ms`** (`0.040`) / **`231.1 GB/s`** | **`1.2687 ms`** (`0.023`) / **`236.5 GB/s`** |
| `1024` | `0.0420 ms` (`0.190`) / `285.8 GB/s` | `0.5416 ms` (`0.118`) / `221.5 GB/s` | `1.2738 ms` (`0.016`) / `235.5 GB/s` |

## 4. Key Takeaways
- **No host-to-host CPU/GPU crossover up to `25M` elements:** Non-pinned H2D + D2H transfers (`~44 ms` at `25M`) dominate the `~1.37 ms` kernel by >`30x`, so NumPy (`19.68 ms`) and C++17 CPU (`21.59 ms`) beat both reusable-buffer CUDA (`46.21 ms`) and PyTorch allocating E2E (`112.81 ms`).
- **L2 vs GDDR6 regime:** `1M` (`12 MB`) fits inside RTX 4060's L2 cache (`558.0 GB/s` @ `bs=256`); `10M–25M` (`120–300 MB`) stream from GDDR6 VRAM (`236.5 GB/s` / `220.2 GiB/s` @ `bs=512`, ~`92%` of nominal ~`256 GB/s` peak).
- **Optimal observed block size:** `512` threads/block for large GDDR6-bound vectors (`10M`, `25M`, lowest CV `0.023–0.040`); `256` for L2-resident `1M`.
- **Nsight Systems trace (`test_vector_add_cpp`):** `130` `vector_add_kernel` instances at `1.31 µs` median (`1.25–1.54 µs`), `260` H2D copies (`0.70 µs` med), `130` D2H copies (`2.27 µs` med).
- **Reusable buffers eliminate `cudaMalloc`/`cudaFree`:** Saves `~7.6 ms` at `25M` (`4.22 + 3.39 ms`) and `~1.0 ms` at `1K` (`0.61 + 0.40 ms`).
