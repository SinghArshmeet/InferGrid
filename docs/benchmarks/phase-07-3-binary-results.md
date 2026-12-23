# Phase 7.3 Binary Tensor Transport Benchmark Results

- **Hardware:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM), AMD Ryzen 7 7435HS, 24 GB RAM (WSL2 Ubuntu)
- **Topology:** Isolated Uvicorn server subprocess + separate asyncio `httpx` load generator, live PostgreSQL 16 (`QueuePool` default `pool_size=5, max_overflow=10`), live Redis 7, JWT auth, deployment routing, isolated benchmark rate limit (`500,000/min`; production defaults unchanged).
- **Raw data (gitignored):** `benchmarks/results/phase-07/phase73_binary.json`
- **Script:** [bench_phase73_binary.py](../../scripts/bench_phase73_binary.py)
- **Charts:** [docs/benchmarks/charts/phase-07-3/](charts/phase-07-3/)

## 1. Codec Micro-Profile (`1×3×224×224` FP32 Input, `1×1000` FP32 Output, `N=10`)

| Metric | JSON | Binary | Improvement | Target |
|---|---:|---:|---:|---|
| Input payload bytes | `2,954,796` | **`602,112`** | **`-79.62%`** | `>= 75%` (met) |
| Output payload bytes (`1,000` logits) | `9,017` | **`4,000`** | **`-55.64%`** | — |
| Client encode mean (ms) | `99.595` | **`0.078`** | **`1,277×` faster** | — |
| Server decode / validate mean (ms) | `61.162` | **`0.134`** | **`456×` faster** | `< 2 ms` (met) |

## 2. Authenticated HTTP Modes A–E — ResNet-18 CUDA FP32

| Mode | `c` | `N` OK / Sub | Err | rps | P50 ms | P99 ms | avgBS | GPU% | Top-1 Agree | Max Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A: JSON/JSON Seq | 1 | 16 / 16 | 0 | 9.55 | 104.44 | 113.77 | 1.00 | 2.8 | 1.00 | `0.0` |
| A: JSON/JSON Seq | 4 | 16 / 16 | 0 | 8.44 | 451.33 | 710.72 | 1.00 | 12.9 | 1.00 | `0.0` |
| A: JSON/JSON Seq | 8 | 16 / 16 | 0 | 7.48 | 1028.91 | 1449.69 | 1.00 | 11.0 | 1.00 | `0.0` |
| A: JSON/JSON Seq | 16 | 15 / 32 | 17* | 0.46 | 945.88 | 32363.04 | 1.00 | 3.4 | 1.00 | `0.0` |
| A: JSON/JSON Seq | 32 | 12 / 48 | 36* | 0.35 | 2270.00 | 33636.29 | 1.00 | 2.9 | 1.00 | `0.0` |
| B: JSON/JSON Dyn | 1 | 16 / 16 | 0 | 9.38 | 105.42 | 119.72 | 1.00 | 2.5 | 1.00 | `0.0` |
| B: JSON/JSON Dyn | 4 | 16 / 16 | 0 | 10.48 | 346.19 | 594.90 | 1.50 | 2.3 | 1.00 | `9.54e-07` |
| B: JSON/JSON Dyn | 8 | 16 / 16 | 0 | 9.53 | 811.91 | 1085.08 | 1.50 | 5.2 | 1.00 | `9.54e-07` |
| B: JSON/JSON Dyn | 16 | 10 / 32 | 22* | 0.31 | 1046.37 | 32174.40 | 1.20 | 2.9 | 1.00 | `9.54e-07` |
| B: JSON/JSON Dyn | 32 | 10 / 48 | 38* | 0.30 | 868.72 | 32825.50 | 1.20 | 2.5 | 1.00 | `9.54e-07` |
| C: Bin/JSON Seq | 1 | 64 / 64 | 0 | **26.01** | **37.03** | 45.97 | 1.00 | 4.9 | 1.00 | `0.0` |
| C: Bin/JSON Seq | 4 | 64 / 64 | 0 | 47.58 | 78.28 | 128.56 | 1.00 | 8.3 | 1.00 | `0.0` |
| C: Bin/JSON Seq | 8 | 64 / 64 | 0 | 47.77 | 154.72 | 240.03 | 1.00 | 8.3 | 1.00 | `0.0` |
| C: Bin/JSON Seq | 16 | 128 / 128 | 0 | 47.59 | 311.21 | 522.03 | 1.00 | 27.1 | 1.00 | `0.0` |
| C: Bin/JSON Seq | 32 | 12 / 160 | 148* | 0.13 | 465.74 | 30648.83 | 1.00 | 2.6 | 1.00 | `0.0` |
| D: Bin/JSON Dyn | 1 | 64 / 64 | 0 | 24.29 | 39.98 | 47.32 | 1.00 | 4.5 | 1.00 | `0.0` |
| D: Bin/JSON Dyn | 4 | 64 / 64 | 0 | 43.50 | 86.04 | 145.31 | 1.34 | 6.9 | 1.00 | `9.54e-07` |
| D: Bin/JSON Dyn | 8 | 64 / 64 | 0 | 45.59 | 164.38 | 241.39 | 1.38 | 17.5 | 1.00 | `9.54e-07` |
| D: Bin/JSON Dyn | 16 | 256 / 256 | 0 | 46.95 | 319.32 | 517.69 | 1.27 | **33.9** | 1.00 | `9.54e-07` |
| D: Bin/JSON Dyn | 32 | 25 / 256 | 231* | 0.16 | 30562.77 | 31008.86 | 1.08 | 3.3 | 1.00 | `9.54e-07` |
| E: Bin/Bin Dyn | 1 | 64 / 64 | 0 | 25.33 | 39.31 | 45.34 | 1.00 | 4.8 | 1.00 | `0.0` |
| E: Bin/Bin Dyn | 4 | 64 / 64 | 0 | 49.63 | 74.93 | 158.20 | 1.34 | 7.0 | 1.00 | `9.54e-07` |
| E: Bin/Bin Dyn | 8 | 64 / 64 | 0 | 47.78 | 158.16 | 239.77 | 1.41 | 11.7 | 1.00 | `9.54e-07` |
| E: Bin/Bin Dyn | 16 | 256 / 256 | 0 | **49.74** | 295.43 | 563.83 | 1.26 | 29.7 | 1.00 | `9.54e-07` |
| E: Bin/Bin Dyn | 32 | 139 / 1000 | 861* | 0.24 | 30524.80 | 48887.08 | 1.22 | 3.1 | 1.00 | `9.54e-07` |

## 3. Authenticated HTTP Modes A–E — ResNet-50 CUDA FP32

| Mode | `c` | `N` OK / Sub | Err | rps | P50 ms | P99 ms | avgBS | GPU% | Top-1 Agree | Max Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A: JSON/JSON Seq | 1 | 16 / 16 | 0 | 8.70 | 113.44 | 122.75 | 1.00 | 17.9 | 1.00 | `0.0` |
| A: JSON/JSON Seq | 4 | 16 / 16 | 0 | 11.01 | 350.18 | 515.40 | 1.00 | 19.7 | 1.00 | `0.0` |
| A: JSON/JSON Seq | 8 | 16 / 16 | 0 | 10.43 | 680.85 | 900.73 | 1.00 | 7.0 | 1.00 | `0.0` |
| A: JSON/JSON Seq | 16 | 18 / 32 | 14* | 0.56 | 16154.65 | 32274.78 | 1.00 | 3.5 | 1.00 | `0.0` |
| A: JSON/JSON Seq | 32 | 15 / 48 | 33* | 0.45 | 30398.03 | 33304.00 | 1.00 | 3.1 | 1.00 | `0.0` |
| B: JSON/JSON Dyn | 1 | 16 / 16 | 0 | 7.73 | 129.44 | 143.44 | 1.00 | 28.2 | 1.00 | `0.0` |
| B: JSON/JSON Dyn | 4 | 16 / 16 | 0 | 10.54 | 347.36 | 523.23 | 1.25 | 30.7 | 1.00 | `7.15e-07` |
| B: JSON/JSON Dyn | 8 | 16 / 16 | 0 | 10.65 | 685.94 | 899.71 | 1.50 | 15.5 | 1.00 | `7.15e-07` |
| B: JSON/JSON Dyn | 16 | 17 / 32 | 15* | 0.52 | 1298.09 | 32430.79 | 1.47 | 3.8 | 1.00 | `7.15e-07` |
| B: JSON/JSON Dyn | 32 | 13 / 48 | 35* | 0.38 | 1770.40 | 33941.96 | 1.77 | 2.7 | 1.00 | `7.15e-07` |
| C: Bin/JSON Seq | 1 | 64 / 64 | 0 | 18.41 | 52.77 | 64.14 | 1.00 | 37.6 | 1.00 | `0.0` |
| C: Bin/JSON Seq | 4 | 64 / 64 | 0 | 43.11 | 88.09 | 148.78 | 1.00 | 31.2 | 1.00 | `0.0` |
| C: Bin/JSON Seq | 8 | 64 / 64 | 0 | 43.91 | 170.91 | 265.54 | 1.00 | 22.8 | 1.00 | `0.0` |
| C: Bin/JSON Seq | 16 | 128 / 128 | 0 | 46.16 | 324.57 | 532.47 | 1.00 | 33.8 | 1.00 | `0.0` |
| C: Bin/JSON Seq | 32 | 22 / 160 | 138* | 0.24 | 30389.15 | 30851.88 | 1.00 | 3.2 | 1.00 | `0.0` |
| D: Bin/JSON Dyn | 1 | 64 / 64 | 0 | 17.28 | 57.10 | 62.30 | 1.00 | 36.0 | 1.00 | `0.0` |
| D: Bin/JSON Dyn | 4 | 64 / 64 | 0 | 42.13 | 86.81 | 174.51 | 1.16 | 37.0 | 1.00 | `7.15e-07` |
| D: Bin/JSON Dyn | 8 | 64 / 64 | 0 | 44.55 | 165.72 | 243.51 | 1.28 | 20.7 | 1.00 | `7.15e-07` |
| D: Bin/JSON Dyn | 16 | 160 / 160 | 0 | 45.55 | 334.52 | 502.68 | 1.30 | 32.8 | 1.00 | `7.15e-07` |
| D: Bin/JSON Dyn | 32 | 11 / 160 | 149* | 0.12 | 600.24 | 30799.30 | 1.00 | 3.3 | 1.00 | `0.0` |
| E: Bin/Bin Dyn | 1 | 64 / 64 | 0 | **19.18** | **51.79** | 63.69 | 1.00 | 30.9 | 1.00 | `0.0` |
| E: Bin/Bin Dyn | 4 | 64 / 64 | 0 | 45.31 | 82.60 | 162.81 | 1.06 | 35.7 | 1.00 | `7.15e-07` |
| E: Bin/Bin Dyn | 8 | 64 / 64 | 0 | 46.87 | 156.67 | 242.89 | 1.12 | 23.2 | 1.00 | `7.15e-07` |
| E: Bin/Bin Dyn | 16 | 160 / 160 | 0 | **49.57** | 307.57 | 490.43 | 1.19 | **34.2** | 1.00 | `7.15e-07` |
| E: Bin/Bin Dyn | 32 | 32 / 160 | 128* | 0.35 | 30401.08 | 30752.39 | 1.44 | 3.0 | 1.00 | `7.15e-07` |

*\*SQLAlchemy `TimeoutError: QueuePool limit of size 5 overflow 10 reached, connection timed out, timeout 30.00` (max 15 concurrent PostgreSQL connections).*
*Zero rejections (`429`) across all rows. Every successful request achieved `1.00` Top-1 agreement. Small `N` values (`N=16–64`) make P99 indicative rather than tight tail bounds; the planned `N=1,000` Mode E `c=32` sample encountered the 15-connection DB pool limit (`139` succeeded).*

## 4. Target Assessment & Remaining Bottlenecks

| Experimental Target | Measured | Status |
|---|---|---|
| `>= 75%` FP32 input payload reduction | **`79.62%`** (`2,954,796 -> 602,112 B`) | **MET** |
| `< 2 ms` binary input decoding/validation | **`0.134 ms`** | **MET** |
| `50–150` HTTP rps under load | **`49.74 rps`** R18 / **`49.57 rps`** R50 at `c=16` | **Near threshold** (capped by per-request DB admission!) |
| `< 50 ms` single-request P50 | **`37.03 ms`** (Mode C) / **`39.31 ms`** (Mode E) R18; `51.79 ms` R50 | **MET (R18)** / near (R50) |
| Zero incorrect correlations / parity | `100.0%` Top-1 agreement, max err `<= 9.54e-07` | **MET** |

**Exact Remaining Bottlenecks (measured, not guessed):**
1. **Per-request PostgreSQL admission + `QueuePool(5+10=15)`:** both ResNet-18 and ResNet-50 plateau identically at **`~49.7 rps`** at `c=16` (`0` errors) and fail with `QueuePool` timeouts at `c=32` (`15`-connection ceiling). Because each request executes multiple DB queries (`get_model`, `get_deployment`, `list_versions`, `list_artifacts`, `list_validation_records`), DB round-trips pace arrivals to `~20 ms`, keeping `avgBS=1.1–1.4`.
2. **Next recommended optimization (future phase):** short-TTL in-process admission metadata cache (invalidated on deployment/registry writes) + configurable larger DB pool size so HTTP arrivals reach `DynamicBatchScheduler` fast enough to realize the `334–560 sps` direct-runtime throughput already proven on the RTX 4060.
