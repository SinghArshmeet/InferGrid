# Phase 11.2 Benchmark Results — Fused CUDA Image Preprocessing (`sm_89`)

Measured on **NVIDIA GeForce RTX 4060 Laptop GPU** (`sm_89`, `8,187.5 MiB` VRAM, `24 MB` L2 cache), **Ryzen 7 7435HS**, WSL2 Ubuntu 26.04.1, CUDA Toolkit `13.2.86`, `g++-14` `14.3.0`, PyTorch `2.15.0+cu132`, warmup `10`, repeats `30`, **`5` independent trials** (`BS = 1..32`, `224x224` RGB).

Charts in [`docs/benchmarks/charts/phase-11-2/`](charts/phase-11-2/) are generated directly from `benchmarks/results/phase-11-2/*.json` (gitignored raw dumps).

## 1. Preprocessing Microbenchmark (`224x224` RGB, Median of 5 Trials × 30 Repeats)

| `BS` | A. Torchvision CPU (`p50` / `p95` / ips) | B. NumPy CPU (`p50` / ips) | C. C++17 CPU | D. PyTorch CPU | PyTorch CUDA Res. `k` | E. Sep. 3-Kern Res. `k` | F. Fused 1-Kern Res. `k` (GB/s / GiB/s) | Fused Pageable GPU-Res | G. Fused Pinned Async GPU-Res (`st` / `h2d` / `k` / ips / CV) | Fused Pinned Sync GPU-Res | Fused Page H2H | Fused Pin H2H |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `0.830` (`4.983` / `1,205`) | `0.222` (`4,496`) | `0.392` | `0.280` | `0.247` | `0.029` | **`0.010`** (`73.5` / `68.5`) | **`0.152`** | `0.171` (`0.005` / `0.045` / `0.059` / `5,853` / `0.26`) | `0.163` | `0.295` | `0.264` |
| `2` | `1.272` (`1.511` / `1,573`) | `0.399` (`5,008`) | `0.785` | `0.297` | `0.225` | `0.026` | **`0.013`** (`119.8` / `111.6`) | **`0.162`** | `0.173` (`0.011` / `0.058` / `0.049` / `11,578` / `0.18`) | `0.164` | `0.408` | `0.376` |
| `4` | `2.445` (`3.009` / `1,636`) | `0.729` (`5,487`) | `1.571` | `0.561` | `0.219` | `0.031` | **`0.023`** (`128.5` / `119.7`) | **`0.214`** | `0.218` (`0.024` / `0.064` / `0.062` / `18,390` / `0.22`) | `0.241` | `0.579` | `0.582` |
| `8` | `5.648` (`8.991` / `1,416`) | `2.232` (`3,584`) | `3.186` | `1.250` | `0.244` | `0.041` | **`0.021`** (`287.3` / `267.5`) *(L2)* | **`0.240`** | `0.294` (`0.042` / `0.138` / `0.061` / `27,233` / `0.14`) | `0.292` | `0.883` | `1.070` |
| `16` | `10.673` (`12.961` / `1,499`) | `12.259` (`1,305`) | `6.270` | `8.116` | `1.256` | `1.000` | **`0.083`** (`144.3` / `134.4`) | **`0.577`** | `0.697` (`0.096` / `0.393` / `0.115` / `22,971` / `0.09`) | `0.685` | `2.258` | `3.295` |
| `32` | `21.911` (`23.208` / `1,460`) | `21.022` (`1,522`) | `12.656` | `6.424` | `5.040` | `0.400` | **`0.061`** (`392.0` / `365.1`) *(L2)* | **`1.431`** | `1.553` (`0.299` / `0.744` / `0.425` / `20,604` / `0.08`) | `1.664` | `4.548` | `3.957` |

*(All times in **ms**; `max_abs_err = 0.00e+00` across every batch size! Peak PyTorch allocated VRAM during benchmark: `45.94 MiB`. Note `fused` bandwidth uses minimum theoretical traffic `5 bytes/channel`; at `BS=8..32`, input+output (`6..24 MB`) still partially or fully resides inside RTX 4060's `24 MB` L2 cache.)*

### Honest Transfer Observations
- **GPU-resident (`BS=1..32`):** Crossover vs Torchvision CPU and NumPy is **already at `BS=1`** (`0.152 ms` pageable / `0.171 ms` pinned vs `0.830 ms` Torchvision / `0.222 ms` NumPy).
- **Explicit CPU staging cost:** For **small `UINT8` H2D-only** GPU-resident calls, `fused_page_gpu` (`1.431 ms` at `BS=32`) slightly beats `fused_pin_async_gpu` (`1.553 ms`) because the extra CPU `memcpy` into pinned staging (`0.299 ms` at `BS=32`) exceeds the pageable-DMA overhead. When copying **`4x` larger `FP32` back to host** (`H2H` at `BS=32`), pinned staging wins (`3.957 ms` vs `4.548 ms`).
- **Kernel fusion (Phase 11.2.1 P0/P3 warm-clock correction):** Phase 11.2's single-run `BS=32` `5.040 ms` PyTorch spike (`82.6×`) was **refuted** by `nvidia-smi` telemetry as a laptop **`P0 ↔ P8` dynamic clock-drop artifact** (`1890/8001 MHz` → `210–300/405 MHz`). At steady warm clocks (`P0/P3`, `1890/7001–8001 MHz`), true resident kernel latencies are:
  - **`BS=16`:** `pt_prealloc = 0.2369 ms`, `sep_3k = 0.1177 ms`, `fus_1k = 0.0358 ms` (**`6.61×` vs PyTorch, `3.28×` vs separate**).
  - **`BS=32`:** `pt_prealloc = 0.4729 ms`, `sep_3k = 0.3272 ms`, `fus_1k = 0.0911 ms` (**`5.19×` vs PyTorch, `3.59×` vs separate**).
  - **Rotating `>L2` (`8 × BS=32` = `192.7–240 MB` >> `24 MB` L2):** `fus_1k = 0.1188 ms` (`202.8 GB/s`) at warm P3 / `0.1469 ms` (`164.0 GB/s`) across clock drop; `sep_3k = 0.3287–0.3399 ms` (`297.6–307.7 GB/s` logical traffic — intermediates partially hit L2).
- **Phase 11.2.1 5× alternating paired ImageNetV2 reproducibility (`1,000` unique IDs/model, warm page cache, `BS=16`, final partial batch `8`):**
  - **ResNet-18:** median **`1.189×`** (`[1.171..1.204]`, `126.0 → 148.7 img/s`, prep speedup `7.33×`, `1000/1000`, `0.00e+00` err).
  - **ResNet-50:** median **`1.296×`** (`[1.200..1.400]`, `107.9 → 138.3 img/s`, prep speedup `13.47×`, `1000/1000`, `0.00e+00` err).
  - See [phase-11-2-1.md](../audits/phase-11-2-1.md) for complete P-state telemetry and memory-ownership audit findings.
- **Crossover:** GPU-resident fused preprocessing beats Torchvision CPU and NumPy **starting at `BS=1`**.

## 2. Paired ImageNetV2 Workload Validation (`1,000` Samples/Model, `BS=16`, Strict FP32 `TF32=False`)

Both paths share identical `PIL` decode + `torchvision` bilinear `Resize` (`256` for ResNet-18, `232` for ResNet-50) + `CenterCrop(224)`. The fused path passes `UINT8 NHWC` → pinned H2D → fused CUDA kernel → **D2D copy straight into PyTorch CUDA input** (zero GPU→CPU→GPU round-trip!).

| Model | Path | Decode (ms) | Resize+Crop (ms) | Prep + Transfer (ms) | GPU Infer (ms) | Total (ms) | Img/s | Prep Speedup | E2E Speedup | Top-1 Agree | Top-1 Acc | Max In/Logit Err |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ResNet-18** | Baseline CPU Prep | `4,695.0` | `2,513.5` | `1,856.9` (`1,730.0` + `126.9` H2D) | `1,146.8` | `10,212.3` | `97.9` | — | — | — | `58.2%` | — |
| **ResNet-18** | **Fused CUDA (D2D)** | `4,695.0` | `2,513.5` | **`186.4`** (`13.7` st + `21.7` u8 H2D + `14.9` k + `16.4` d2d) | `1,124.4` | **`8,519.4`** | **`117.4`** | **`9.96x`** | **`1.199x` (+19.9%)** | **`1000/1000`** | **`58.2%`** | **`0.00e+00` / `0.00e+00`** |
| **ResNet-50** | Baseline CPU Prep | `2,741.4` | `2,330.5` | `1,885.8` (`1,770.6` + `115.2` H2D) | `2,055.1` | `9,012.8` | `111.0` | — | — | — | `71.1%` | — |
| **ResNet-50** | **Fused CUDA (D2D)** | `2,741.4` | `2,330.5` | **`158.0`** (`14.0` st + `17.5` u8 H2D + `7.9` k + `13.6` d2d) | `2,008.1` | **`7,238.0`** | **`138.2`** | **`11.93x`** | **`1.245x` (+24.5%)** | **`1000/1000`** | **`71.1%`** | **`0.00e+00` / `0.00e+00`** |

- **Amdahl's law in action:** Converting `(convert + layout + norm + H2D)` into a fused CUDA stage cut that stage by **`10–12x`**, cutting **`1.69–1.77 s`** off each 1,000-image run (`+19.9%` R18, `+24.5%` R50 E2E). Further E2E gains are now dominated by **CPU `PIL` JPEG decode + bilinear resize/center-crop** (`70–71%` of remaining runtime for R50, `85%` for R18!).
- **Zero numerical loss:** **`0.00e+00`** input and logit error across all `2,000` real ImageNetV2 samples (`100.00%` Top-1 agreement).
