# Phase 11.4.4 — Controlled End-to-End Authenticated HTTP Performance Study

All **168 / 168** cells (`2 models × 3 backends × 4 modes × 7 concurrency levels: 1, 2, 4, 8, 16, 32, 64`) executed with **0 HTTP errors** over real loopback TCP (`uvicorn` FastAPI server subprocess), backed by disposable PostgreSQL 16 (`db_pool=16+16`, `pre_ping=True`), authenticated Redis 7 (`rate_limit=100,000/min` benchmark-only), `DeploymentController`, dynamic batching (`max_batch_size=32`, `preferred=[2,4,8,16,32]`, `max_queue_delay_ms=2.0`, `max_in_flight_batches=4`), and the spawned CUDA worker.

Matched directly to historical Phase 9.5 V6 (`142.84–144.81 RPS` ceiling @ `c=64` with `pre_ping=True`, `602,112`-byte FP32 binary payload).  
Raw checkpoint JSON: gitignored `benchmarks/results/phase-11-4-4/phase1144_checkpoint.json`.

---

## 1. Key Findings — Breaking the `140–145 RPS` HTTP Ceiling

1. **Both equivalent full-output (`preprocess_only`) and compact (`combined`) modes broke through Phase 9.5's `143.8 RPS` ceiling:**
   - **Equivalent full-output (`4,000 B` logits):**
     - `resnet50 / tensorrt / preprocess_only @ c=32`: **`165.5 RPS`** (vs `standard` `133.2`, **`+24.2%`**, `P99: 356.4 → 262.4 ms`).
     - `resnet18 / tensorrt / preprocess_only @ c=16`: **`157.6 RPS`** (`c=64`: `148.6 RPS`).
     - `resnet18 / pytorch / preprocess_only @ c=64`: **`155.4 RPS`** (vs `standard` `122.1`, **`+27.3%`**, `P99: 909.2 → 714.7 ms`).
     - `resnet50 / onnxruntime / preprocess_only @ c=32`: **`148.5 RPS`** (vs `standard` `124.0`, **`+19.8%`**).
   - **Compact classification-output (`60 B` Top-5, transfer savings NOT solely kernel speed):**
     - `resnet18 / tensorrt / combined @ c=32`: **`176.7 RPS` screening peak** (**`159.9 ± 3.6 RPS`** across 5 alternating trials; `P99 = 259.5 ms` screening, `306.7 ms` 5-trial mean).
     - `resnet50 / tensorrt / combined @ c=32`: **`153.9 RPS` screening** (**`156.2 ± 4.1 RPS`** across 5 alternating trials, `P99: 406.8 → 292.2 ms`).
2. **Why throughput plateaus around `156–177 RPS`:** Sampled GPU utilization at `c=32` was only **`24–64%`** (`resnet18/tensorrt/combined@c32`: **`26%` util, `12.1 W`, `1185 MHz`**, avg batch size **`2.2–4.0`**). The remaining ceiling is dominated by **single-process Python/HTTP/PostgreSQL/Redis/IPC overhead**, motivating Phase 12.0.
3. **Byte-level transport distinction:** `standard` transfers `602,112 B` in / `4,000 B` out; `preprocess_only` transfers `150,528 B` in / `4,000 B` out (`4.0×` smaller input with identical full logits); `combined` transfers `150,528 B` in / `60 B` out (`4.0×` in / `66.7×` out).

---

## 2. Winners by Metric (Measured)

| Category | Winner Configuration | Measured Value |
|---|---|---|
| **Fastest `c=1` Latency** | `resnet18 / tensorrt / combined` | **`18.82 ms` P50** (`51.9 RPS`) |
| **Highest HTTP RPS (Screening)** | `resnet18 / tensorrt / combined @ c=32` | **`176.74 RPS`** (`259.5 ms` P99) |
| **Highest HTTP RPS (5-Trial Mean)** | `resnet18 / tensorrt / combined @ c=32` | **`159.9 ± 3.6 RPS`** (`181.4 ms` P50) |
| **Best Tail Latency (`c=32`, 5-Trial)** | `resnet50 / tensorrt / combined @ c=32` | **`292.2 ms` P99** (`156.2 RPS`) |
| **Best Sampled GPU Power Ratio*** | `resnet18 / tensorrt / combined @ c=8` | **`18.09 RPS/W`** (`145.08 RPS @ 8.02 W`)* |
| **Lowest Server+Worker RSS (`c=32`)** | `resnet18 / pytorch / standard` | **`1,431 MiB`** (`129` srv + `1,302` wrk) |

*\*Power measurement caveat (Phase 11.6.1 audit):* `8.02 W` was a **single post-cell GPU-only `nvidia-smi` sample** (`P0`, `735 MHz`, `30 °C`, `64%` util) taken right after a `0.3309 s` (`48`-request) window. It does **not** represent continuous integrated power or total system (CPU + RAM + motherboard + GPU) energy efficiency.

---

## 3. Screening Matrix Summary (`c=1`, `c=32`, `c=64`, Peak — 0 Errors Across All 168 Cells)

| Model | Backend | Mode | `c=1` RPS (P50) | `c=32` RPS (P50 / P99, BS) | `c=64` RPS (P50 / P99, BS) | Peak RPS | Sampled `c=32` GPU / RSS |
|---|---|---|---:|---:|---:|---:|---|
| ResNet-18 | PyTorch | `standard` | 42.8 (23.2 ms) | 130.7 (211.7 / 342.6, 2.2) | 122.1 (404.3 / 909.2, 2.5) | 130.7@c32 | 61%, 12.8 W, 129+1302 MiB |
| ResNet-18 | PyTorch | `preprocess_only` | 43.7 (22.4 ms) | 153.7 (195.5 / 333.7, 2.3) | **155.4** (302.6 / 714.7, 2.6) | 155.4@c64 | 64%, 10.8 W, 136+1330 MiB |
| ResNet-18 | PyTorch | `postprocess_only` | 40.8 (23.3 ms) | 136.2 (186.6 / 387.2, 3.3) | 133.9 (380.1 / 833.1, 2.4) | 136.2@c32 | 30%, 9.9 W, 142+1401 MiB |
| ResNet-18 | PyTorch | `combined` | 42.5 (21.0 ms) | 129.2 (231.2 / 320.4, 2.5) | 150.1 (339.0 / 720.2, 2.9) | 150.1@c64 | 24%, 12.4 W, 139+1401 MiB |
| ResNet-18 | ORT CUDA | `standard` | 26.1 (38.6 ms) | 137.1 (209.1 / 333.2, 2.4) | 131.4 (414.5 / 883.1, 2.9) | 137.1@c32 | 29%, 28.1 W, 146+1696 MiB |
| ResNet-18 | ORT CUDA | `preprocess_only` | 45.1 (22.0 ms) | 143.4 (206.5 / 314.1, 2.2) | 134.0 (362.6 / 820.9, 2.7) | 151.0@c16 | 40%, 29.9 W, 148+1737 MiB |
| ResNet-18 | ORT CUDA | `postprocess_only` | 41.0 (23.7 ms) | 132.4 (207.4 / 328.3, 2.6) | 130.8 (395.7 / 827.8, 2.9) | 132.4@c32 | 35%, 27.8 W, 148+1737 MiB |
| ResNet-18 | ORT CUDA | `combined` | 42.2 (22.9 ms) | 145.9 (198.7 / 298.6, 2.5) | 147.9 (336.7 / 769.6, 2.8) | 147.9@c64 | 38%, 30.3 W, 147+1739 MiB |
| ResNet-18 | TensorRT | `standard` | 44.5 (21.7 ms) | 128.6 (200.7 / 377.7, 2.5) | 135.4 (400.7 / 808.8, 2.8) | 138.1@c16 | 28%, 10.6 W, 149+2178 MiB |
| ResNet-18 | TensorRT | `preprocess_only` | 50.0 (20.0 ms) | 139.4 (185.0 / 374.2, 2.3) | 148.6 (313.7 / 747.6, 2.6) | 157.6@c16 | 25%, 11.8 W, 145+2210 MiB |
| ResNet-18 | TensorRT | `postprocess_only` | 47.5 (20.7 ms) | 127.6 (219.9 / 342.7, 2.3) | 118.4 (463.0 / 939.6, 2.6) | 137.1@c16 | 53%, 9.3 W, 148+2210 MiB |
| ResNet-18 | TensorRT | `combined` | **51.9** (**18.8 ms**) | **176.7** (**168.5 / 259.5**, 2.6) | 148.4 (344.8 / 737.8, 2.7) | **176.7@c32** | 26%, 12.1 W, 148+2210 MiB |
| ResNet-50 | PyTorch | `standard` | 26.6 (37.0 ms) | 118.4 (231.3 / 371.2, 3.0) | 98.1 (456.4 / 912.5, 3.2) | 118.4@c32 | 41%, 21.2 W, 151+2364 MiB |
| ResNet-50 | PyTorch | `preprocess_only` | 30.9 (31.4 ms) | 111.2 (211.3 / 432.9, 3.6) | 147.7 (332.8 / 685.8, 3.8) | 147.7@c64 | 36%, 22.8 W, 148+2390 MiB |
| ResNet-50 | PyTorch | `postprocess_only` | 29.8 (31.2 ms) | 120.8 (218.8 / 390.1, 3.7) | 118.6 (462.6 / 894.5, 3.6) | 120.8@c32 | 33%, 23.6 W, 144+2390 MiB |
| ResNet-50 | PyTorch | `combined` | 30.8 (31.6 ms) | 135.3 (190.9 / 337.6, 4.0) | 123.8 (394.0 / 862.6, 3.9) | 135.3@c32 | 34%, 27.9 W, 153+2390 MiB |
| ResNet-50 | ORT CUDA | `standard` | 25.9 (39.9 ms) | 124.0 (235.1 / 368.5, 3.0) | 120.8 (418.9 / 827.8, 3.3) | 124.0@c32 | 49%, 35.8 W, 154+2312 MiB |
| ResNet-50 | ORT CUDA | `preprocess_only` | 37.3 (24.8 ms) | 148.5 (180.0 / 340.5, 3.5) | 125.7 (382.9 / 879.0, 3.4) | 148.5@c32 | 52%, 39.1 W, 144+2338 MiB |
| ResNet-50 | ORT CUDA | `postprocess_only` | 36.7 (25.7 ms) | 115.4 (235.7 / 375.4, 3.5) | 121.8 (441.1 / 858.8, 3.0) | 121.8@c64 | 46%, 35.9 W, 144+2338 MiB |
| ResNet-50 | ORT CUDA | `combined` | 34.7 (27.5 ms) | 138.2 (201.3 / 322.0, 3.7) | 136.7 (371.3 / 743.4, 3.4) | 138.2@c32 | 44%, 39.0 W, 151+2338 MiB |
| ResNet-50 | TensorRT | `standard` | 32.8 (28.0 ms) | 133.2 (218.0 / 356.4, 2.2) | 130.4 (405.3 / 831.2, 2.5) | 133.2@c32 | 34%, 20.3 W, 151+2336 MiB |
| ResNet-50 | TensorRT | `preprocess_only` | 49.4 (19.9 ms) | **165.5** (177.8 / 262.4, 2.9) | **156.9** (336.8 / 702.1, 2.5) | 165.5@c32 | 33%, 27.6 W, 147+2362 MiB |
| ResNet-50 | TensorRT | `postprocess_only` | 44.4 (21.9 ms) | 130.6 (231.2 / 353.5, 2.6) | 115.6 (440.3 / 942.4, 3.5) | 130.6@c32 | 39%, 20.8 W, 149+2362 MiB |
| ResNet-50 | TensorRT | `combined` | 44.5 (21.7 ms) | 153.9 (190.0 / 329.9, 2.3) | 152.3 (321.4 / 749.6, 2.5) | 153.9@c32 | 39%, 23.0 W, 152+2362 MiB |

---

## 4. Five Alternating Independent Headline Trials (`c=32`, `96` reqs/trial)

| Configuration | Mean RPS ± Stdev | Min – Max RPS | Mean P50 (ms) | Mean P99 (ms) | Mean BS |
|---|---:|---:|---:|---:|---:|
| `resnet18 / pytorch / standard` | `136.2 ± 3.1` | 131.7 – 139.8 | 211.8 | 332.4 | 2.30 |
| `resnet18 / pytorch / combined` | `145.2 ± 11.6` | 128.1 – 155.8 | 188.6 | 323.6 | 2.57 |
| `resnet18 / tensorrt / standard` | `140.7 ± 4.1` | 136.3 – 146.9 | 203.4 | 309.2 | 2.22 |
| **`resnet18 / tensorrt / combined`** | **`159.9 ± 3.6`** | **156.3 – 165.7** | **181.4** | **306.7** | 2.22 |
| `resnet50 / pytorch / standard` | `123.6 ± 4.3` | 118.3 – 128.8 | 229.8 | 365.9 | 3.73 |
| `resnet50 / pytorch / combined` | `136.3 ± 12.6` | 114.1 – 144.0 | 208.1 | 363.5 | 3.95 |
| `resnet50 / tensorrt / standard` | `125.3 ± 15.7` | 102.3 – 140.8 | 213.0 | 406.8 | 2.31 |
| **`resnet50 / tensorrt / combined`** | **`156.2 ± 4.1`** | **151.2 – 162.3** | **181.9** | **292.2** | 2.39 |

---

## 5. Charts

![R18 RPS vs concurrency](charts/phase-11-4-4/01_http_rps_vs_concurrency_r18.png)
![R50 RPS vs concurrency](charts/phase-11-4-4/02_http_rps_vs_concurrency_r50.png)
![c=32 & c=64 comparison](charts/phase-11-4-4/03_http_three_backend_c32_c64.png)
![Full output vs compact](charts/phase-11-4-4/04_equivalent_full_output_vs_compact.png)
![Latency P50 P95 P99](charts/phase-11-4-4/05_http_latency_p50_p95_p99.png)
![Server stage breakdown](charts/phase-11-4-4/06_http_server_stage_breakdown.png)
![Power efficiency](charts/phase-11-4-4/07_http_energy_power_efficiency.png)
![5-trial headline variability](charts/phase-11-4-4/08_http_headline_5trial_variability.png)
