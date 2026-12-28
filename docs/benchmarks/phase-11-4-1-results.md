# Phase 11.4.1 Benchmark Report — Native CUDA PyTorch Worker Integration

**Environment:** NVIDIA GeForce RTX 4060 Laptop GPU (`sm_89`, `8,188 MiB` VRAM), PyTorch `2.15.0+cu132`, CUDA `13.2`, WSL2 Ubuntu, Python `3.12.16`. Strict IEEE FP32 (`allow_tf32=False`) through the **real spawned `RuntimeManager` + zero-pickle binary IPC worker** (no authenticated HTTP claims yet — HTTP integration is Phase 11.4.3).

All 6 PNG + SVG chart pairs in [charts/phase-11-4-1/](charts/phase-11-4-1/) were generated strictly from gitignored `benchmarks/results/phase-11-4-1/phase1141_worker.json` via [eval_phase1141_worker.py](../../../scripts/eval_phase1141_worker.py).

---

## 1. Numerical Parity Matrix (BS = 1, 2, 4, 8, 16, 32)

| Model | Batch Sizes Tested | Max Logit Err (`preprocess_only` vs `standard`) | Max Top-5 Prob Err (`combined` vs FP64) | Top-1 Agree | Exact Top-5 Agree | Input Bytes (Std → U8) | Output Bytes (Std → Top-5) |
|---|---|---:|---:|---:|---:|---|---|
| **ResNet-18** | 1, 2, 4, 8, 16, 32 | **`0.00e+00`** | `7.45e-09` – `2.98e-08` | **100.0%** | **100.0%** | `4.0×` smaller | `66.7×` smaller |
| **ResNet-50** | 1, 2, 4, 8, 16, 32 | **`0.00e+00`** | `3.73e-09` – `7.45e-09` | **100.0%** | **100.0%** | `4.0×` smaller | `66.7×` smaller |

---

## 2. Paired ImageNetV2 Validation (`1,000` Unique Samples, 5 Alternating Trials)

Validation-only full-output checks ran separately from timed compact-output trials.

| Model (Post-SMI) | Mode | Total P50 (ms) | Pre (ms) | Model (ms) | Post (ms) | Img/s | Input (MB) | Output (KB) | Top-1 / Top-5 Acc | Exact Agree (T1/T5) | Max Prob Err |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| **ResNet-18** (`P0 2580 MHz`, `45°C`) | `standard` | 1,972.7 | 0.0 | 601.1 | 0.0 | 506.9 | 602.1 | 4,000.0 | 58.20% / 79.10% | 100% / 100% | — |
| | `preprocess_only` | **897.5** | 66.0 | 601.9 | 0.0 | **1,114.2** | **150.5** | 4,000.0 | 58.20% / 79.10% | 100% / 100% | — |
| | `postprocess_only` | 2,038.8 | 0.0 | 605.6 | 49.1 | 490.5 | 602.1 | **60.0** | 58.20% / 79.10% | 100% / 100% | `2.98e-07` |
| | **`combined`** | **902.0** | 63.4 | 599.7 | 50.7 | **1,108.6** | **150.5** | **60.0** | 58.20% / 79.10% | **100% / 100%** | **`2.98e-07`** |
| **ResNet-50** (`P0 2565 MHz`, `64°C`) | `standard` | 2,930.5 | 0.0 | 1,973.2 | 0.0 | 341.2 | 602.1 | 4,000.0 | 71.10% / 88.40% | 100% / 100% | — |
| | `preprocess_only` | **2,238.5** | 61.9 | 1,977.8 | 0.0 | **446.7** | **150.5** | 4,000.0 | 71.10% / 88.40% | 100% / 100% | — |
| | `postprocess_only` | 2,946.2 | 0.0 | 1,974.3 | 50.6 | 339.4 | 602.1 | **60.0** | 71.10% / 88.40% | 100% / 100% | `1.79e-07` |
| | **`combined`** | **2,268.8** | 62.8 | 1,977.5 | 48.7 | **440.8** | **150.5** | **60.0** | 71.10% / 88.40% | **100% / 100%** | **`1.79e-07`** |

---

## 3. Worker Concurrency Benchmarks (Dynamic Batching ON, `max_batch=32`)

| Model | Mode | c=1 RPS (P50 ms) | c=8 RPS (P50 ms) | c=16 RPS (P50 ms) | c=32 RPS (P50 / P95 / P99 ms) | Worker Alloc (MiB) |
|---|---|---:|---:|---:|---:|---:|
| **ResNet-18** | `standard` | 85.0 (11.54) | 200.2 (26.12) | 354.9 (30.30) | 592.9 (50.82 / 58.12 / 58.33) | 44.7 |
| | `preprocess_only` | 86.2 (11.26) | **524.8 (13.36)** | 853.7 (17.07) | 834.4 (31.40 / 50.04 / 50.39) | 63.1 |
| | `postprocess_only` | 71.5 (11.15) | 279.3 (23.81) | 436.7 (29.85) | 613.4 (44.98 / 56.98 / 58.04) | 63.1 |
| | **`combined`** | 78.1 (12.37) | 397.0 (12.26) | **870.3 (17.26)** | **1,119.8 (24.03 / 30.61 / 30.88)** | 63.1 |
| **ResNet-50** | `standard` | 58.3 (16.90) | 210.9 (27.52) | 322.8 (46.66) | 349.3 (87.82 / 95.79 / 96.14) | 97.7 |
| | `preprocess_only` | 45.7 (19.67) | **363.3 (19.88)** | 370.9 (37.52) | **435.8 (68.49 / 74.54 / 75.10)** | 116.1 |
| | `postprocess_only` | 49.4 (19.41) | 269.4 (27.88) | 293.0 (48.94) | 315.4 (94.73 / 104.33 / 105.09) | 116.1 |
| | **`combined`** | 52.7 (18.16) | 323.4 (23.02) | **407.9 (35.97)** | 411.0 (73.28 / 79.14 / 79.55) | 116.1 |

*(All runs executed `n = max(c*4, 16)` requests: `c=1: 16`, `c=8: 32`, `c=16: 64`, `c=32: 128`. Persistent native workspaces add exactly **`+18.4 MiB`** GPU allocated VRAM once initialized.)*

---

## 4. Honest Performance Attribution

- **Primary end-to-end win (`2.20×` R18 ImageNetV2, `1.89×` R18 worker RPS at `c=32`, `1.31×` R50 ImageNetV2):** Driven predominantly by **fused GPU preprocessing + `4×` smaller `UINT8 NHWC` IPC/H2D input transfer** (`602.1 MB → 150.5 MB`).
- **Output reduction (`66.7×`: `4.0 MB → 60 KB`):** For `C=1,000` ImageNet logits over local IPC, `postprocess_only` alone is near parity (`490.5 vs 506.9 img/s` R18; `315.4 vs 349.3 RPS` R50 `c=32`) because `torch.isfinite()` + D2D workspace copy (~`50 ms / 1,000 samples`) roughly offsets sending `4 KB`/img over the OS pipe. Compact output pays off sharply at larger class counts (`C=10,000+`) or HTTP JSON serialization (Phase 11.4.3).
- **Low-concurrency (`c=1`) overhead:** At `c=1`, `standard` edges `combined` (`85.0 vs 78.1 RPS` R18; `58.3 vs 52.7 RPS` R50) due to cross-stream synchronization and fail-closed `torch.isfinite()` check per single-image batch.
- **No HTTP claim:** These measurements reflect the isolated worker path only; authenticated HTTP integration is deferred to Phase 11.4.3.
