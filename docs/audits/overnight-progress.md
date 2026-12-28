# InferGrid Autonomous Overnight Engineering Progress (Phases 11.4.2 – 12.0)

- **Branch:** `feat/cuda-kernels`
- **Base `main` / `origin/main` / `v1.0.0-tensorrt`:** `9678ee00708925db932f7d270837522c006e3743` (9 release tags preserved)
- **Session Start:** `2026-12-28T21:11:50Z`
- **Policy:** Local commits only on `feat/cuda-kernels`. No push, PR, merge, release tag, or `main` modification.

| Phase | Status | HEAD / Commit | Notes |
|---|---|---|---|
| **11.4.2** Multi-Backend CUDA Integration | **DONE** | `de881b4`, `7087bba`, `e06005f` | 144/144 paired matrix (`<=6.91e-06` ORT / `<=7.63e-06` TRT vs PT), 1,000-sample ImageNetV2 × 3 backends × 4 modes × 5 trials, `c=1,8,16,32` bench, 20-cycle leak audit (`0.00 MiB` drift), 8/8 Compute Sanitizer, `nsys` trace, `9/9 × 3` focused, `315 passed / 85.35%` CPU, `383 passed / 87.46%` GPU, Ruff & strict Mypy clean. |
| **11.4.3** Authenticated HTTP CUDA Integration | **DONE** | *(committing)* | Optional v1 native headers on `/api/v1/inference/{model_id}/binary` + `GET /api/v1/inference/capabilities`, compact binary/JSON responses, client examples, API guide. Caught & fixed P0/P1 bug in `backend/registry/provenance.py` dropping `normalize_input`/`input_mean`/`input_std`. Verified `2/2` live PG16+Redis+CUDA E2E + `10/10` Phase 5/7.3/9.5 compat + Ruff + strict Mypy (164 files). |
| **11.4.4** Controlled End-to-End HTTP Study | **DONE** | *(committing)* | 168/168 cells, 0 errors. Broke Phase 9.5 `143.8 RPS` ceiling: `R18 TRT combined@c32 = 176.7 RPS` (5-trial `159.9±3.6`), `R50 TRT preprocess_only@c32 = 165.5 RPS`, `R50 TRT combined = 156.2±4.1`. 8 PNG+SVG charts. |
| **11.5** 60-Min Reliability & Resource Study | **DONE** | *(committing)* | `60.1 min`, `442` samples, **`371,337 ok`, `0 unexp err`**, `7,755 canc`, `11,579 exp4xx`. Flat RSS/FDs/threads/NVML after TRT load (`34 °C` max `35 °C`). JWT expired at ~15m (documented honestly; `2/9` transitions ok). 4 PNG+SVG charts. |
| **11.6** Final Phase 11 Architecture & Quality Audit | **DONE** | *(committing)* | Clean Release native build + 3 C++ tests, Alembic round-trip, Ruff (`394` files), Mypy (`164` files), `0` broken links (`116` MD), `0` secrets/paths, `316 passed / 85.31%` CPU, `384 passed / 87.56%` GPU (+ order-fix `5/5 × 3`). |
| **12.0** Advanced Scheduling & IPC Feasibility | **DONE** | *(committing)* | `Pipe` vs `shared_memory` microbench (`0.66×` @ 60B, `0.99×` @ 150KB, **`2.10×` @ 602KB, `17.90×` @ 4.8MB, `22.70×` median / `30.0×` P95 @ 19.2MB**). Ranked matrix & roadmap only (no Phase 12 prod code). |

## Confirmed Defects & Corrections Log
1. *(Phase 11.4.2)* `scripts/bench_phase1142_multibackend.py` generated synthetic RNG tensors inside the backend loop (unpaired `max_logit_err_vs_pt_fp32`). Fixed in `7087bba` and re-verified paired 144-config matrix.
2. *(Phase 11.4.2)* `torch.isfinite(logits_c).all().item()` costs `0.2776 ms` (`40.5%` of `BS=1` postprocess, 4 kernels + reduce + host sync via `nsys`), not ADR-016's rough `~10 µs`. Documented in `ADR-017` and `docs/audits/phase-11-4-2.md`; retained for fail-closed `-Inf`/`NaN` safety.
3. *(Phase 11.4.2)* Initial CPU coverage `84.89%` (`0.11%` below `85.00%` gate) due to `backend_helpers.py` (`36.67%`). Added `test_phase1142_backend_helpers_cpu.py` → `85.35%` without weakening threshold.
4. *(Phase 11.4.3 — P0/P1 caught by live E2E)* `backend/registry/provenance.py` did not propagate `normalize_input`, `input_mean`, and `input_std` from `version.model_metadata` into `ModelSpec`, causing deployed models to run standard FP32 unnormalized while native `preprocess_only` applied ImageNet normalization (`max_abs_err = 6.21`). Fixed propagation and verified exact parity across all 4 modes over live HTTP + PG16 + Redis + CUDA worker.

## Raw Benchmark Evidence Locations (gitignored)
- `benchmarks/results/phase-11-4-2/phase1142_multibackend.json`
