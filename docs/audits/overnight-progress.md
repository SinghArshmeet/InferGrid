# InferGrid Autonomous Overnight Engineering Progress (Phases 11.4.2 – 12.0)

- **Branch:** `feat/cuda-kernels`
- **Base `main` / `origin/main` / `v1.0.0-tensorrt`:** `9678ee00708925db932f7d270837522c006e3743` (9 release tags preserved)
- **Session Start:** `2026-12-28T21:11:50Z`
- **Policy:** Local commits only on `feat/cuda-kernels`. No push, PR, merge, release tag, or `main` modification.

| Phase | Status | HEAD / Commit | Notes |
|---|---|---|---|
| **11.4.2** Multi-Backend CUDA Integration | **DONE** | `de881b4`, `7087bba`, `e06005f` | 144/144 paired matrix (`<=6.91e-06` ORT / `<=7.63e-06` TRT vs PT), 1,000-sample ImageNetV2 × 3 backends × 4 modes × 5 trials, `c=1,8,16,32` bench, 20-cycle leak audit (`0.00 MiB` drift), 8/8 Compute Sanitizer, `nsys` trace, `9/9 × 3` focused, `315 passed / 85.35%` CPU, `383 passed / 87.46%` GPU, Ruff & strict Mypy clean. |
| **11.4.3** Authenticated HTTP CUDA Integration | **DONE** | `f05b94e` | Optional v1 native headers on `/api/v1/inference/{model_id}/binary` + `GET /api/v1/inference/capabilities`, compact binary/JSON responses, client examples, API guide. Caught & fixed P0/P1 bug in `backend/registry/provenance.py` dropping `normalize_input`/`input_mean`/`input_std`. Verified `2/2` live PG16+Redis+CUDA E2E + `10/10` Phase 5/7.3/9.5 compat + Ruff + strict Mypy (164 files). |
| **11.4.4** Controlled End-to-End HTTP Study | **DONE** | `174758d` | 168/168 cells, 0 errors. Broke Phase 9.5 `143.8 RPS` ceiling: `R18 TRT combined@c32 = 176.7 RPS` (5-trial `159.9±3.6`), `R50 TRT preprocess_only@c32 = 165.5 RPS`, `R50 TRT combined = 156.2±4.1`. 8 PNG+SVG charts. |
| **11.5** 60-Min Reliability & Resource Study | **SUPERSEDED** | `6628cc1` | Original run preserved (`60.1 min`, `442` samples, `371,337 ok`, `0 unexp err`). JWT expired ~15m (`2/9` transitions ok); superseded for lifecycle/telemetry validation by Phase 11.5.1 in `phase-11-6-1.md`. |
| **11.6** Final Phase 11 Architecture & Quality Audit | **DONE** | `18be675` | Clean Release native build + 3 C++ tests, Alembic round-trip, Ruff (`394` files), Mypy (`164` files), `0` broken links (`116` MD), `0` secrets/paths, `316 passed / 85.31%` CPU, `384 passed / 87.56%` GPU (+ order-fix `5/5 × 3`). |
| **12.0** Advanced Scheduling & IPC Feasibility | **DONE** | `080b75a` | `Pipe` vs `shared_memory` microbench (`0.66×` @ 60B, `0.99×` @ 150KB, **`2.10×` @ 602KB, `17.90×` @ 4.8MB, `22.70×` median / `30.0×` P95 @ 19.2MB**). Ranked matrix & roadmap only (no Phase 12 prod code). |
| **11.6.1** Overnight Audit Corrections & Release Readiness | **DONE** | *(committing)* | Exact persistent native VRAM accounting (`41.594 MiB` PT / `23.219 MiB` TRT / `41.716 MiB` ORT), `ClientDisconnect` → HTTP `499`, normalization signature isolation, fresh-subprocess CUDA isolation proof, corrected 60.1-min Phase 11.5.1 soak (`344,124 ok`, `0 unexp err`, `10/10` transitions, `9/9` JWT refreshes, `439/439` telemetry polls), caught & fixed P0 `_prepare_infer()` self-deadlock, `319 passed / 85.32%` CPU, `389 passed / 87.56%` GPU, Ruff (`399` files), strict Mypy (`164` files), `8/8` sanitizers, Alembic round-trip, `153` MD (`0` broken links). |

## Confirmed Defects & Corrections Log
1. *(Phase 11.4.2)* `scripts/bench_phase1142_multibackend.py` generated synthetic RNG tensors inside the backend loop (unpaired `max_logit_err_vs_pt_fp32`). Fixed in `7087bba` and re-verified paired 144-config matrix.
2. *(Phase 11.4.2)* `torch.isfinite(logits_c).all().item()` costs `0.2776 ms` (`40.5%` of `BS=1` postprocess, 4 kernels + reduce + host sync via `nsys`), not ADR-016's rough `~10 µs`. Documented in `ADR-017` and `docs/audits/phase-11-4-2.md`; retained for fail-closed `-Inf`/`NaN` safety.
3. *(Phase 11.4.2)* Initial CPU coverage `84.89%` (`0.11%` below `85.00%` gate) due to `backend_helpers.py` (`36.67%`). Added `test_phase1142_backend_helpers_cpu.py` → `85.35%` without weakening threshold.
4. *(Phase 11.4.3 — P0/P1 caught by live E2E)* `backend/registry/provenance.py` did not propagate `normalize_input`, `input_mean`, and `input_std` from `version.model_metadata` into `ModelSpec`, causing deployed models to run standard FP32 unnormalized while native `preprocess_only` applied ImageNet normalization (`max_abs_err = 6.21`). Fixed propagation and verified exact parity across all 4 modes over live HTTP + PG16 + Redis + CUDA worker.
5. *(Phase 11.6.1)* `estimate_native_workspace_bytes()` under-counted native GPU allocations (`batch_size` / raw `k` instead of `max(batch, max_batch_size)` / `alloc_k=min(max(k,16),64)`), and `RuntimeManager` dropped native reservations on request release instead of persisting them until unload/restart. Fixed with model-scoped `_persistent_native_ws_bytes` and delta reservation; updated `test_phase1141_native_pytorch.py` (`4*5*12` → `4*16*12`).
6. *(Phase 11.6.1 — P0 caught by final full GPU suite)* Initial Phase 11.6.1 edit in `RuntimeManager._prepare_infer()` acquired `with self._lock:` while already holding the non-reentrant `self._lock`, deadlocking direct CUDA `infer()` (`test_cuda_worker_memory_isolation_peak_reset_and_cycles`). Removed nested lock acquisition and guarded with `if eff_native is not None and eff_native.is_accelerated:`; re-verified cleanly across both full CPU (`319 passed`) and GPU (`389 passed`) suites.

## Raw Benchmark Evidence Locations (gitignored)
- `benchmarks/results/phase-11-4-2/phase1142_multibackend.json`
- `benchmarks/results/phase-11-5-1/phase115_soak_corrected.json`
