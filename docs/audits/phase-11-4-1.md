# Phase 11.4.1 Audit Report — Native CUDA Worker Integration

**Scope:** Opt-in integration of Phase 11.2 fused preprocessing and Phase 11.3 fused Softmax+Top-K kernels into the spawned PyTorch CUDA worker (`feat/cuda-kernels`). Default execution (`STANDARD`), public HTTP contracts, ONNX Runtime, and TensorRT remain unchanged.

## 1. Security, Safety & Ownership Review

| Check | Status | Evidence |
|---|---|---|
| Acceleration disabled by default | **PASS** | `NativeExecutionConfig()` defaults to `mode=STANDARD`, `input_layout=NCHW_FLOAT`, `output_mode=FULL_LOGITS` |
| Zero CUDA in FastAPI parent | **PASS** | All workspace allocation & CUDA execution live strictly inside `PyTorchBackend` in the spawned worker |
| No silent fallback (extension/device/backend/precision) | **PASS** | `enforce_native_exec_eligibility()` rejects ONNX/TensorRT, CPU, FP16, `allow_tf32=True` (`STANDARD`), mismatched mean/std, invalid `top_k` |
| No double normalization | **PASS** | Verified bitwise `0.00e+00` logit parity across ResNet-18/50 `BS=1..32` with `spec.normalize_input=True` |
| Fail-closed non-finite logits (incl. unselected `-Inf`) | **PASS** | `torch.isfinite(logits_gpu).all()` rejects full-row non-finite values; tested live via `_NegInfModel` |
| No public raw integer pointer APIs | **PASS** | Only owner-aware `run_fused_to_torch_tensor()` / `copy_logits_from_torch_tensor()` with `expected_generation >= 1` |
| Dynamic batching isolation | **PASS** | `BatchCompatibilityKey` isolates all native fields; live mixed test proved `std`/`k=5`/`k=1` never merge |
| Single memory reservation authority | **PASS** | `estimate_native_workspace_bytes()` feeds `RuntimeManager._workspace_reservations` using shared `batch-{batch_id}` key |
| OOM / reload / crash recovery | **PASS** | Simulated `torch.OutOfMemoryError`, `unload_model`/`load_model`, and `restart_worker` all verified live |
| Disposable-DB test guard | **PASS** | `tests/conftest.py::pytest_sessionstart` blocks non-disposable DBs when `INFERGRID_RUN_POSTGRES_TESTS=1` |

## 2. Known Limitations (Honest Disclosure)

1. **`postprocess_only` overhead at `c=1` / `C=1000`:** Per-batch `torch.isfinite()` + D2D workspace copy costs ~`1.5 ms`/batch (`49–51 ms / 1,000 samples`), slightly trailing `standard` on ResNet-50 `c=32` (`315.4 vs 349.3 RPS`) when input is still FP32.
2. **ONNX Runtime / TensorRT / HTTP not yet integrated:** Explicitly deferred to follow-up phases.
3. **No custom C++ CUDA modifications in Phase 11.4.1:** Underlying kernels are unchanged from Phase 11.3.1 (already verified with 0 leaks / 0 hazards / 0 errors across all 4 Compute Sanitizers and 0 spills in `ptxas`).

## 3. Regression & Quality Summary

| Check | Result | Evidence |
|---|---|---|
| Ruff format & lint | **PASS** | `376 files already formatted`, `All checks passed!` |
| Strict Mypy (`backend engine benchmarks evaluation`) | **PASS** | `Success: no issues found in 163 source files` |
| Compute Sanitizer (`memcheck`/`racecheck`/`initcheck`/`synccheck`) | **PASS** | All 4 tools passed on both `test_preprocess_cpp` and `test_phase113_cpp` |
| Focused Phase 11.4.1 worker tests (`3×` consecutive) | **PASS** | `6 passed` × 3 (`17.51s`, `17.49s`, `19.38s`) |
| Isolated CPU-only suite (`CUDA_VISIBLE_DEVICES=""`, disposable PG16 + Redis `/13`) | **PASS** | `312 passed, 66 skipped`, **`85.91%`** coverage (`>= 85.00%` enforced; `native_exec.py` `96.00%`; `0.09%` below the `86%` soft aim, reported honestly) |
| Full CUDA GPU + TensorRT + native suite (disposable PG16 + Redis `/14`) | **PASS** | **`378 passed, 0 skipped`**, **`88.05%`** coverage (`>= 85.00%` enforced) |
| Personal-path & secret scan | **PASS** | `0` matches across all Phase 11.4.1 files |
