# Phase 11.7.1 — Final Pre-Merge Corrections Audit

Resumed `feat/cuda-kernels` at `0e0fd56` (PR #9 remains open and unmerged). Every independent source review finding was verified directly against source code and corrected with minimal, targeted changes.

---

## 1. Normalization Validation Identity (**Confirmed & Fixed**)
- **Root cause:** `format_execution_config_signature()` accepted `normalize_input`, `input_mean`, and `input_std`, but all 6 production call sites omitted them, and `backend/database/repositories/inference_hot_path.py` did not select `v.model_metadata` in its SQL queries. Additionally, the literal suffix `|norm=1|mean=...|std=...` (`52` chars) overflowed `validation_records.input_signature` (`VARCHAR(128)`) on TensorRT signatures (`83 + 52 = 135 > 128`) and lost precision via `.6g` formatting.
- **Fixes:**
  - Added shared `extract_normalization_config()` in [precision.py](../../engine/runtime/precision.py) and reused it in [provenance.py](../../backend/registry/provenance.py).
  - Updated `format_execution_config_signature()` to append a compact full-precision SHA-256 digest (`|norm=<12-hex>`, `18` chars total) over canonical `repr(float(v))` values when `normalize_input=True`, while keeping `normalize_input=False` byte-identical for legacy unnormalized models. Enforces `len(sig) <= 128` explicitly.
  - Added immutable `model_metadata` to `ImmutableArtifactDescriptor` ([metadata_cache.py](../../backend/services/metadata_cache.py)) and selected `v.model_metadata` in all 8 SQL queries in [inference_hot_path.py](../../backend/database/repositories/inference_hot_path.py).
  - Wired normalization identity into all production callers: [manager.py](../../engine/runtime/manager.py), [scheduler.py](../../engine/batching/scheduler.py), [inference.py](../../backend/api/routes_v1/inference.py), [controller.py](../../backend/deployments/controller.py), [registry_adapter.py](../../backend/services/registry_adapter.py), and [inference_hot_path.py](../../backend/database/repositories/inference_hot_path.py), plus benchmark scripts (`bench_phase1142_multibackend.py`, `bench_phase1144_http_matrix.py`) and integration test record writers (`test_phase1142_multibackend_cuda.py`, `test_phase1143_http_native_cuda.py`).

---

## 2. Persistent GPU Memory Accounting (**Confirmed & Fixed**)
- **Root causes (2 defects):**
  1. *Sequential mode under-accounting:* Scalar `_persistent_native_ws_bytes` kept only `max(prev, need)`, so running `PREPROCESS_ONLY` (`41.344 MiB`) followed by `POSTPROCESS_ONLY` (`0.250 MiB`) dropped `PostprocessWorkspace`.
  2. *Double subtraction:* Once a worker completed allocation and a fresh `cudaMemGetInfo()` snapshot reflected it in `cached.device_free_bytes`, subtracting the full persistent total in `in_flight_ws` double-subtracted already-allocated bytes.
- **Fixes:**
  - Added `estimate_native_workspace_components()` returning `(pre_bytes, out_buf_bytes, post_bytes)` in [native_exec.py](../../engine/contracts/native_exec.py).
  - Replaced scalar tracking with per-model `_NativeWorkspaceReservation` (`committed`/`reserved`/`reflected` per component) in [manager.py](../../engine/runtime/manager.py):
    - Sequential `PREPROCESS_ONLY` + `POSTPROCESS_ONLY` retains `pre + post` (`43,614,208 B` exact).
    - `get_gpu_memory_snapshot(refresh=True)` captures *already-completed* allocations **before** the worker RPC and marks only those as `reflected`; `check_batch_memory_budget()` subtracts only `unreflected` bytes against `cached.device_free_bytes` (zero double subtraction) while still subtracting `total_reserved` against synthetic budgets.
    - Pre-dispatch cancellation / `submit()` failure rolls back pending deltas cleanly while preserving surviving concurrent owners (`_recompute_native_reserved_locked`).
    - Direct `infer()` (`_prepare_infer`) enforces synthetic and real `device_free_bytes` admission with `rollback_accepted_to_rejected()`.
    - `unload_model()`, `restart_worker()`, and `stop()` clear persistent and pending state cleanly.

---

## 3. Native Preprocessing Eligibility (**Confirmed & Fixed**)
- **Root cause:** `enforce_native_exec_eligibility()` checked mean/std only when `normalize_input` was `True`, allowing `normalize_input=False` (disabled/missing metadata) to silently apply ImageNet normalization.
- **Fix:** Whenever `native_exec.uses_native_preprocess` is `True`, [precision.py](../../engine/runtime/precision.py) now fails closed (`EngineErrorCode.INVALID_INPUT`) if `normalize_input` is `False`, if `input_mean`/`input_std` are missing/wrong-length/non-finite/`std <= 0`, or if constants do not match `native_exec`. Exact custom constants remain accepted.

---

## 4. Raw GPU Pointer Interface (**Confirmed & Fixed**)
- **Root cause:** `PreprocessWorkspace.copy_output_to_device_ptr()` was publicly exposed in Python and pybind11.
- **Fix:** Renamed to private `_copy_output_to_device_ptr()` in both [preprocess.py](../../engine/native/preprocess.py) and [module.cpp](../../native/bindings/module.cpp) (used solely by owner-aware `copy_output_to_torch_tensor()`), rebuilt `_infergrid_cuda.so`, and asserted `not hasattr(PreprocessWorkspace, "copy_output_to_device_ptr")` in regression tests.

---

## 5. CI Security Hardening (**Confirmed & Fixed**)
- **Gitleaks SHA-256 verification:** [.github/workflows/ci.yml](../../.github/workflows/ci.yml) now verifies `gitleaks_8.21.2_linux_x64.tar.gz` against its official release SHA-256 (`5bc41815076e6ed6ef8fbecc9d9b75bcae31f39029ceb55da08086315316e3ba`) via `sha256sum -c -` before extraction/execution.
- **Dependency audit across optional groups:** Expanded `pip-audit==2.7.3` beyond default dependencies to export and audit all **111 unique locked packages** across `default`, `cpu`, `gpu`, `tensorrt`, and `cuda-dev` (`--no-deps --disable-pip --strict`, normalizing `+cpu`/`+cu*` local tags for OSV lookup).
  - **Finding:** `pillow==13.0.0` (optional `cpu`/`gpu` groups) carries unpatched upstream advisory `GHSA-rr9w-vmjp-9cg9` (`ImageMath` integer div/mod hardware exception, CVSS 4.0 `AV:L/AC:H/AT:P/PR:N/UI:P/VC:N/VI:N/VA:H`). Latest PyPI release is `13.0.0` (no fix available), and InferGrid never imports or uses `ImageMath`. Explicitly ignored only `GHSA-rr9w-vmjp-9cg9` with comment; all other 110 packages have zero known vulnerabilities.
- **`.gitleaksignore` review (11 exact `commit:file:rule:line` fingerprints, zero rule/path disables, zero real secrets):**
  - `0726fd26...` (`tests/unit/test_phase1122_audit_fixes.py:91,92`, `jwt` & `generic-api-key`): synthetic placeholder tokens for log-redaction tests (later split into concatenations in `3b326b0`).
  - `5d763125...` (`scripts/repro_phase101_r50_ort.py:59`): `BENCH_JWT_SECRET = "phase101-ephemeral-bench-secret-min-32-bytes"`.
  - `9451c950...` (`scripts/bench_phase95_api_perf.py:1002,1034,1057`): synthetic benchmark secret / key variable names (`m_key`, `single_api_key`).
  - `b3c409c3...` (`tests/integration/test_phase6_reliability.py:93`): `"phase61-test-secret-key-at-least-32-chars-long"`.
  - `c7f350da...` (`tests/integration/test_phase6_deployments_e2e.py:89`): `"phase6-test-secret-key-at-least-32-chars-long"`.
  - `276b14cd...` (`tests/integration/test_phase55_review_fixes.py:54`): `"phase55-test-jwt-secret-key-at-least-32-chars-long"`.
  - `04765b63...` (`tests/integration/test_phase5_api_e2e.py:51`): `"e2e-test-jwt-secret-key-at-least-32-characters-long"`.
  - `75547754...` (`tests/unit/test_logging.py:83`): `api_key="sk-live-12345"` synthetic redaction fixture.

---

## 6. Verification Evidence
- **Ruff format & lint:** `400 files already formatted`, `All checks passed!`
- **Strict Mypy (`backend engine benchmarks evaluation`):** `Success: no issues found in 164 source files`
- **Native CUDA rebuild (`sm_89`, CUDA `13.2`):** Passed + all 3 C++ binaries passed
- **Compute Sanitizer (`test_preprocess_cpp`):** `4/4` passed (`memcheck --leak-check full`, `racecheck`, `initcheck`, `synccheck` — `0` bytes leaked, `0` hazards, `0` errors)
- **Focused regression suite (`38` tests, 3 consecutive runs):** `38 passed` (`49.83s`), `38 passed` (`49.99s`), `38 passed` (`49.10s`)
- **Live PostgreSQL 16 + Redis 7 CPU/GPU/3-backend E2E:** *(Pending Docker Desktop startup / GitHub Actions verification.)*
