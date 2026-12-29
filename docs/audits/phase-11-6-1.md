# Phase 11.6.1 — Overnight Audit Corrections & Release Readiness

Resumed `feat/cuda-kernels` at `b36fb80` to resolve all independent review findings. Historical evidence and original Phase 11.5 soak outputs are preserved intact.

---

## 1. Normalization Defect Impact Audit (`backend/registry/provenance.py`)
- **Introduced:** Commit `6a76b5d` (Phase 5, `build_engine_model_spec()`).
- **Fixed:** Commit `f05b94e` (Phase 11.4.3) — propagates `normalize_input`, `input_mean`, and `input_std` from `version.model_metadata` into `ModelSpec`.
- **Signature Isolation (Phase 11.6.1):** `format_execution_config_signature()` ([precision.py](../../engine/runtime/precision.py)) now accepts `normalize_input`, `input_mean`, and `input_std` (appending `|norm=1|mean=...|std=...` when enabled while keeping `normalize_input=False` byte-identical so existing unnormalized tests remain valid). Verified deterministically that legacy unnormalized evidence is **rejected** (`PRECISION_NOT_VALIDATED`) when a normalized signature is expected.
  - *Follow-up note:* `backend/database/repositories/inference_hot_path.py` does not yet select `model_metadata` in its Phase 9.5 single-SQL query; wiring all 6 backend/runtime callers simultaneously is deferred cleanly rather than risking an unverified change to the hot SQL path.

### Evidence Classification
| Evidence Set | Affected? | Reason |
|---|---|---|
| Phase 2 / 2.5 synthetic benchmarks & audit | **Unaffected** | Constructed `ModelSpec` / PyTorch directly; bypassed `provenance.py`. |
| Phase 6.5 / 6.6 / 6.7 ImageNetV2 accuracy studies | **Unaffected** | `evaluation/adapters/{runtime,onnxruntime,tensorrt}.py` explicitly set `normalize_input=False` (transforms already normalize). |
| Phase 11.4.1 & 11.4.2 worker studies | **Unaffected** | Constructed `ModelSpec(..., normalize_input=True)` directly. |
| Phase 11.4.4 HTTP 168-cell study & Phase 11.5/11.5.1 soaks | **Unaffected** | Executed **after** the `f05b94e` fix. |
| Any pre-`f05b94e` registry deployment with `model_metadata.normalize_input=True` | **Affected** | `build_engine_model_spec()` silently dropped normalization (`normalize_input=False`). |

---

## 2. Exact Persistent GPU Memory Accounting (`41.594 MiB`)
Fixed two under-accounting bugs in `estimate_native_workspace_bytes()` ([native_exec.py](../../engine/contracts/native_exec.py)) and `RuntimeManager` ([manager.py](../../engine/runtime/manager.py)):
1. **Allocation sizing mismatch:** `NativeWorkspaceHolder` allocates `max(batch, max_batch_size)` and `alloc_k = min(max(k, 16), 64)` immediately on the first native call (even `BS=1`). Previous estimates used request `batch_size` and raw `k`.
2. **Premature release:** Transient `_release_workspace()` previously dropped native workspace reservations to `0` after request completion, even though native buffers persist until `unload_model()` / `restart_worker()`.

**Corrected Exact Formulas (`BS=1..32`, `3×224×224`, `C=1,000`, `K=5`, `combined`):**
- **PyTorch:** `43,614,208 B` (**`41.59375 MiB`**: `18.375` `_in_buf` + `22.96875` `PreprocessWorkspace` + `0.250` `PostprocessWorkspace`).
- **TensorRT:** `24,346,624 B` (**`23.21875 MiB`**: excludes engine-owned `_input_buf` already accounted at load time).
- **ONNX Runtime:** `43,742,208 B` (**`41.71582 MiB`**: includes `128,000 B` DLPack `_out_buf`).
- **Pinned host staging RAM:** `4.594 MiB` (`cudaHostAlloc`), explicitly tracked separately from GPU VRAM.

**Deterministic Synthetic Budget Gate (`test_exact_native_gpu_memory_accounting_and_synthetic_budget_gate`):**
- `64 MiB` budget (between old ~`48.4 MiB` and corrected `71.594 MiB` total including `30 MiB` heuristic): **REJECTED before execution**.
- `105 MiB` budget: **1st `BS=1` admitted** (`41.594 MiB` persisted after release), **2nd `BS=1` admitted** (`native_delta=0`, zero double counting — would have failed at `113.2 MiB` if double-counted!).

---

## 3. HTTP `ClientDisconnect` Handling
- `read_exact_binary_body()` ([binary_protocol.py](../../backend/api/binary_protocol.py)) now catches `starlette.requests.ClientDisconnect` and raises `HTTPException(status_code=499)` cleanly with zero unhandled traceback noise.
- Runs strictly before `_dispatch_inference()` / `acquire_lease()`, ensuring zero lease leaks or unresolved futures. Verified by `test_read_exact_binary_body_client_disconnect_returns_499`.

---

## 4. Fresh-Subprocess CUDA Isolation Proof
- `test_fresh_parent_process_remains_cuda_uninitialized_during_worker_inference` ([test_phase1161_audit_fixes.py](../../tests/unit/test_phase1161_audit_fixes.py)) launches a **brand-new Python subprocess**, imports/creates FastAPI app, spawns `RuntimeManager`, executes real combined native CUDA ResNet-18 inference inside the worker, and asserts **`torch.cuda.is_initialized() is False`** in the fresh parent process (`ISOLATED_PARENT_CUDA_UNINITIALIZED=OK`).

---

## 5. Raw Benchmark & Security Verification
- **Phase 11.4.2 raw JSON:** `144` rows, `144` unique keys, `statuses={'pass'}`, `6` ImageNetV2 entries × `1,000` samples, `3` leak-audit backends × `20` cycles.
- **Phase 11.4.4 raw JSON:** `168` cells, **`9,888` total requests, `9,888` OK, `0` errors**, all `8` headline configs × `5` alternating trials.
- **Power caveat:** `18.09 RPS/W` (`resnet18/tensorrt/combined@c8`) used a **single post-cell GPU-only `nvidia-smi` sample** (`8.02 W` after `0.3309 s`), **not** continuous integrated or total-system energy efficiency (updated explicitly in [phase-11-4-4-http-results.md](../benchmarks/phase-11-4-4-http-results.md)).
- **Local Security Scanners:** `gitleaks`, `trufflehog`, `pip-audit`, `safety`, `bandit`, `trivy`, and `semgrep` are **not installed** in this environment (reported explicitly — no unverified claims). Local git diff regex scan & tracked-file hygiene verified **`0` secrets/paths/binaries**.

---

## 6. Corrected 60-Minute Reliability Soak (Phase 11.5.1)
**Duration:** `60.1 min` (`3,607.9 s`), **`439` samples** (~8 s cadence), **`aborted=None`**, **`nulls=0` on all 19 metrics**.  
**Raw JSON:** gitignored `benchmarks/results/phase-11-5-1/phase115_soak_corrected.json` (original Phase 11.5 JSON preserved separately).

| Counter | Value | Notes |
|---|---:|---|
| **Successful Inference Requests (`200 OK`)** | **`344,124`** | Mixed `standard`, `preprocess_only`, `postprocess_only`, `combined`, `BS=1/2/4` |
| **Expected `4xx` / Short-Deadline Timeouts** | `10,859` | Intentional invalid `uint8` (`422`) + `X-Timeout-Ms: 10` |
| **Client-Cancelled Requests** | `7,207` | Clean HTTP `499` / cancellation handling |
| **Unexpected Errors** | **`0`** | Zero unexpected server errors over 1 full hour |
| **Lifecycle Transitions (`PyTorch ↔ TRT ↔ ORT`, `R18 ↔ R50`)** | **`10 / 10 ok`** | Evenly spaced `338.5 s` – `3,302.3 s` (**incl. final 15 min**); each verified `observed_state="active"` |
| **Proactive JWT Refreshes (`7-min` interval)** | **`9 ok / 0 err`** | Normal 15-min TTL untouched |
| **Admin API Requests** | **`12 ok / 0 err`** | API key creation + initial deploy + 10 transitions |
| **Telemetry API Polls (`/runtime/status` & `/memory`)** | **`439 ok / 0 fail`** | Zero fabricated zeros; `null` used whenever unavailable |

**Resource Trends (`first 10` vs `last 10` samples, both PyTorch `resnet18`):**
- `window_rps`: `103.7 → 96.8` (`102.2` med); `window_p50_ms`: `46.2 → 50.0`; `window_p99_ms`: `96.0 → 97.1 ms` (`+1.2 ms`).
- `gpu_alloc_mib`: **`63.1 → 63.1 MiB` (`+0.0 MiB`)**; `gpu_res_mib`: `156.2 → 164.0 MiB` (`+7.8 MiB`); `gpu_free_mib`: `6,849.8 → 6,820.0 MiB` (`-29.8 MiB`); `nvml_mem_used_mib`: `1,410.8 → 1,438.2 MiB` (`+27.4 MiB`, max `1,770` during R50).
- `server_rss_mib`: `117.9 → 124.1 MiB` (`+6.2 MiB`); `worker_rss_mib`: `1,395.4 → 2,321.1 MiB` (one-time step loading TRT + ORT + R50 runtimes, flat after load).
- `server_fds`: `34.7 → 39.8` (max `40`); `worker_fds`: `29.0 → 32.0` (max `32`); `worker_threads`: `28 → 29` (max `44` during ORT init); `queue_depth`: `0.0`.
- `temp_c`: `32.1 → 33.9 °C` (max `52 °C`); `power_w`: `14.3 → 14.3 W` (`+0.0 W`); `sm_mhz`: `1,119 → 1,113 MHz`.
- **Post-Soak Recovery:** `stop_status=200`, `loaded_models_after_stop=0`, `queue_depth_after_stop=0`, idle **`31 °C`, `4.64 W`, `0%` util, `1,226 MiB` NVML VRAM**.

![Corrected throughput and latency](../benchmarks/charts/phase-11-5-1/01_soak_throughput_and_latency.png)
![Corrected memory RSS and VRAM](../benchmarks/charts/phase-11-5-1/02_soak_memory_rss_and_vram.png)
![Corrected FDs threads and queue](../benchmarks/charts/phase-11-5-1/03_soak_fds_threads_and_queue.png)
![Corrected GPU thermal power clocks](../benchmarks/charts/phase-11-5-1/04_soak_gpu_thermal_power_clocks.png)

## 7. Final Full Regression, Deadlock Fix & Coverage Results

### P0 Catch During Final GPU Verification
- **Defect:** In `RuntimeManager._prepare_infer()` ([manager.py](../../engine/runtime/manager.py)), the initial Phase 11.6.1 edit acquired `with self._lock:` while already holding the non-reentrant `self._lock`, causing `test_cuda_worker_memory_isolation_peak_reset_and_cycles` to self-deadlock on the first direct CUDA `infer()` call (unexposed in CPU-only and batched HTTP runs).
- **Fix:** Removed the nested `with self._lock:` inside `_prepare_infer()` and guarded the direct persistent workspace update with `if eff_native is not None and eff_native.is_accelerated:`. Verified immediately via `test_phase8_memory_gpu.py` (`4 passed in 12.25s`) and both full regression suites below.
- **Test expectation fix:** Updated `tests/integration/test_phase1141_native_pytorch.py` (`4 * 5 * 12` → `4 * 16 * 12`) to match `PostprocessWorkspace`'s actual `alloc_k = min(max(k, 16), 64)` allocation.

### Final Verified Gate Summary
| Gate | Result | Notes |
|---|---|---|
| **Isolated CPU-only + PG16 + Redis (`/13`)** | **`319 passed, 70 skipped, 0 failed`** (`181.66s`) | Coverage **`85.32%`** (`>= 85.00%` mandatory gate passed; below aspirational `86.50%` without padding) |
| **Full CUDA GPU + TRT 11.5 + ORT + Native + PG16 + Redis (`/14`)** | **`389 passed, 0 skipped, 0 failed`** (`321.59s`) | Coverage **`87.56%`** (`>= 85.00%` mandatory gate passed; below aspirational `88.00%` without padding) |
| **Ruff lint & format** | **PASSED** | `All checks passed!`, `399 files already formatted` |
| **Strict Mypy (`backend engine benchmarks evaluation`)** | **PASSED** | `Success: no issues found in 164 source files` |
| **Clean CMake + Ninja Release build (`sm_89`, CUDA `13.2`, `g++-14`)** | **PASSED** | All 3 C++ binaries passed |
| **Compute Sanitizer (4 tools × 2 C++ binaries)** | **8 / 8 PASSED** | `0` bytes leaked, `0` hazards, `0` errors |
| **Alembic round-trip (`head → base → head`)** | **PASSED** | Verified against disposable PostgreSQL 16 DB |
| **Markdown link integrity** | **PASSED** | `153` Markdown files, `0` broken links |
| **Diff hygiene / secret & path scan** | **PASSED** | `0` matches; external scanners (`gitleaks`, `trufflehog`, `pip-audit`, `safety`, `bandit`, `trivy`, `semgrep`) not installed locally |

> All Phase 11.6.1 commits remain **local on `feat/cuda-kernels`**. `main` and `origin/main` remain at `9678ee00708925db932f7d270837522c006e3743` with all 9 annotated release tags (`v0.2.0-registry` through `v1.0.0-tensorrt`) preserved. No push, PR, merge, release tag, or Phase 12 production implementation was performed.
