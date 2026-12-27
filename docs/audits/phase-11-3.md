# Phase 11.3 Engineering & Correctness Audit

**Scope:** Advanced CUDA kernel engineering (parallel reductions, FP32 GEMM vs cuBLAS, batched softmax, deterministic Top-K, fused softmax+Top-K, and `PostprocessWorkspace`) on branch `feat/cuda-kernels`. No production inference routing or FastAPI code was modified.

## 1. Defect Discovered & Fixed During Verification

| Severity | Component | Finding | Resolution |
|---|---|---|---|
| **P1 (Race / Correctness)** | `native/cuda/postprocess.cu` | `compute-sanitizer --tool racecheck` flagged **6 shared-memory WAR hazards** (up to 20 hazards/kernel) in `softmax_shared_mem_kernel` and `softmax_warp_shuffle_kernel` (back-to-back `block_reduce_*_shfl` calls reusing `smem` before all warps finished reading `smem[0]`). Actually caused `FAIL: softmax mismatch vs FP64 ref` under instrumentation. | Copied `smem[0]`/`s_*[0]` into a thread-local register followed by `__syncthreads()` before returning in `block_reduce_max_shfl`, `block_reduce_sum_shfl`, `block_reduce_argmax_shfl`, `compute_row_online_md`, and immediately after `m = smem[0]` in `softmax_shared_mem_kernel`. Re-verified: **0 hazards**. |
| **P3 (Build)** | `native/cuda/gemm.cu` | Missing `#include <memory>` for `std::unique_ptr<CublasHandle>`. | Added `#include <memory>`. Zero warnings/errors under `-Wall -Wextra`. |
| **P3 (Test Spec)** | `tests/unit/test_native_phase113.py` | On row 2 containing a single `NaN` logit, `softmax_topk_fused_cuda` selects Top-K on raw logits (non-NaN beats NaN, yielding finite-logit indices with `NaN` probabilities), whereas `softmax_topk_separate_cuda` runs softmax first (propagating `NaN` across all `C` probabilities), so Top-K breaks all-NaN ties to `[0, 1, 2, 3, 4]`. | Documented as an intentional semantic distinction and updated regression test to assert both exact behaviors explicitly (finite rows match identically; NaN row asserts both `[0..4]` for separate and raw-logit order for fused, both with all-`NaN` probs). |

## 2. Compute Sanitizer Verification (All 4 Tools)

Executed against `./native/build/test_phase113_cpp` (`CUDA Toolkit 13.2`, `--error-exitcode 1`):

| Tool | Result | Summary |
|---|---|---|
| `memcheck --leak-check full` | **PASS** | `0 bytes leaked in 0 allocations`, `0 errors` |
| `racecheck` | **PASS** *(after fix)* | `0 hazards displayed (0 errors, 0 warnings)` |
| `initcheck` | **PASS** | `0 errors` |
| `synccheck` | **PASS** | `0 errors` |

## 3. Additional Technical Findings

1. **Bitwise-identical GEMM at `2048³` and `4096³`:** Sanity-checked `c_cb` norm (`30,900.85546875`) and `cb - np` (`1.45e-4`). `naive`, `tiled_*`, and `reg_blocked` match `cublas_pedantic_fp32` to `0.0e+00` at `2048³` and `4096³` because `CUBLAS_PEDANTIC_MATH` executes an IEEE FP32 FMA sequential-K kernel (`ampere_sgemm`), whereas at `512³`/`1024³` cuBLAS selects a split-K kernel (`cublasLt::splitKreduce_kernel`, confirmed via `nsys`) yielding `3.1e-5`–`6.5e-5` differences.
2. **`PostprocessWorkspace` ownership:** Python wrapper `download_topk()` strictly enforces `expected_generation >= 1`; C++ checks `expected_generation != 0 && expected_generation != impl_->output_generation`. `copy_logits_from_torch_tensor()` explicitly synchronizes `torch.cuda.current_stream(dev_idx)` before D2D copy and validates `cudaPointerGetAttributes` device ownership.
3. **Top-K `O(K²)` note:** `topk_or_fused_kernel` uses a `s_picked[kMaxTopK]` scan per step (`k <= 64`). At `C=1000`, speedup vs PyTorch narrows from `4.20×` (`K=1`) to `1.67×` (`K=10`). A warp-level bitonic/heap selector would be a clean Phase 11.4 optimization for larger `K`.
4. **Nsight Compute (`ncu`):** Still blocked by Windows host permission (`ERR_NVGPUCTRPERM`); Windows security settings were left untouched. Nsight Systems (`nsys`) works cleanly and captured kernel/memcpy stats.
5. **Security & Isolation:** No credentials, hardcoded paths, or production route edits. Native modules remain strictly optional and CPU-safe (`EngineError(UNSUPPORTED_BACKEND)` when unbuilt).

## 4. Regression & Quality Checks

| Check | Result | Evidence |
|---|---|---|
| Native build (`sm_89`, Release, `gcc-14`, `nvcc 13.2`) | **PASS** | `build_native.py --jobs 4`, 0 errors |
| Standalone C++ test (`test_phase113_cpp`) | **PASS** | `PASS: Phase 11.3 reduce + GEMM/cuBLAS + softmax + topk + fused + workspace` |
| Compute Sanitizer (`memcheck`/`racecheck`/`initcheck`/`synccheck`) | **PASS** | 0 leaks, 0 hazards, 0 errors across all 4 tools |
| Ruff format & lint | **PASS** | `367 files already formatted`, `All checks passed!` |
| Strict Mypy (`backend engine benchmarks evaluation`) | **PASS** | `Success: no issues found in 162 source files` |
| Focused native tests (`3×` consecutive) | **PASS** | `53 passed` × 3 (`5.36s`, `4.98s`, `5.34s`) |
| Isolated CPU-only suite (`CUDA_VISIBLE_DEVICES=""`, disposable PG16 + Redis `/13`) | **PASS** | `301 passed, 62 skipped`, **`85.19%`** coverage (`>= 85.00%` enforced) |
| Full CUDA GPU + TensorRT + native suite (disposable PG16 + Redis `/14`) | **PASS** | **`363 passed, 0 skipped`**, **`87.36%`** coverage (`>= 85.00%` enforced) |
| Personal-path & secret scan (all Phase 11.3 files) | **PASS** | `0` matches |

*(Note: initial run against dev DB hit a pre-existing leftover `pg-test-resnet` row; re-ran cleanly against disposable `infergrid_p113_test` DB, auto-dropped on exit, leaving dev data untouched.)*
