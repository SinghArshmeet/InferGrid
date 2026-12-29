# Phase 11.4.2 Audit — Multi-Backend Native CUDA Integration & Verification

## 1. Phase 11.4.1 Findings Investigation

### 1.A GPU Memory Accounting (`+18.4 MiB` vs True `41.594 MiB`)
- **Finding:** Phase 11.4.1 reported `+18.4 MiB` additional GPU memory at `BS=32`, which corresponds strictly to `self._native_in_buf` (`32 × 3 × 224 × 224 × 4 = 18.375 MiB`) inside PyTorch's caching allocator.
- **Hidden `cudaMalloc` allocations:** `torch.cuda.memory_allocated()` omits **`23.22 MiB`** of native CUDA allocations:
  - `PreprocessWorkspace.d_u8`: `4.594 MiB`
  - `PreprocessWorkspace.d_fp32`: `18.375 MiB`
  - `PostprocessWorkspace` (`d_logits + d_probs + topk`): `0.250 MiB`
  - Plus `4.594 MiB` pinned host staging RAM (`cudaHostAlloc`).
- **True total GPU footprint (PyTorch / ORT `_in_buf` path, `BS=32`):** **`41.594 MiB`**.
- **Correction:** Added `NativeMemoryBreakdown` (`engine/native/backend_helpers.py`) and `native_workspace_bytes` properties across PyTorch, ONNX Runtime, and TensorRT backends. Chart `06_memory_by_backend` and `11_workspace_memory_overhead` explicitly disclose allocator visibility limits (ORT BFC arena and TRT deserialized engines are excluded from PyTorch allocator stats).

### 1.B `BS=1` Postprocessing Overhead Profile (50 Reps + `nsys` Kernel Trace)
ADR-016 estimated `torch.isfinite()` at `~10 µs`. Direct timing proved it is the **#1 fixed bottleneck**:

| Step | Measured Wall Time (ms) | Share |
|---|---:|---:|
| **`torch.isfinite(logits_c).all().item()`** | **`0.2776`** | **`40.5%`** |
| `download_topk` (D2H 60 B) | `0.1177` | `17.2%` |
| `run_fused_resident` (wall) | `0.1135` | `16.6%` |
| `copy_logits_from_torch_tensor` | `0.0797` | `11.6%` |
| `validate_topk_outputs` (CPU) | `0.0662` | `9.7%` |
| `current_stream().synchronize()` | `0.0300` | `4.4%` |
| **Total fixed per-call overhead** | **`~0.685`** | **`100%`** |

`nsys` confirmed why: `torch.isfinite().all().item()` launches **four separate elementwise kernels** (`AbsFunctor`, `BinaryFunctor<float,bool>`, `AUnaryFunctor<float,bool>`, `BinaryFunctor<bool,bool>`) plus `reduce_kernel<bool>` **15/15 times** (`~162.5 µs` GPU + blocking host sync), compared to just **`11.6 µs` avg** (`12.8 µs` med) for our entire fused Softmax+Top-K kernel (`topk_or_fused_kernel<1,1>`).
- **Decision:** Keep fail-closed `torch.isfinite()` enabled for safety (catches unselected-class `-Inf`/`NaN`). A future native kernel phase can fuse the finiteness flag directly into `topk_or_fused_kernel` to remove both the 4 extra kernels and the extra host sync.

---

## 2. Stream Ordering & Cross-Backend Correctness
- **Preprocess → Backend:** `PreprocessWorkspace.copy_output_to_device_ptr()` (`native/cuda/preprocess.cu:1018`) executes `impl_->stream.synchronize()` before returning. Therefore both ORT CUDA `run_with_iobinding()` and TensorRT `execute_async_v3(self._stream.cuda_stream)` observe finalized preprocessed inputs with zero cross-stream race.
- **Backend → Postprocess:** ORT calls `binding.synchronize_outputs()` and TensorRT calls `self._stream.synchronize()` prior to `holder.run_postprocess()`.
- **No Raw Pointer APIs:** TensorRT writes directly into `self._input_buf[:bs]` via `external_dst_view`, and ORT binds `OrtValue.from_dlpack()` tensors directly.
- **Benchmark Defect Caught & Fixed:** During result auditing, `scripts/bench_phase1142_multibackend.py` was found generating random input tensors *inside* `for backend in BACKENDS:` (making `max_logit_err_vs_pt_fp32` unpaired across backends in the first pass). Fixed by hoisting input generation per `(model, bs)` and re-running the paired 144-config matrix (`ORT vs PT <= 6.91e-06`, `TRT vs PT <= 7.63e-06`, within-backend `0.00e+00`, `144/144` passed).

---

## 3. Nsight Systems (`nsys`) Multi-Backend Trace Summary
Captured `--trace=cuda,osrt --trace-fork-before-exec=true` across 15 combined `BS=32` ResNet-18 worker calls (5 per backend); temporary `.nsys-rep`/`.sqlite` deleted after extraction.
- `infergrid::topk_or_fused_kernel<true, true>`: **15 instances, `11.6 µs` avg (`9.5–13.0 µs`, `0.0%` GPU time)**.
- `[CUDA memcpy Device-to-Host]`: **49 ops, `1.3 µs` avg, `64.5 µs` total (`0.2%` of memcpy time)**.
- `[CUDA memcpy Device-to-Device]`: **35 ops, `31.0 µs` avg, `1.08 ms` total (`4.0%`)**.
- `[CUDA memcpy Host-to-Device]`: **187 ops** (includes model/engine weight uploads), **`25.4 ms` total (`93.4%`)**.
- **ORT `DEFAULT` fallback evidence:** `implicit_convolve_sgemm` (`33.1%`) and `precomputed_convolve_sgemm` (`25.3%`) dominated GPU kernel time, correlating with ORT's `OP Conv(...) running in Fallback mode` warning.

---

## 4. Compute Sanitizer Verification (8 / 8 Passed)
Scope note: standalone C++ native unit binaries (`test_preprocess_cpp` and `test_phase113_cpp`) exercise the underlying CUDA kernels, RAII workspaces, and error paths directly (not full ORT/TRT runtime binaries).

| Binary | `memcheck --leak-check full` | `racecheck` | `initcheck` | `synccheck` |
|---|---|---|---|---|
| `test_preprocess_cpp` | **0 bytes leaked, 0 errors** (`exit=0`) | **0 hazards** (`exit=0`) | **0 errors** (`exit=0`) | **0 errors** (`exit=0`) |
| `test_phase113_cpp` | **0 bytes leaked, 0 errors** (`exit=0`) | **0 hazards** (`exit=0`) | **0 errors** (`exit=0`) | **0 errors** (`exit=0`) |

---

## 5. Known Limitations & Honest Notes
- Public HTTP contracts remain untouched (`STANDARD` default).
- Historical unsigned `artifacts/tensorrt/engines/*.manifest.json` files were left untouched; tests and benchmarks copy engines into ephemeral temp dirs with ephemeral HMAC-signed `trt_manifest_v2` manifests.
- ResNet-50 `EXHAUSTIVE` ORT BS=1,2 remains diagnostic-only; `DEFAULT` was used for eligible full-batch coverage (with slower fallback conv kernels noted openly).
- ResNet-50 TensorRT ImageNetV2 `combined` showed a `postprocess_ms_p50 = 130.0 ms` spike vs `60.9 ms` in `postprocess_only`, making `preprocess_only` (`740.4 img/s`) faster than `combined` (`682.9 img/s`) on that run.
- Laptop GPU boost clocks varied across runs (`1530 MHz` TRT R18 `c=32` vs `2220 MHz` PyTorch R18 `c=32`), recorded alongside every concurrency result.
