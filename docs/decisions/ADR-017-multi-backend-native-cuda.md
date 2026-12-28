# ADR-017: Multi-Backend Native CUDA Integration (PyTorch, ORT CUDA, TensorRT 11.5)

- **Status:** Accepted (Phase 11.4.2)
- **Date:** 2026-12-28
- **Branch:** `feat/cuda-kernels`

## Context

Phase 11.4.1 integrated InferGrid's fused CUDA preprocessing and fused online Softmax+Top-K postprocessing into `PyTorchBackend` (achieving `2.20×` ImageNetV2 speedup on ResNet-18, `4×` smaller inputs, and `66.7×` smaller outputs). Independent review noted two measurement gaps to resolve before expanding across backends:
1. PyTorch's `memory_allocated()` reported `+18.4 MiB` at `BS=32`, omitting `23.22 MiB` of native `cudaMalloc` workspaces (true GPU footprint: `41.594 MiB`, plus `4.594 MiB` pinned host staging).
2. `torch.isfinite().all().item()` costs **`0.2776 ms`** (`40.5%` of `BS=1` postprocessing overhead), substantially larger than the earlier rough `~10 µs` estimate in ADR-016 because `.item()` performs a blocking host sync and reduction.

## Decision

1. **Extract a shared owner-aware `NativeWorkspaceHolder` and `NativeMemoryBreakdown`** (`engine/native/backend_helpers.py`) reused across PyTorch, ONNX Runtime CUDA, and TensorRT 11.5. No backend duplicates workspace management, generation checks, non-finite guards, or compact output validation.
2. **ONNX Runtime CUDA integration via zero-copy DLPack `IOBinding`:** bind `holder._in_buf[:B]` and `holder._out_buf[:B]` directly via `ort.OrtValue.from_dlpack()` and `binding.synchronize_outputs()`, preserving all four Phase 9.2 CUDA fallback protections.
3. **TensorRT 11.5 integration directly into engine I/O buffers:** write native preprocessed FP32 data directly into `self._input_buf[:B]` (avoiding a redundant `_in_buf` allocation/copy) and read logits directly from `self._output_buf[:B]` under `self._exec_lock`, preserving all Phase 10.2/10.3 `trt_manifest_v2` HMAC-SHA256 trust invariants.
4. **Extend `enforce_native_exec_eligibility()` to `{"pytorch", "onnxruntime", "tensorrt"}`** strictly under `CUDA + FP32 + allow_tf32=False`. Preserve `STANDARD` as default and keep public HTTP contracts untouched.
5. **Retain full-row `torch.isfinite().all().item()` fail-closed validation** despite its measured `0.2776 ms` fixed per-call cost at `BS=1`. Correctness against unselected-class `-Inf` / `NaN` takes precedence over microbenchmark latency; a future native fused finiteness check inside the CUDA Softmax+Top-K kernel is the proper way to eliminate that host sync without sacrificing safety.
6. **Report native `cudaMalloc` bytes explicitly** via `backend.native_workspace_bytes` and never fabricate ORT BFC arena or TensorRT internal engine bytes from PyTorch allocator metrics.

## Consequences

- **Positive:** Uniform 4-mode (`standard`, `preprocess_only`, `postprocess_only`, `combined`) opt-in native CUDA execution across all three InferGrid GPU backends; exact stream happens-before guarantees (`impl_->stream.synchronize()`, `binding.synchronize_outputs()`, `self._stream.synchronize()`); strict dynamic batching isolation; honest VRAM accounting (`41.594 MiB` vs `18.375 MiB`).
- **Negative / Tradeoffs:** Fixed `~0.685 ms` per-call postprocessing overhead (dominated by `0.2776 ms` `torch.isfinite().all().item()`) reduces or reverses `postprocess_only` gains at `BS=1` and for heavy models (`C=1,000`), documented openly in Phase 11.4.2 results.
- **Alternatives Considered:** Removing `torch.isfinite()` host sync (rejected: breaks fail-closed rejection of unselected `-Inf` logits); modifying historical unsigned TRT manifests on disk (rejected: breaks provenance audit trail — use ephemeral signed copies for tests/benchmarks); modifying public HTTP contracts in the same phase (rejected: widens blast radius before multi-backend validation).
