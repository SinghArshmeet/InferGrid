# Multi-Backend Native CUDA Execution Architecture (Phase 11.4.2)

This document describes how InferGrid extends its Phase 11.4.1 opt-in native CUDA preprocessing (`UINT8 NHWC → normalized FP32 NCHW`) and fused online Softmax+Top-K classification postprocessing from PyTorch CUDA to **ONNX Runtime CUDA** and **TensorRT 11.5** — sharing a single owner-aware helper (`engine/native/backend_helpers.py`) while keeping **`STANDARD` execution as the default** and leaving public HTTP contracts untouched.

---

## 1. Shared Multi-Backend Architecture

```mermaid
flowchart LR
    C["Caller / RuntimeManager"] -->|"UINT8 NHWC<br/>150,528 B/img (4× smaller)"| IPC["Zero-Pickle Binary IPC Pipe"]
    IPC --> W["Spawned Worker Process"]
    subgraph Backends["Isolated CUDA Backends (STANDARD Default)"]
        PT["PyTorchBackend<br/>eager CUDA FP32"]
        ORT["ONNXRuntimeBackend<br/>DLPack OrtValue I/O Binding"]
        TRT["TensorRTBackend<br/>Direct _input_buf/_output_buf"]
    end
    W --> Backends
    H["NativeWorkspaceHolder<br/>(engine/native/backend_helpers.py)"]
    Backends <--> H
    H -->|"Fused CUDA Preprocess<br/>(stream-synced D2D)"| Backends
    Backends -->|"GPU-resident logits [B, C]"| H
    H -->|"torch.isfinite(all) + Fused Top-K<br/>60 B/img (66.7× smaller)"| IPC2["IPC Response<br/>CompactTopKOutput"]
```

### Shared Helper: `engine/native/backend_helpers.py`
- **`NativeMemoryBreakdown`**: explicitly separates PyTorch allocator tensors (`pytorch_in_buf_bytes`, `pytorch_out_buf_bytes`) from native `cudaMalloc` allocations (`native_pre_cuda_bytes`, `native_post_cuda_bytes`) and pinned host staging RAM (`pinned_host_bytes`).
- **`NativeWorkspaceHolder`**:
  - Lazy model-owned allocation/growth for `PreprocessWorkspace`, optional PyTorch `_in_buf`, optional PyTorch `_out_buf`, and `PostprocessWorkspace`.
  - Runs `run_fused_to_torch_tensor()` directly into either the owned `_in_buf` or an external backend-owned destination tensor (`TensorRTBackend._input_buf[:bs]`).
  - Runs fail-closed full-row `torch.isfinite(logits_c).all().item()`, `copy_logits_from_torch_tensor()`, `run_fused_resident()`, generation-bound `download_topk(expected_generation=...)`, and `validate_topk_outputs()`.
  - Releases every tensor and native workspace in `unload()`.
  - Exposes **zero raw integer device pointers** in public APIs.

---

## 2. Backend-Specific Execution & Stream Ordering

| Backend | Preprocess Destination | Model Execution | Postprocess Source | Cross-Stream Safety |
|---|---|---|---|---|
| **PyTorch CUDA** | `holder._in_buf[:B]` | Eager forward (`allow_tf32=False`) | Output GPU tensor `[B, C]` | `current_stream.synchronize()` before D2D copy; `copy_output_to_device_ptr` calls `impl_->stream.synchronize()` before returning |
| **ONNX Runtime CUDA** | `holder._in_buf[:B]` | `ort.OrtValue.from_dlpack()` zero-copy `IOBinding` into `holder._out_buf[:B]` | `holder._out_buf[:B]` | `copy_output_to_device_ptr` syncs native stream before `run_with_iobinding()`; `binding.synchronize_outputs()` completes before `holder.run_postprocess()` |
| **TensorRT 11.5** | **Direct** into `self._input_buf[:B]` (zero extra `_in_buf` copy!) | `execute_async_v3(self._stream.cuda_stream)` under `self._exec_lock` | **Direct** from `self._output_buf[:B]` | Native D2D copy syncs `impl_->stream` before returning; `self._stream.synchronize()` completes before `holder.run_postprocess()` |

### Preserved Security & Reliability Guarantees
- **ONNX Runtime CUDA:** preserves all four CUDA protections (missing provider rejection, session-init fallback detection, execution-time provider-failure tracking + `_provider_failed`, and unexpected CPU execution checks).
- **TensorRT 11.5:** preserves `trt_manifest_v2` HMAC-SHA256 verification, `O_NOFOLLOW` single-read exact-byte checks, source ONNX provenance, and `self._healthy = False` on `execute_async_v3` failure.
- **No silent precision or CPU fallback:** `enforce_native_exec_eligibility()` allows `{"pytorch", "onnxruntime", "tensorrt"}` strictly for `CUDA + FP32 + allow_tf32=False` under `STANDARD` mode, matching normalization constants, and `validate_topk_outputs()` fail-closed checks.
- **Dynamic batch isolation:** `BatchCompatibilityKey` continues to separate backend/model/precision/native mode/`top_k`/layout/preprocessing ID so requests across backends or native modes never merge.
- **Numerical eligibility:** historical Phase 9.1 `EXHAUSTIVE` ResNet-50 BS=1,2 failures remain diagnostic-only; `DEFAULT` covers full-batch eligible ORT execution with artifact-specific `ArtifactBatchValidationSnapshot` verification.

---

## 3. Memory Accounting Honesty

`torch.cuda.memory_allocated()` only sees PyTorch's caching allocator. For a `BS=32`, `224×224`, `C=1000` combined native execution:

| Allocation | Owner / Allocator | Size (MiB) | Visible to `torch.cuda.memory_allocated()`? |
|---|---|---|---|
| `_in_buf` (`32×3×224×224` FP32) | PyTorch caching allocator | `18.375` | Yes |
| `PreprocessWorkspace.d_u8` | Native `cudaMalloc` | `4.594` | **No** |
| `PreprocessWorkspace.d_fp32` | Native `cudaMalloc` | `18.375` | **No** |
| `PostprocessWorkspace` (`d_logits + d_probs + topk`) | Native `cudaMalloc` | `0.250` | **No** |
| **Total GPU VRAM (PyTorch / ORT `_in_buf` path)** | Combined | **`41.594`** | Only `18.375` visible |
| Pinned host staging (`h_u8`) | `cudaHostAlloc` (RAM) | `4.594` | No (host RAM) |

All three backends expose `native_workspace_bytes` to report the native `cudaMalloc` bytes explicitly alongside allocator-reported memory, and note clearly that ORT BFC arena and TensorRT internal deserialized engine allocations are **not** captured by PyTorch's allocator counter.

---

## 4. Scope Boundaries

- Public HTTP/REST contracts remain unchanged (`POST /api/v1/inference/{model_id}` and `/binary`).
- `STANDARD` remains the default across all backends.
- No TensorRT engine files or historical unsigned manifests are modified; validation/benchmark harnesses copy engines into ephemeral temp directories with ephemeral HMAC-signed `trt_manifest_v2` manifests.
