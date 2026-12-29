# Native CUDA Execution Architecture (PyTorch Worker Integration — Phase 11.4.1)

This document describes how InferGrid integrates its Phase 11.2 fused image preprocessing kernel and Phase 11.3 fused Softmax+Top-K classification kernel directly into the isolated PyTorch CUDA worker while keeping acceleration **explicitly opt-in and disabled by default**.

---

## 1. Current vs Proposed Execution Path

### Standard Path (Default — Unchanged)
```mermaid
flowchart LR
    C["Caller / RuntimeManager"] -->|"FP32 NCHW<br/>602,112 B/img"| IPC["Zero-Pickle Binary IPC Pipe"]
    IPC --> W["Spawned Worker<br/>PyTorchBackend"]
    W -->|"H2D FP32<br/>602 KB"| GPU["GPU Tensor + Norm"]
    GPU --> M["PyTorch Model<br/>(CUDA FP32, TF32 OFF)"]
    M -->|"D2H Full Logits<br/>4,000 B/img"| IPC2["IPC Response<br/>4,000 B/img"]
```

### Opt-In Combined Native CUDA Path (`NativeAccelerationMode.COMBINED`)
```mermaid
flowchart LR
    C["Caller / RuntimeManager"] -->|"RGB UINT8 NHWC<br/>150,528 B/img (4× smaller)"| IPC["Zero-Pickle Binary IPC Pipe"]
    IPC --> W["Spawned Worker<br/>PyTorchBackend"]
    W -->|"Pinned H2D UINT8<br/>150.5 KB"| PRE["Fused CUDA Preprocess<br/>(PreprocessWorkspace)"]
    PRE -->|"D2D copy<br/>expected_generation >= 1"| M["PyTorch Model<br/>(GPU-Resident FP32)"]
    M -->|"torch.isfinite(all)<br/>fail-closed check"| POST["Fused Online Softmax+Top-K<br/>(PostprocessWorkspace)"]
    POST -->|"D2H Compact Top-K<br/>60 B/img (66.7× smaller)"| IPC2["IPC Response<br/>probs+idx (60 B/img)"]
```

**Hard Architectural Invariants**
- **Zero CUDA in FastAPI parent:** All CUDA contexts, `PreprocessWorkspace`, `PostprocessWorkspace`, and persistent GPU input tensors live strictly inside the spawned worker process.
- **No silent fallbacks:** If `_infergrid_cuda` is unbuilt, device is CPU, backend is ONNX Runtime / TensorRT, precision is FP16, or `allow_tf32=True` under `STANDARD` mode, InferGrid raises a structured `EngineError` immediately.
- **No double normalization:** When `spec.normalize_input=True` and native preprocessing is enabled, PyTorch's `(dev_tensor - mean) / std` step is skipped and `enforce_native_exec_eligibility()` requires exact `input_mean`/`input_std` equality.
- **No public raw pointer APIs:** All tensor copies go through `PreprocessWorkspace.run_fused_to_torch_tensor()` and `PostprocessWorkspace.copy_logits_from_torch_tensor()`, synchronizing `torch.cuda.current_stream(dev_idx)` and requiring `expected_generation >= 1`.

---

## 2. Versioned Contracts (`engine/contracts/native_exec.py`)

| Type | Key Fields / Values |
|---|---|
| `NativeAccelerationMode` | `standard` (default), `preprocess_only`, `postprocess_only`, `combined` |
| `InputLayout` | `nchw_float` (default), `nhwc_uint8_rgb` (required for native preprocess) |
| `OutputMode` | `full_logits` (default), `topk_probs_indices` (required for native postprocess) |
| `NativeExecutionConfig` | `contract_version="v1"`, `mode`, `input_layout`, `preprocessing_id`, `input_mean`, `input_std`, `output_mode`, `top_k` (`1..64`), `validation_profile_id`, `block_size` (power of 2 in `[32, 1024]`), `fail_closed_nonfinite=True` |
| `CompactTopKOutput` | `batch_size`, `k`, `full_classes`, `probabilities_data` (`B*K*4 B`), `indices_data` (`B*K*8 B`), `normalization_mode="full_distribution_online_softmax"`, `tie_breaking="lower_index_wins"` |
| `TensorDType.UINT8` | Added to support contiguous RGB `UINT8 NHWC` binary IPC payloads (`itemsize=1`, inherently finite) |

---

## 3. Dynamic Batching & Memory Accounting

- **`BatchCompatibilityKey`** ([contracts.py](../../engine/batching/contracts.py)) includes `native_exec_version`, `native_mode`, `input_layout`, `preprocessing_id`, `native_input_mean`, `native_input_std`, `output_mode`, `top_k`, and `validation_profile_id`. Mixed requests (`standard`, `preprocess_only`, `postprocess_only`, `combined`, `top_k=1` vs `top_k=5`) **never merge** into the same batch.
- **Per-caller output splitting** ([scheduler.py](../../engine/batching/scheduler.py)): slices both `probabilities_data` (`4*K` B/sample) and `indices_data` (`8*K` B/sample) per caller offset when `output_mode="topk_probs_indices"`.
- **Single reservation authority** ([manager.py](../../engine/runtime/manager.py)): `estimate_native_workspace_bytes()` feeds directly into `RuntimeManager._workspace_reservations` / `_active_workspace_bytes` (same `batch-{batch_id}` key prevents double counting!).
  - Preprocess: `B*C*H*W` (`uint8`) + `2 * B*C*H*W*4` (`PreprocessWorkspace` FP32 output + reusable D2D PyTorch tensor).
  - Postprocess: `2 * B*C*4` (`d_logits` + `d_probs` reserve) + `B*K*12` (`d_vals` + `d_idx`).

---

## 4. Non-Finite & Error Semantics

1. Before running `PostprocessWorkspace`, `PyTorchBackend.infer_with_native()` executes `torch.isfinite(logits_gpu).all()` across the **entire `[B, C]` logit matrix** — rejecting `NaN`, `+Inf`, and unselected-class `-Inf` fail-closed (`EngineError(BACKEND_ERROR)`).
2. `PostprocessWorkspace` ranks original logits before probability rounding (exact full-distribution online `(m, d)` normalization, deterministic lower-index-wins ties).
3. `validate_topk_outputs()` re-checks output shape, dtype, finiteness, index bounds `[0, C)`, uniqueness, probability range `[0, 1]`, and row sum `<= 1 + 1e-5` before returning to the caller.
4. `PyTorchBackend.unload()` releases `_native_pre_ws`, `_native_in_buf`, and `_native_post_ws` cleanly.

---

## 5. Scope Boundaries (Deferred to Subsequent Phases)

- Existing public REST/HTTP endpoints remain untouched (no default change, no HTTP header changes yet — HTTP integration is deferred to Phase 11.4.3).
- ONNX Runtime and TensorRT native kernel integration are deferred.
- Native acceleration remains **disabled by default** (`NativeExecutionConfig()` defaults to `STANDARD`).
