# ADR-016: Opt-In Native CUDA Pre/Postprocessing in PyTorch Worker

- **Status:** Accepted (Phase 11.4.1)
- **Date:** 2026-12-28
- **Branch:** `feat/cuda-kernels`

## Context

Phases 11.2 and 11.3 validated custom CUDA kernels for fused RGB image preprocessing (`UINT8 NHWC → normalized FP32 NCHW`) and fused exact online Softmax+Top-K classification postprocessing. Prior to Phase 11.4.1, these kernels existed only as standalone Python-wrapped test/benchmark modules — the spawned `PyTorchBackend` inference worker still transferred `4×` larger FP32 inputs and `66.7×` larger full-logit outputs over PCIe and binary IPC.

## Decision

1. **Explicit, versioned, opt-in contracts** (`engine/contracts/native_exec.py`, `contract_version="v1"`): default execution remains `STANDARD` (`full_logits`, `nchw_float`, zero native allocation). Callers opt into `PREPROCESS_ONLY`, `POSTPROCESS_ONLY`, or `COMBINED` explicitly.
2. **Extend `TensorDType` with `UINT8`** and add optional `CompactTopKOutput` binary IPC framing (`probs_bytes + indices_bytes` = `B*K*12` bytes) without breaking existing `InferenceBackend` ABC or HTTP endpoints.
3. **Owner-aware GPU-resident workspaces inside `PyTorchBackend`:** lazily allocated, model-scoped `PreprocessWorkspace` + `PostprocessWorkspace` + reusable D2D input buffer, freed in `unload()`. No public raw pointer APIs are exposed.
4. **Fail-closed safety:** enforce `PYTORCH + CUDA + FP32 + allow_tf32=False`, matching normalization constants (preventing double normalization), full-row `torch.isfinite()` validation (catching unselected `-Inf`), and `validate_topk_outputs()`.
5. **Single batching & memory authority:** extend `BatchCompatibilityKey` so incompatible native modes/Top-K values never merge, and route native workspace estimates through `RuntimeManager._workspace_reservations` using the shared `batch-{batch_id}` key.
6. **Defer HTTP, ONNX Runtime, and TensorRT integration** to later phases so PyTorch CUDA parity, safety, and transfer savings are isolated and verified first.

## Consequences

- **Positive:** `4×` smaller IPC/H2D input payloads (`150.5 KB` vs `602 KB`/img for `224×224` RGB), `66.7×` smaller IPC/D2H output payloads (`60 B` vs `4,000 B`/img for ImageNet Top-5), zero CPU round-trips between preprocess/model/postprocess, strict determinism (`lower_index_wins`), and zero impact on default/CPU-only paths.
- **Negative / Tradeoffs:** Adds an optional `torch.isfinite()` GPU reduction (`~10 µs`) per compact classification call when `fail_closed_nonfinite=True`; adds modest extra VRAM reservation for persistent workspaces when opted in.
- **Alternatives Considered:** Enabling native kernels automatically (rejected: changes numerical/API contract silently); exposing raw device pointers across IPC (rejected: violates process isolation and ownership invariants); modifying ONNX/TensorRT simultaneously (rejected: widens blast radius).
