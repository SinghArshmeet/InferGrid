# ADR-003: Backend Abstraction and PyTorch Adapter

- **Status:** Accepted
- **Date:** 2026-12-21
- **Phase:** Phase 3 — Core Inference Execution Engine

## Decision

Define an explicit `InferenceBackend` abstract base class (`engine/contracts/backend.py`) with 8 required methods (`load`, `validate`, `warmup`, `infer`, `get_metadata`, `get_memory_usage`, `health_check`, `unload`) and a registry-based factory (`engine/backends/factory.py`). Only `PyTorchBackend` is registered in Phase 3; `ONNXRUNTIME` and `TENSORRT` remain typed `BackendType` enum extension points returning `UNSUPPORTED_BACKEND` until implemented.

## Alternatives Considered

1. **Direct PyTorch calls inside the worker:** Tightly couples IPC and lifecycle to PyTorch, forcing rewrites for ORT/TensorRT.
2. **Stub/mock ORT & TensorRT classes:** Violates engineering discipline (no fake core features).

## Trade-offs

- **Pros:** Adding future backends requires implementing `InferenceBackend` and registering it — zero changes to `RuntimeManager` or IPC framing.
- **Cons:** Slight boilerplate converting tensors to backend-neutral `TensorPayload` bytes at the boundary.
