# ONNX Runtime Backend Architecture

Phase 9 integrates ONNX Runtime (`1.32.0`) as a first-class alternative execution backend alongside PyTorch (`2.15.0+cu132`) inside InferGrid's existing worker-isolated, single-GPU architecture — with **zero database migrations**.

## 1. Execution & Ownership Diagram

```mermaid
flowchart LR
    API["FastAPI Control/Data Plane<br/>(NO CUDA context initialized)"]
    REG["Registry & Artifact Store<br/>(ArtifactFormat.ONNX → onnxruntime)"]
    DEP["DeploymentController<br/>(Backend derived from artifact_format)"]
    RT["RuntimeManager & DynamicBatchScheduler"]
    WRK["Spawned Worker Process<br/>(PyTorch + ORT Coexistence)"]
    PT["PyTorchBackend<br/>(PyTorch Caching Allocator)"]
    ORT["ONNXRuntimeBackend<br/>(ORT BFC Arena, CUDA/CPU EP)"]

    API --> REG --> DEP --> RT
    RT <-->|Binary IPC| WRK
    WRK --> PT
    WRK --> ORT
```

## 2. Core Components

- **`engine/onnx/validation.py`**: SHA-256 integrity (`hmac.compare_digest`), external-data traversal & symlink boundary protection, untrusted custom-op domain rejection, and `onnx.checker.check_model()` validation before loading weights.
- **`engine/onnx/export.py`**: Deterministic eval-mode exporter (`tiny_conv`, `resnet18`, `resnet50`) preserving official pretrained weights, dynamic batch axis (`{"input": {0: "batch"}, "logits": {0: "batch"}}`), shape inference, and immutable `.manifest.json` provenance sidecars.
- **`engine/backends/onnxruntime.py`**: Implements `InferenceBackend`:
  - Supports `CPUExecutionProvider` and `CUDAExecutionProvider` (FP32; rejects CPU FP16).
  - Preloads pip-installed `nvidia/curand`, `nvidia/cu13`, and `nvidia/cudnn` shared libraries inside the worker for seamless CUDA 13.2 + cuDNN 9.26.0 interoperability without modifying system CUDA.
  - Explicitly sets `use_tf32` from `PrecisionPolicy.allow_tf32` (ORT defaults `use_tf32=1` on Ada Lovelace).
  - Configurable `onnx_cudnn_conv_algo_search` (`EXHAUSTIVE` default, `HEURISTIC`, or `DEFAULT`) propagated over IPC (`engine/workers/protocol.py`).
  - Strictly verifies `active_providers[0] == "CUDAExecutionProvider"` when CUDA is requested — never silently falls back to CPU.
  - Configurable graph optimization level (`disabled`, `basic`, `extended`, `all`) and optional CUDA I/O binding with separate `H2D`, device-exec, and `D2H` timings.
  - Structured `EngineError(OUT_OF_MEMORY, retryable=True)` mapping on ORT/BFC arena allocation failures.
- **Phase 9.1 End-to-End Integration Fixes:**
  - `backend/api/routes_v1/inference.py` passes `artifact_format=None` so deployed ONNX artifacts serve through both JSON and binary HTTP routes (while still rejecting mixed-format ambiguity).
  - `engine/workers/process.py` (`handle_get_hardware_capabilities`) and `engine/runtime/manager.py` resolve `backend_version` per backend (`onnxruntime.__version__` vs `torch.__version__`) and omit PyTorch allocator stats (`None`) when `backend="onnxruntime"`.
  - `backend/deployments/controller.py` (`refresh_validation_snapshot`) uses `dep.backend` instead of hardcoded `"pytorch"`, and `backend/services/startup.py` detects backend and version per artifact format.
- **Phase 9.2 Execution Fallback & Evidence Identity Hardening:**
  - CUDA sessions register only `CUDAExecutionProvider` (no explicit `CPUExecutionProvider`), set `session.disable_cpu_ep_fallback = "1"`, call `session.disable_fallback()`, verify `get_provider_graph_assignment_info()` has zero non-metadata compute ops on CPU (`Shape`, `Constant`, `ConstantOfShape`, `Identity` allowed), re-verify `get_providers()[0]` before/after every `infer()`, and mark `health_check() -> False` on runtime EP failure/rewrite while preserving `OUT_OF_MEMORY` mapping.
  - Zero-migration canonical execution-config signatures (`format_execution_config_signature()` in `engine/runtime/precision.py`) leave PyTorch evidence unchanged while binding ONNX Runtime evidence to `tf32`, `opt`, and (on CUDA) `algo` and `iobind`. Enforced consistently across registry adapter, deployment controller, REST/binary HTTP routes, `RuntimeManager`, and `DynamicBatchScheduler`.
- **`backend/services/registry_adapter.py`**: Maps `ArtifactFormat.ONNX` → `BackendType.ONNXRUNTIME` and `ArtifactFormat.PYTORCH_STATE_DICT` → `BackendType.PYTORCH`. Mixed-format versions reject ambiguous auto-selection unless explicit `artifact_id`, `artifact_sha256`, or `artifact_format` is provided.
- **`evaluation/adapters/onnxruntime.py`**: Drop-in `EvaluationBackendAdapter` reusing the exact Phase 6.5 ImageNetV2 runner, preprocessing, manifest, bootstrap CIs, and McNemar tests.

## 3. Memory Isolation Rules

- Worker-side `torch.cuda.memory_allocated()` load/warmup profiling runs **strictly** for `BackendType.PYTORCH`.
- `ONNXRuntimeBackend.get_memory_usage()` reports `cpu_rss_mib` and leaves `gpu_allocated_mib=None` / `gpu_reserved_mib=None` because PyTorch cannot observe ORT's internal BFC arena.
- Device-wide GPU memory is measured externally via NVML/CUDA device queries, preserving conservative admission when exact per-model ORT profiles are absent.
