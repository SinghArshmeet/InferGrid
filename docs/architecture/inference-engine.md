# InferGrid Inference Engine Architecture (Phase 3)

## Overview

Phase 3 separates the HTTP control plane from inference execution via a modular, backend-neutral engine (`engine/`) owning one spawn-isolated worker process.

```mermaid
flowchart TB
    Caller["Caller / Future FastAPI API"] --> Manager["RuntimeManager (sync + async API)"]
    Manager --> Val["Fast Validation & Precision Policy"]
    Manager --> Client["WorkerClient (Bounded Queue + Futures)"]
    Client <--> Pipe["Duplex Pipe (JSON Header + Raw Bytes, No Pickle)"]
    Pipe <--> Worker["Spawned Worker Process (Owns CUDA Context)"]
    Worker --> Lifecycle["ModelLifecycleController"]
    Worker --> Factory["Backend Factory"]
    Factory --> PyTorch["PyTorchBackend (CPU/CUDA FP32 & FP16)"]
    Factory -.-> ORT["Future: ONNX Runtime"]
    Factory -.-> TRT["Future: TensorRT"]
```

## Module Responsibilities

- **`engine/contracts/`:** Pure-Python, immutable, backend-neutral contracts (`ModelSpec`, `ModelIdentity`, `TensorSpec`, `BackendConfig`, `PrecisionPolicy`, `TensorPayload`, `InferenceRequest`, `InferenceResponse`, `InferenceTiming`, `MemoryUsage`, `ModelMetadata`, `ModelStatus`, `RuntimeHealth`, `InferenceBackend` ABC).
- **`engine/backends/`:** `InferenceBackend` adapter registry (`factory.py`) and `PyTorchBackend` (`pytorch.py`) — no placeholder ONNX/TRT execution stubs; unimplemented backends raise `UNSUPPORTED_BACKEND`.
- **`engine/runtime/`:**
  - `manager.py`: Public sync/async `RuntimeManager` with bounded queue admission and fast pre-enqueue validation.
  - `lifecycle.py`: Authoritative model instance lifecycle state machine.
  - `precision.py`: Registry-friendly Phase 2.5 validation records (no hardcoded throughput numbers).
  - `validation.py`: Pure-Python/NumPy pre-dispatch shape, size, dtype, and finiteness validation.
  - `exceptions.py`: Typed `EngineError` with stable `EngineErrorCode` values.
- **`engine/workers/`:** Zero-pickle binary IPC protocol (`protocol.py`), spawn worker loop (`process.py`), bounded sender/receiver client (`client.py`), and explicit-restart supervisor (`supervisor.py`).
- **`engine/telemetry/`:** Monotonic clock helpers and thread-safe runtime counters.

## Model Instance Lifecycle

```mermaid
stateDiagram-v2
    [*] --> UNLOADED
    UNLOADED --> LOADING: load_model()
    LOADING --> WARMING: backend.load() OK
    LOADING --> FAILED: load error (cleanup)
    WARMING --> READY: backend.warmup() OK
    WARMING --> FAILED: warmup error (cleanup)
    READY --> DRAINING: unload_model()
    READY --> FAILED: fatal error
    DRAINING --> UNLOADED: backend.unload()
    FAILED --> LOADING: explicit reload
    FAILED --> UNLOADED: unload_model()
```

- Only `READY` models accept inference requests.
- Duplicate `load_model()` on a `READY` model raises `MODEL_ALREADY_LOADED`.
- Unloading an unloaded model is safe and idempotent.
- Loading/warm-up failure cleans up partial resources and moves to `FAILED`.
- This in-memory lifecycle is separate from the future persistent deployment state machine.

## Request Execution Sequence

```mermaid
sequenceDiagram
    participant C as Caller
    participant M as RuntimeManager
    participant W as WorkerClient (Bounded Queue)
    participant P as Spawned Worker
    participant B as PyTorchBackend

    C->>M: async_infer(request)
    M->>M: Check duplicate ID, loaded spec, precision policy, shape/dtype/NaN
    M->>W: submit(INFER, header, raw_bytes)
    alt Queue full
        W-->>M: EngineError(QUEUE_FULL)
        M-->>C: Reject immediately
    else Enqueued
        W->>P: Frame [len][JSON][bytes]
        P->>P: Check READY, deadline, precision, validate
        P->>B: infer(payload)
        B-->>P: output_bytes + stage timings
        P-->>W: Response frame [len][JSON][bytes]
        W-->>M: Resolve future (or drop if cancelled/timed out)
        M-->>C: InferenceResponse
    end
```

## Resource Ownership & Precision Policy

- **CUDA Context Ownership:** Only the spawned worker process initializes CUDA; parent uses `mp.get_context("spawn")`.
- **Memory Reporting:** Distinguishes PyTorch live allocations (`allocated_mib`) from caching allocator reservations (`reserved_mib`). `empty_cache()` is called on `unload()`, never on every request.
- **Precision Eligibility:** Defaults to `FP32`. `CPU + FP16` always raises `UNSUPPORTED_PRECISION`. `ResNet-50 CUDA FP16 bs=32` preserves its Phase 2.5 `combined_v1` `VALIDATED_FAIL` record and is rejected in `STANDARD` mode unless explicitly opted into `EXPERIMENTAL`. No silent precision switching or hidden CPU fallback.
