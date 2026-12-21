# ADR-004: Spawn-Isolated Worker Process with Zero-Pickle IPC

- **Status:** Accepted
- **Date:** 2026-12-21
- **Phase:** Phase 3 — Core Inference Execution Engine

## Decision

Run model loading and inference inside a single **spawn-isolated child process** (`multiprocessing.get_context("spawn")`) communicating over a private duplex pipe using **length-prefixed UTF-8 JSON headers + raw contiguous tensor bytes** (no `pickle` on the wire).

## Alternatives Considered

1. **Background thread inside FastAPI:** Shares the GIL and CUDA context; a native crash or CUDA OOM kills the API server, and thread cancellation cannot safely unwind GPU kernels.
2. **`fork` multiprocessing:** Unsafe with CUDA — inheriting an initialized CUDA context across `fork()` causes undefined behavior and deadlocks.
3. **`multiprocessing.Queue` (default pickle):** Convenient, but deserializing arbitrary pickled payloads is unnecessary overhead and widens the trust surface.

## Trade-offs

- **Pros:** Strict single-GPU CUDA context ownership, crash isolation, zero pickle deserialization, clean explicit restart, deterministic shutdown without orphaned processes.
- **Cons:** Adds modest IPC serialization/pipe copy latency for each request (measured in `examples/engine_smoke_demo.py`).
