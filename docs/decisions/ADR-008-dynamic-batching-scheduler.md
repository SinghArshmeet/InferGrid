# ADR 0007: Async In-Process Dynamic Batching Scheduler

- **Status:** Accepted (Phase 7)
- **Date:** 2026-12-22
- **Context:** Phases 1–6 deliver a single process-isolated PyTorch worker, authenticated REST APIs, PostgreSQL registry, deployment orchestration, and execution-lease-aware draining. At concurrent load, sequential one-request-at-a-time GPU dispatch under-utilizes the RTX 4060 Laptop GPU (`126–144 samples/sec` on ResNet-18 FP32, `59–74 samples/sec` on ResNet-50 FP32).

## Decision

1. Implement `DynamicBatchScheduler` inside `engine/batching/` (parent runtime process, async event loop) feeding the existing single isolated worker via `RuntimeManager._async_infer_direct()`.
2. Default to `enabled=False` so existing sequential behavior and test expectations remain unchanged unless explicitly enabled.
3. Enforce compatibility strictly via an immutable `BatchCompatibilityKey` covering runtime instance, model version, artifact SHA-256, backend, device, precision, policy, normalization, and tensor shapes/dtypes.
4. Validate every **aggregate** batch size against live artifact validation snapshots (or Phase 2.5 records for unregistered fixtures) and both input/output IPC frame limits before dispatch.
5. Concatenate contiguous C-order byte buffers with `b"".join(...)` and split outputs by sample-offset slicing — zero extra NumPy/PyTorch imports required in the parent process or slim CPU CI.
6. Separate caller cancellation/timeout from worker execution lease release so cancelling one caller never cancels sibling requests or leaks deployment drain leases.

## Alternatives Considered

- **Batching inside the GPU worker process:** rejected for Phase 7 because it complicates IPC cancellation, mixes async admission/deadline logic with synchronous PyTorch worker execution, and makes cross-queue fairness harder to test deterministically.
- **Splitting oversized individual requests:** explicitly deferred out of Phase 7 scope.
- **Multiple GPU worker processes:** out of scope for the 8 GB single-GPU target hardware.

## Consequences

- **Positive:** 3.8–4.2× throughput gain on ResNet-18 FP32 (`559.9 sps` peak) and 4.8–5.0× on ResNet-50 FP32 (`334.0 sps` peak) with lower tail latency at concurrency >= 2, zero precision policy bypasses, and bounded memory/queue backpressure.
- **Trade-off:** At `concurrency=1`, the default `2 ms` batch delay plus scheduler overhead increases ResNet-18 latency from `7.60 ms` to `11.58 ms` (`126.6 -> 79.3 sps`). Operators serving strictly single-client latency-critical traffic should keep batching disabled or set `max_queue_delay_ms=0`.
