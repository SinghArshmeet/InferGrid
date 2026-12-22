# Dynamic Batching and Workload Scheduling Architecture (Phase 7)

InferGrid implements an asynchronous, bounded, backend-independent dynamic batching scheduler inside `engine/batching/`, integrated into `RuntimeManager.async_infer()` while keeping the single process-isolated GPU worker architecture unchanged.

## Design Principles

- **Disabled by default** (`BatchingConfig(enabled=False)`): existing sequential behavior is preserved bit-for-bit until opted in via `INFERGRID_BATCHING_ENABLED=true` or `RuntimeManager(batching_config=...)`.
- **Single GPU worker preserved**: no additional GPU worker processes are spawned.
- **Backend independence**: `engine/batching/` imports nothing from FastAPI, SQLAlchemy, Redis, or deployment persistence.
- **Zero busy-polling**: dispatcher waits on `asyncio.Event` until enqueue, batch completion, or the earliest monotonic deadline.
- **Zero locks during GPU execution**: queue state is released before concatenating tensors or calling into the worker IPC pipe.

## Request Flow and Ownership

```mermaid
flowchart LR
    C1["Caller A (HTTP / SDK)"] --> RT["RuntimeManager.async_infer"]
    C2["Caller B (HTTP / SDK)"] --> RT
    RT -->|"enabled=False"| DIR["_async_infer_direct (IPC)"]
    RT -->|"enabled=True"| SCH["DynamicBatchScheduler"]
    SCH -->|"BatchCompatibilityKey"| Q1["FIFO Queue 1 (model:v1#depA)"]
    SCH -->|"BatchCompatibilityKey"| Q2["FIFO Queue 2 (model:v2#depB)"]
    Q1 --> FAIR["Fair Selector (starvation guard + RR)"]
    Q2 --> FAIR
    FAIR -->|"Precision & IPC Frame Check"| EXEC["Concat bytes -> _async_infer_direct"]
    EXEC -->|"Single IPC Frame"| WRK["Isolated Worker (PyTorch CUDA/CPU)"]
    WRK --> SPLIT["Slice output bytes by sample offset"]
    SPLIT --> C1
    SPLIT --> C2
```

## Compatibility Isolation (`BatchCompatibilityKey`)

Requests share a batch **only** if every immutable field matches identically:

- Runtime slot (`model_id:version#instance_id`) isolating deployment generations
- Artifact SHA-256 provenance
- Backend, device type, and device index
- Precision (`fp32`/`fp16`), execution mode (`standard`/`experimental`), `allow_tf32`, `policy_version`
- Input tensor name, dtype, and non-batch shape (`shape[1:]`)
- Preprocessing / normalization flags (`normalize_input`, `input_mean`, `input_std`)
- Output tensor name, dtype, and non-batch shape

## Batch Formation & Precision Safety

1. Expired queued requests (past individual `request_deadline_ns`) are purged first with `REQUEST_TIMEOUT` and exact single-fire lease release.
2. Within each compatible queue, FIFO prefixes are evaluated without splitting individual multi-sample requests.
3. Every candidate aggregate batch size `B` is checked against:
   - `min(config.max_batch_size, spec.max_batch_size)`
   - `spec.max_input_bytes` and IPC input + **output** frame limits (`MAX_FRAME_BYTES - 1 MiB`)
   - Live `ArtifactBatchValidationSnapshot` (for registered artifacts) or `PHASE25_VALIDATION_RECORDS` (for unregistered fixtures)
4. Example: two ResNet-50 CUDA FP16 requests of `BS=16` are **never** merged into ineligible `BS=32` under `STANDARD` policy; the scheduler dispatches each `BS=16` separately (`precision_split`).
5. Dispatch triggers on `max_batch_size`, largest feasible `preferred_batch_size`, cap/precision split, `max_queue_delay_ms == 0`, or oldest request deadline expiry.

## Cancellation, Draining, and Deployment Safety

```mermaid
stateDiagram-v2
    [*] --> Queued: submit() accepted
    Queued --> Removed: caller cancel / timeout before dispatch (lease released immediately)
    Queued --> Dispatched: selected in ScheduledBatch
    Dispatched --> CallerAborted: caller cancel / timeout after dispatch (siblings unaffected)
    CallerAborted --> LeaseReleased: worker finishes batch or crashes (exec hook fired once)
    Dispatched --> Completed: worker succeeds, output split
    Dispatched --> Failed: worker error / crash
    Completed --> LeaseReleased
    Failed --> LeaseReleased
```

- **Bounded hidden backlog**: dispatch pauses when `in_flight_batches >= max_in_flight_batches` or `WorkerClient` has no free outstanding slot.
- **No unsafe unload**: `RuntimeManager.unload_model()` rejects unloading while batched requests are queued or executing for that runtime key.
- **Physical execution ownership on timeout/shutdown (Phase 7.2):** `_execute_scheduled_batch()` forwards an exactly-once thread-safe `batch_exec_done` callback into `RuntimeManager._async_infer_direct()`. On `REQUEST_TIMEOUT` or forced `asyncio.CancelledError` during shutdown, caller futures are resolved promptly, while execution leases and `in_flight_batches` remain held by `WorkerClient` until the late worker reply arrives or worker termination is confirmed.
- **Queue replacement during deployment switches**: new active routes get distinct `instance_id`s inside `BatchCompatibilityKey`, so old queued requests can never silently execute against a newer model version.
- **Shared timing honesty**: `InferenceResponse` reports `batch_id`, `batch_size`, `batch_queue_wait_ms`, `batch_exec_ms`, and `is_batched` so shared batch GPU time is never misrepresented as exclusive single-request execution time.

## Backpressure & API Error Mapping

| Engine Error Code | HTTP Status | Meaning |
|---|---|---|
| `QUEUE_FULL` | `429 Too Many Requests` | Global or per-key queued request limit reached |
| `QUEUE_MEMORY_EXCEEDED` | `429 Too Many Requests` | Queued tensor byte budget exceeded |
| `INVALID_BATCHING_CONFIG` | `400 Bad Request` | Invalid scheduler configuration bounds |
| `SCHEDULER_UNAVAILABLE` | `503 Service Unavailable` | Scheduler shutting down or loop unavailable |
| `REQUEST_TIMEOUT` | `504 Gateway Timeout` | Caller or queue deadline exceeded |
