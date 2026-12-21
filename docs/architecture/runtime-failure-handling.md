# InferGrid Runtime Failure Handling & Backpressure Design

## End-to-End Bounded Admission Guarantee

In Phase 3.5, `WorkerClient.submit()` enforces a **hard end-to-end outstanding-work cap** inside `_pending_lock`:

```text
len(self._pending) <= self._max_outstanding  (defaults to max_queue_size)
```

This single lock-protected invariant bounds the **sum** of:
1. Requests waiting in the local sender queue (`self._send_queue`)
2. Requests currently being written to or residing inside the OS pipe
3. Requests actively executing inside the spawned worker process

When `len(self._pending) >= max_outstanding`, callers receive `EngineError(QUEUE_FULL)` **immediately** without blocking the asyncio event loop.

## Counter Invariants

At quiescence (`pending == 0`):
- `total_submitted == accepted + rejected`
- `accepted == succeeded + failed + timed_out + cancelled`
- Requests rejected at validation or `QUEUE_FULL` before enqueue are rolled back to `rejected` via `RuntimeCounters.rollback_accepted_to_rejected()` so they are never double-counted.
- Late responses arriving after timeout or cancellation are dropped by `WorkerClient._recv_loop()` and never touch counters or reuse another request's logical `request_id` (correlation uses unique per-submission UUID `msg_id` internally).

## Failure Handling Matrix

| Failure Scenario | Detection Mechanism | Caller Outcome | Cleanup / Recovery |
| --- | --- | --- | --- |
| Queue / in-flight saturation | `len(_pending) >= max_outstanding` | Immediate `QUEUE_FULL` | Counted as `rejected`; zero pending leak |
| Invalid input / shape / NaN | Pre-dispatch `validate_input_payload()` | Immediate `INVALID_*` / `UNSUPPORTED_DTYPE` | Rejected before queue & GPU |
| Expired request deadline | Worker checks `elapsed_ms(admission_ns) >= deadline_ms` | `REQUEST_TIMEOUT` | Skips model execution |
| Caller timeout / cancellation | `wait_for` timeout or `CancelledError` | `REQUEST_TIMEOUT` / `CancelledError` | Removes `msg_id` from `_pending`; drops late reply |
| Worker crash (`SIGKILL`) | Pipe EOF / `BrokenPipeError` / `is_alive()` | `WORKER_UNAVAILABLE` for all pending | Clears stale cached specs; explicit `restart_worker()` |
| Startup failure / bad handshake | Startup poll timeout or invalid `READY` | `WORKER_UNAVAILABLE` | Terminates & reaps spawned child |
| Graceful shutdown | `SHUTDOWN` command → `join` → `terminate` → `kill` | Pending futures failed cleanly | Zero orphaned child processes or leaked threads |
| GPU OOM | `torch.OutOfMemoryError` | `OUT_OF_MEMORY` | Unloads partial state; transitions model to `FAILED` |

## Cancellation Semantics Note

Cancelling a caller's `async_infer()` stops waiting and discards the eventual response, **but cannot forcibly abort an already launched CUDA kernel inside the worker**. For pre-execution expiration, the worker checks `deadline_ms` immediately before invoking `backend.infer()`.

## IPC Serialization Boundary

- **Zero-pickle data/control path:** All runtime commands and tensor payloads use `[4-byte uint32 BE header_len][UTF-8 JSON header][raw contiguous tensor bytes]` over a private duplex pipe (`MAX_FRAME_BYTES = 128 MiB`).
- **Standard Python `spawn` startup:** Passing the `Connection` handle into `multiprocessing.Process(target=worker_main, args=(child_conn,))` uses Python's standard `spawn` bootstrap channel strictly at process creation time. External network traffic never touches either channel.
