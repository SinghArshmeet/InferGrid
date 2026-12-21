# InferGrid Worker IPC Protocol (`v1`)

## Wire Format

Transport: private local OS duplex pipe (`multiprocessing.Pipe(duplex=True)` created via `spawn` context).

Each frame is transmitted via `Connection.send_bytes()` / `recv_bytes()` using zero-pickle binary framing:

```text
+-----------------------+---------------------------+--------------------------+
| 4-byte uint32 BE      | UTF-8 JSON Header         | Optional Raw Tensor Bytes|
| header_length         | (exact byte length above) | (contiguous C-order)     |
+-----------------------+---------------------------+--------------------------+
```

- **Max frame size:** `128 MiB` (`MAX_FRAME_BYTES`).
- **No `pickle` deserialization** on the wire: headers contain only JSON primitives (`str`, `int`, `float`, `bool`, `None`, `list`, `dict`), and tensors travel as raw IEEE-754 contiguous bytes with explicit `shape` and `dtype`.
- **Trust boundary:** Strictly local parent ↔ child IPC. Never expose this protocol directly to external network clients.

## Commands

| Command | Payload Fields | Binary Payload | Purpose |
| --- | --- | --- | --- |
| `ready` | `protocol_version`, `pid`, `ok` | empty | Worker startup handshake |
| `load_model` | `spec` | empty | Load + warm up a model instance |
| `unload_model` | `identity` | empty | Drain & unload a model (idempotent) |
| `list_models` | `{}` | empty | Return status of all tracked models |
| `get_model_status` | `identity` | empty | Return status for one model |
| `infer` | `request_id`, `identity`, `admission_timestamp_ns`, `deadline_ms`, `precision`, `execution_mode`, `tensor` | raw input tensor | Run one forward pass |
| `health_check` | `{}` | empty | Return worker PID, counts, memory |
| `shutdown` | `{}` | empty | Unload all models and exit cleanly |

## Response Envelope

```json
{
  "protocol_version": "v1",
  "msg_id": "hex-uuid",
  "ok": true,
  "payload": { "...": "..." },
  "error": null
}
```

On failure: `ok: false`, `error: {"code": "MODEL_NOT_FOUND", "message": "...", "retryable": false}`.

## Failure & Race Handling

- **Bounded Queue:** `WorkerClient` uses `queue.Queue(maxsize=max_queue_size)` and non-blocking `put_nowait()`. Overflow raises `QUEUE_FULL` immediately.
- **Correlation & Late Responses:** Pending futures are tracked in a lock-protected dict keyed by `msg_id`. On timeout or cancellation, the entry is removed immediately; if the worker later sends a reply for that `msg_id`, the receiver thread discards the payload immediately to prevent memory growth.
- **Unexpected Worker Exit:** Closing or breaking the pipe triggers `_fail_all_pending(WORKER_UNAVAILABLE)` so no caller future ever hangs unresolved.
- **Graceful Shutdown & No Orphans:** `WorkerSupervisor.stop()` sends `SHUTDOWN`, waits `graceful_timeout_s`, then falls back to `terminate()` and `kill()` + `join()` so no orphaned child process remains.
- **Restart Policy:** Explicit `restart_worker()` only — no automatic infinite restart loops.
