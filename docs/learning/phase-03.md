# Phase 3 Learning Guide — Inference Engine & Systems Concepts

This guide connects core systems programming concepts directly to Phase 3's code.

## 1. Abstract Base Classes, Interfaces & Polymorphism

[InferenceBackend](../../engine/contracts/backend.py) is an **Abstract Base Class (`ABC`)**. It defines *what* every backend must do (`load`, `validate`, `warmup`, `infer`, `get_metadata`, `get_memory_usage`, `health_check`, `unload`) without specifying *how*. Because the worker talks only to `InferenceBackend`, `PyTorchBackend` can later sit beside `OnnxRuntimeBackend` and `TensorRTBackend` (**polymorphism**) with zero changes to the runtime manager.

## 2. Dependency Injection

[RuntimeManager](../../engine/runtime/manager.py) and [PyTorchBackend](../../engine/backends/pytorch.py) receive `ModelSpec`, `BackendConfig`, and `PrecisionPolicy` explicitly instead of reading global variables or databases. That makes tests fast, isolated, and deterministic.

## 3. Processes vs. Threads & the Python GIL

- **Threads** share memory and Python's **Global Interpreter Lock (GIL)** — great for I/O (our IPC sender/receiver threads), risky for heavy compute or crashing native libraries.
- **Processes** have isolated memory spaces, their own Python interpreter, and their own CUDA context. We explicitly use `mp.get_context("spawn")` because `fork()` corrupts CUDA state.

## 4. IPC, Serialization & Zero-Pickle Framing

Inter-Process Communication (IPC) moves data across process memory boundaries. Instead of `pickle` (which can execute arbitrary code on untrusted input), [protocol.py](../../engine/workers/protocol.py) sends `[4-byte length][UTF-8 JSON header][raw contiguous tensor bytes]` over a private duplex pipe.

## 5. Bounded Queues, Futures & Async Programming

- **Bounded queue (`queue.Queue(maxsize=32)`):** Prevents runaway memory growth under load by failing fast with `QUEUE_FULL` (explicit backpressure).
- **Futures (`concurrent.futures.Future`):** Placeholders for results that arrive later from the receiver thread.
- **`asyncio.wrap_future(fut)`:** Bridges background I/O threads cleanly to FastAPI's event loop so concurrent HTTP callers don't block each other.

## 6. Race Conditions, Late Responses & Deadlocks

- **Late responses:** If a request times out or is cancelled while the worker is still computing, `cancel_pending(msg_id)` removes it from `_pending`. When the worker eventually replies, the receiver thread drops the payload immediately instead of leaking memory or misrouting it.
- **Deadlocks:** Both `client.py` and `supervisor.py` use bounded `poll()`, `get(timeout=...)`, and `join(timeout=...)` with sentinel shutdown tokens so threads and processes always terminate cleanly.

## 7. CUDA Context Ownership & Graceful Shutdown

Only the worker PID imports/initializes CUDA tensors. On `shutdown()`, the worker drains and unloads every model (`READY -> DRAINING -> UNLOADED`), replies with an ACK, and exits. If it hangs, `WorkerSupervisor` escalates `terminate()` → `kill()` + `join()` so no zombie/orphan process survives.

## 8. Request Walkthrough (End-to-End)

1. Caller creates `InferenceRequest` with raw `TensorPayload` bytes and calls `await mgr.async_infer(req)`.
2. `_prepare_infer()` checks duplicate active `request_id`, model existence, precision mismatch, Phase 2.5 precision eligibility (`enforce_precision_eligibility`), shape/dtype/size/NaN (`validate_input_payload`).
3. `WorkerClient.submit()` registers a `Future` under `msg_id` and pushes non-blockingly onto the bounded queue.
4. Sender thread frames `[len][JSON][bytes]` and writes to the pipe.
5. Worker verifies `READY`, deadline, precision, and input validation, then calls `PyTorchBackend.infer()` (`eval()` + `torch.inference_mode()` + CUDA event timing).
6. Worker returns output bytes + stage timings (`input_prep_ms`, `h2d_transfer_ms`, `model_exec_ms`, `d2h_transfer_ms`, `output_prep_ms`, `worker_total_ms`).
7. Receiver thread matches `msg_id` and resolves the `Future`; manager computes `total_ms` and `ipc_overhead_ms`, updates counters, and returns `InferenceResponse`.
