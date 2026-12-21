# Phase 3.5 Learning Guide — Reliability, Backpressure & Fault Isolation

## 1. Why a Bounded Queue Alone Is Not Enough (Backpressure)

Imagine a restaurant with 4 waiting chairs (`_send_queue`) and 1 chef (the worker). If the host keeps handing tickets to people after they stand up and walk through the kitchen door (in-flight pipe + worker), total outstanding orders can grow without bound! Phase 3.5 fixed that by enforcing `len(_pending) <= max_outstanding` under a single lock (`_pending_lock`) in [client.py](../../engine/workers/client.py).

## 2. Live Allocations vs. Caching Reservations vs. CUDA Context

Three separate layers explain GPU memory on PyTorch:
- **Live allocations (`memory_allocated`):** Active model weights and tensors (`44.69 MiB` for ResNet-18 FP32; drops to `0.0 MiB` on unload).
- **Caching allocator reservations (`memory_reserved`):** Memory PyTorch holds for fast reuse (`96.0 MiB` while loaded; drops to `0.0 MiB` after `unload()` + `empty_cache()`).
- **CUDA context overhead (visible only in NVML `used_mib`):** Driver/cuBLAS/cuDNN runtime context created on first CUDA call (`~117 MiB` on RTX 4060 WSL2: `1565 MiB → 1682 MiB` across all 5 ResNet-18 cycles — constant, NOT a leak!).

## 3. Cancellation vs. Interrupting a GPU Kernel

When a caller cancels `await mgr.async_infer(req)`, we immediately remove its internal UUID (`msg_id`) from `_pending` so the caller stops waiting and any late worker reply is discarded cleanly. However, **cancellation cannot safely abort a CUDA kernel already launched on the GPU**. That is why the worker checks `deadline_ms` *before* calling `backend.infer()`.

## 4. Counter Invariants & Race-Free Accounting

Every request must follow a conservation law at quiescence (`pending == 0`):
- `total_submitted == accepted + rejected`
- `accepted == succeeded + failed + timed_out + cancelled`

Rolling back `accepted → rejected` on `QUEUE_FULL` guarantees that rejected overload bursts never inflate `failed`, and dropping late responses for cancelled/timed-out `msg_id` values ensures zero double-counting.

## 5. Decomposing Worker Overhead (Don't Blame Everything on IPC)

For ResNet-18 CUDA FP32 `bs=1` (300 calls each), the worker added **`+2.176 ms`** median latency over direct in-process execution (`7.624 ms` vs `5.448 ms`):
- `queue_wait_ms` (`0.921 ms`): sender thread scheduling + pipe write/read
- `ipc_overhead_ms` (`0.534 ms`): return pipe + receiver thread + JSON decode
- `input_prep_ms` + `output_prep_ms` (`0.074 + 0.056 = 0.130 ms`): bytes ↔ NumPy ↔ PyTorch
- `h2d` + `d2h` (`0.284 + 0.129 = 0.413 ms`): explicit host/device copies

Future optimizations (shared-memory ring buffers for zero-copy tensors, CUDA graphs, pinned host memory, dynamic batching) target those distinct stages separately!
