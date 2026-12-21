# Phase 3.5 Audit — Runtime Reliability, Concurrency & Resource Lifecycle

- **Date:** 2026-12-21
- **Status:** Complete (awaiting independent review). Historical benchmark results and Phase 2.5 tolerances preserved untouched.

## Defects Discovered & Corrected

1. **`gpu_alloc_after=NoneMiB` / `gpu_res_after=NoneMiB` telemetry gap (`engine/workers/process.py`):**
   - *Root cause:* `handle_health_check()` only polled loaded model slots and dropped back to CPU-only `MemoryUsage` once the last GPU model was unloaded.
   - *Fix:* Added `_read_worker_memory_usage()` checking `sys.modules.get("torch")` + `torch.cuda.is_initialized()` so CPU-only workers never trigger CUDA init while CUDA workers report real `allocated`/`reserved`/`peak` MiB even with zero loaded models.
2. **Unbounded total outstanding work (`engine/workers/client.py`):**
   - *Root cause:* `self._send_queue` bounded queued items, but items popped by the sender thread into the OS pipe/worker were not capped against `self._pending`.
   - *Fix:* Added hard `len(self._pending) >= self._max_outstanding` gate inside `_pending_lock` in `submit()`.
3. **Counter semantics on `QUEUE_FULL` / `WORKER_UNAVAILABLE` at enqueue (`engine/runtime/manager.py`, `engine/telemetry/statistics.py`):**
   - *Root cause:* `_prepare_infer()` incremented `accepted`, and `submit()` failures marked `failed` instead of `rejected`.
   - *Fix:* Added atomic `rollback_accepted_to_rejected()` so un-enqueued rejections land cleanly in `rejected`, preserving `submitted == accepted + rejected` and `accepted == succeeded + failed + timed_out + cancelled`.
4. **Stale cached model specs after unexpected worker crash (`engine/runtime/manager.py`):**
   - *Fix:* `_require_client()` clears cached `_loaded_specs` whenever the worker is unavailable so stale specs never masquerade as active models.
5. **IPC protocol hardening (`engine/workers/protocol.py`, `engine/workers/process.py`):**
   - *Fix:* Added explicit `header_len == 0` check, `len(raw) > MAX_FRAME_BYTES` guard, `OSError` oversize conversion to `EngineError(INVALID_INPUT)`, and empty `msg_id` rejection inside `worker_main`.

## Empirical Audit Summary ([reliability_audit.json](../../benchmarks/results/phase-03-5-audit/reliability_audit.json))

- **GPU Memory Lifecycle (worker kept alive across cycles):**
  - `tiny_conv` CUDA FP32 (20 cycles): `0.01 MiB alloc / 2.0 MiB res` loaded → `0.0 MiB alloc / 0.0 MiB res` after every unload (c1–c20). RSS flat (`1548.82 → 1548.86 MiB`); NVML device-wide flat (`1682.82 → 1683.01 MiB`, `~117 MiB` CUDA context above pre-CUDA `1566.21 MiB` baseline).
  - `resnet18` CUDA FP32 (5 cycles): `44.69 MiB alloc / 96.0 MiB res` loaded → `0.0 MiB alloc / 0.0 MiB res` after every unload (c1–c5). NVML identical on all 5 cycles (`1681.70 MiB`).
- **CPU Concurrency Stress (`tiny_conv`, `1, 4, 8, 16, 32, 64, 100`):** 100% succeeded at every level (`100/100` in `0.0771s`), zero mismatches, `pending=0`, exact counter invariants (`inv=True`).
- **GPU Concurrency Smoke (`resnet18` CUDA FP32, `1, 4, 8`):** 100% succeeded (`8/8` in `0.0573s`), zero mismatches, `inv=True`.
- **Queue Saturation (`cap=1, 4, 8`):**
  - `cap=1, burst=8`: `ok=1, queue_full=7, inv=True`
  - `cap=4, burst=20`: `ok=7, queue_full=13, inv=True`
  - `cap=8, burst=36`: `ok=19, queue_full=17, inv=True`
  - Immediate recovery after every burst.
- **Controlled Overhead Audit (`resnet18` CUDA FP32 `bs=1`, 10 warm-up, 100 measured, 3 reps = 300 calls):**
  - Direct e2e: `median=5.448ms`, `mean=5.988ms`, `p95=9.867ms`, `std=1.768ms`, `166.86 img/s`
  - Worker e2e: `median=7.624ms`, `mean=8.261ms`, `p95=13.137ms`, `std=2.023ms`, `119.76 img/s`
  - Delta: **`+2.176 ms` (`+39.94%`)**
  - Worker stage medians: `model_exec=5.291ms`, `queue_wait=0.921ms`, `ipc_overhead=0.534ms`, `h2d=0.284ms`, `d2h=0.129ms`, `input_prep=0.074ms`, `output_prep=0.056ms`.

## Precision Policy Limitations

- Current `PHASE25_VALIDATION_RECORDS` are keyed by `(architecture, device, precision, batch_size)` and assume the official pretrained weights (`IMAGENET1K_V1` / `IMAGENET1K_V2`) on `PyTorchBackend`.
- Validation of one weights artifact must **not** be treated as blanket approval for different fine-tuned weights, versions, or future backends (ONNX Runtime / TensorRT). Full artifact-keyed validation persistence belongs in the future Model Registry phase.
