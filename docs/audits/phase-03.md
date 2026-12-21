# Phase 3 Audit — Core Inference Execution Engine

- **Date:** 2026-12-21
- **Branch:** `main` (uncommitted)
- **Dependency Changes:** None — Phase 3 uses only existing locked packages (`torch`, `torchvision`, `numpy`, and Python stdlib).

## Architecture Isolation Verification

- **`engine/` dependencies:** Zero imports from `backend/` (FastAPI), `benchmarks/`, PostgreSQL, Redis, or frontend.
- **IPC security:** Length-prefixed UTF-8 JSON header + raw contiguous tensor bytes over private `spawn` `multiprocessing.Pipe`; zero `pickle` deserialization on the wire.
- **CUDA isolation:** Parent process asserts `not torch.cuda.is_initialized()` before spawning the worker in `examples/engine_smoke_demo.py`.
- **Precision safety:** Default `FP32`; `CPU + FP16` raises `UNSUPPORTED_PRECISION`; `ResNet-50 CUDA FP16 bs=32` preserves Phase 2.5 `VALIDATED_FAIL` record and rejects `STANDARD` mode requests unless explicitly set to `EXPERIMENTAL`.
- **No silent fallbacks:** Unavailable CUDA raises `UNSUPPORTED_DEVICE`; mismatched precision raises `UNSUPPORTED_PRECISION`.
- **No placeholders:** `ONNXRUNTIME` and `TENSORRT` are enum extension points returning `UNSUPPORTED_BACKEND`.

## Live Smoke Demonstration Results (`examples/engine_smoke_demo.py`)

- **Parent PID:** `47185` (never initialized CUDA pre-spawn) → **Worker PID:** `47270` (`exited=True` after shutdown).
- **CPU `tiny_conv`:** `load=8.944ms`, `warmup=4.039ms`, `exec=0.362ms`, `ipc=0.534ms`, `total=2.304ms`.
- **GPU `resnet18` (`ResNet18_Weights.IMAGENET1K_V1`, strict FP32):** `load=888.442ms`, `warmup=722.99ms`, `gpu_alloc=44.69MiB`, `gpu_res=96.0MiB`.
- **Single GPU request:** `qwait=3.704ms`, `h2d=0.650ms`, `exec=5.699ms`, `d2h=0.146ms`, `ipc=0.572ms`, `total=11.267ms`.
- **4 concurrent async requests (sequential worker execution):** `13.61ms`, `17.74ms`, `23.22ms`, `28.45ms`.
- **Invalid shape rejected pre-GPU:** `[INVALID_SHAPE] Dimension mismatch at axis 2: expected 224, got 64.`
- **Direct vs. worker numerical parity:** `max_abs_diff=0.000e+00`, `mean_abs_diff=0.000e+00`, `all_finite=True`.
- **Controlled 10-call overhead comparison (separate from Phase 2 baseline):** `direct_e2e_median=6.352ms`, `worker_total_median=9.088ms`, `worker_model_exec_median=6.130ms`, `delta=+2.736ms`.

## Known Limitations

- Worker executes requests sequentially (dynamic batching is deferred to a later phase).
- Single worker process per `RuntimeManager` (no multi-GPU scheduling).
- Pre-enqueue validation uses cached `ModelSpec` metadata; authoritative lifecycle enforcement always lives in the worker.
- `torch.cuda.empty_cache()` runs on `unload()`, not per request; caching allocator reservations may remain until unload or process exit.
- Out-of-scope items (PostgreSQL, Redis, auth, new FastAPI inference endpoints, ONNX Runtime, TensorRT, CUDA kernels, dashboard, Docker) were not implemented.
