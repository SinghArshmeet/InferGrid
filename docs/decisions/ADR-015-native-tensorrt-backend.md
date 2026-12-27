# ADR-015: Native TensorRT 11.5 Backend, Strongly Typed Precision & Sidecar Manifest Trust

## Status
Accepted (Phase 10)

## Context
PyTorch CUDA (`2.15.0+cu132`) and ONNX Runtime CUDA (`1.32.0`) execute eager/graph kernels with `BS=1` ResNet-18 latency of `5.40 ms` / `2.17 ms` and `BS=32` ResNet-50 throughput of `465 SPS` / `400 SPS` (`DEFAULT` fallback convs). Ahead-of-time kernel fusion and GPU-specific tactic selection via NVIDIA TensorRT can cut GPU execution latency and VRAM footprint substantially — provided we preserve InferGrid's strict numerical validation (`combined_v1`), zero-fallback semantics, binary trust boundaries, CPU-CI isolation, and zero-migration PostgreSQL registry.

## Decision
1. **Use native TensorRT 11.5 (`tensorrt-cu13==11.5.0.63`) directly** via `trt.Builder`, `trt.OnnxParser`, `trt.Runtime`, and `IExecutionContext.execute_async_v3()` inside `engine/backends/tensorrt.py` — **not** ONNX Runtime's `TensorrtExecutionProvider`.
2. **Isolate dependencies** in `[dependency-groups] tensorrt` pointing to explicit index `nvidia-pypi = "https://pypi.nvidia.com"`. Default CPU-only CI never installs TensorRT, PyTorch, or CUDA.
3. **Adopt TensorRT 11 strongly typed networks** (`builder.create_network()` with no removed `FP16`/`INT8` flags) and **explicitly clear `trt.BuilderFlag.TF32`** (which defaults to ON in TRT 11.5!) whenever `allow_tf32=False`.
4. **Compile strictly offline in an isolated subprocess** (`python -m engine.tensorrt.builder`) with bounded `WORKSPACE` limits, POSIX `flock`, separate `engines/` and `timing_cache/` directories, atomic `fsync + os.replace`, and LRU disk eviction.
5. **Enforce server-authenticated manifest provenance & exact-byte loading (Phase 10.2):** `trt_manifest_v2` signs canonical manifest JSON via HMAC-SHA256 using server-controlled `INFERGRID_TRT_MANIFEST_SIGNING_KEY` (`>= 32` chars; fail closed if unset, unsigned, or wrong key). `read_engine_bytes_verified()` opens with `O_NOFOLLOW` and reads the engine **once** so the exact bytes verified are the exact bytes passed to `deserialize_cuda_engine()` (zero TOCTOU window).
6. **Persist verified `.manifest.json` sidecars atomically without overwrite (Phase 10.3)** alongside content-addressed `.bin` blobs in `backend/registry/service.py` via `os.link()` + directory `fsync` (preventing concurrent thread/process replacement races while staying idempotent for identical metadata) and delete them in `LocalArtifactStore.delete_unreferenced()`. Propagate `Settings.trt_manifest_signing_key` explicitly to `ModelRegistryService` and the spawned worker (`RuntimeManager` -> `WorkerSupervisor` -> `worker_main`), while requiring `INFERGRID_TRT_MANIFEST_SIGNING_KEY` in process environment for standalone builder subprocesses.
7. **Bind validation evidence & batch keys tightly** via `format_execution_config_signature()` (`|tf32=|opt=|prof=|fp16io=|eng=<sha16>`) and `BatchCompatibilityKey` (`trt_profile_id`, `trt_builder_opt_level`, `trt_fp16_io`).
8. **Report TensorRT GPU memory separately** (`engine_device_memory_bytes`, `context_device_memory_bytes`, `io_buffer_bytes`) while keeping `gpu_reserved_mib=None` inside `MemoryUsage`.

## Alternatives Rejected
- **ORT `TensorrtExecutionProvider`:** Couples InferGrid to ORT's compiled `libnvinfer.so.X` major ABI, permits silent subgraph partitioning onto CUDA/CPU EP, and weakens TF32/profile observability.
- **In-process engine compilation inside the serving worker:** Risks transient `1.3–1.6 GiB` build VRAM spikes crashing resident models and leaks builder context memory.
- **Loosening Phase 2.5 `combined_v1` thresholds for TF32/FP16:** Rejected — `fp32_tf32` and failing FP16 batch sizes remain strictly diagnostic-only.
- **Modifying database schema for TensorRT metadata:** Unnecessary — `0001_initial_registry_schema` already permits `'tensorrt_engine'` and `deployments.deployment_config` is `JSONB`.

## Consequences
- **Positive:**
  - `resnet18 BS=1` strict FP32: `exec=1.243 ms` (`3.80×` vs PT, `1.66×` vs ORT), `total=2.030 ms` (`1.635–1.807 ms` with `fixed1`).
  - `resnet50 BS=32`: strict FP32 `847.8 SPS` (`1.82×` PT, `2.12×` ORT); FP16 pure `2,423.5 SPS` (`5.21×` PT FP32, `2.61×` PT FP16).
  - `18/18` `trt_cuda_fp32_strict` configs pass `combined_v1` (`resnet50 BS=1, 2` pass where ORT CUDA `EXHAUSTIVE` failed); `100.00%` ImageNetV2 agreement (`0` changed predictions out of `10,000` for both R18 and R50).
  - Worker + dynamic batching: `508.0 RPS` (R18 FP32 strict), `684.8 RPS` (R18 FP16 mixed) at `c=64`, `0` errors.
- **Trade-offs / Honest Limits:**
  - Compiled engines are non-portable across GPU architectures or TensorRT upgrades.
  - Authenticated binary HTTP converges at `~122–140 RPS` across all three fast backends (`resnet50_trt_fp32` leads R50 at `138.4 RPS` vs PT `108.2 RPS`), confirming that the single-process ASGI event loop + `multiprocessing.Pipe` IPC — not GPU compute — is now the primary HTTP ceiling.
