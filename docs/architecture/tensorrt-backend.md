# Native TensorRT 11.5 Backend Architecture (Phase 10)

## 1. Design Overview
InferGrid integrates **native NVIDIA TensorRT 11.5 (`tensorrt-cu13==11.5.0.63`)** as a first-class, isolated inference backend (`BackendType.TENSORRT`) alongside `PyTorchBackend` and `ONNXRuntimeBackend`.

- **Zero DB migrations:** PostgreSQL schema `0001_initial_registry_schema` already permits `artifact_format='tensorrt_engine'`, and `deployments.deployment_config` is `JSONB`.
- **Optional dependency isolation:** `tensorrt-cu13`, `tensorrt-cu13-bindings`, and `tensorrt-cu13-libs` live exclusively inside `[dependency-groups] tensorrt` pointing at explicit index `nvidia-pypi = "https://pypi.nvidia.com"`. Default CPU-only CI environments never install TensorRT, PyTorch, or CUDA.
- **Lazy backend factory:** `engine/backends/factory.py` registers `_make_tensorrt_backend` lazily; importing InferGrid or running unit tests never loads `libnvinfer.so.11` unless a TensorRT engine is actually loaded on CUDA.
- **Single-engine native execution:** Uses `trt.Builder`, `trt.OnnxParser`, `trt.Runtime`, and `IExecutionContext.execute_async_v3()` directly (no ORT `TensorrtExecutionProvider`, no subgraph partitioning, zero silent fallback to PyTorch/ORT/CPU).

## 2. Module Layout

```text
engine/tensorrt/
├── __init__.py
├── contracts.py           # Pure-Python profiles, precision modes, cache keys, manifests
├── cache.py               # Separate engines/ & timing_cache/, flock, atomic fsync+replace, LRU
├── precision_convert.py   # Deterministic ONNX FP32 -> FP16 converter (mixed FP32 I/O & pure FP16)
└── builder.py             # Trusted offline subprocess compiler (python -m engine.tensorrt.builder)

engine/backends/
└── tensorrt.py            # TensorRTBackend(InferenceBackend): verify -> deserialize -> execute_async_v3

evaluation/adapters/
└── tensorrt.py            # ImageNetV2 adapter (reuses torchvision preprocessing, promotes outputs to FP32)
```

## 3. Verified TensorRT 11.5 Contract & Strongly Typed Precision Modes
Unlike TensorRT 8/10 examples, TensorRT `11.5.0.63` removes `BuilderFlag.FP16`, `BuilderFlag.INT8`, `platform_has_fast_fp16`, and `platform_has_tf32`, and enables `BuilderFlag.TF32` **by default (`cfg.flags == 64`)**.

InferGrid models four explicit strongly typed precision modes in `TensorRTPrecisionMode`:

| Mode | Source Graph | `BuilderFlag.TF32` | Network I/O | Role |
|---|---|---|---|---|
| `fp32_strict` | Original FP32 ONNX | **Explicitly cleared** | FP32 | Default `STANDARD`-eligible IEEE FP32 path |
| `fp32_tf32` | Original FP32 ONNX | Explicitly set | FP32 | Opt-in diagnostic only (fails `combined_v1` FP32) |
| `fp16_mixed_fp32_io` | Converted FP16 ONNX with boundary `Cast` | Cleared | FP32 | API-compatible FP16 internal execution |
| `fp16_pure` | Converted FP16 ONNX end-to-end | Cleared | FP16 | Halves H2D/D2H bandwidth; requires FP16 callers |

Original FP32 ONNX artifacts under `artifacts/onnx/` are **never mutated**.

## 4. Integration Seams Across InferGrid
- **`engine/contracts/configuration.py`:** `BackendConfig` adds validated `trt_source_onnx_sha256`, `trt_profile_id`, `trt_builder_opt_level`, `trt_workspace_limit_bytes`, and `trt_fp16_io`.
- **`engine/runtime/precision.py`:** `format_execution_config_signature()` encodes `|tf32=|opt=|prof=|fp16io=|eng=<sha16>` for `backend == "tensorrt"` (fitting inside `String(128)` `input_signature`), while `validation_records.artifact_digest` independently enforces the **full 64-char SHA-256** (`256` bits) in `match_validation_evidence()`.
- **`engine/batching/contracts.py`:** `BatchCompatibilityKey` includes `trt_profile_id`, `trt_builder_opt_level`, and `trt_fp16_io`, preventing incompatible engines from ever sharing a batch.
- **`engine/workers/protocol.py` & `process.py`:** IPC carries all `trt_*` fields; `get_hardware_capabilities(backend="tensorrt")` reports `trt.__version__`; TensorRT is excluded from PyTorch caching-allocator telemetry.
- **`backend/services/registry_adapter.py` & `provenance.py`:** Maps `ArtifactFormat.TENSORRT_ENGINE -> BackendType.TENSORRT` and forwards all `trt_*` metadata and signatures.
- **`backend/deployments/` & `backend/api/`:** `DeploymentConfig` (JSONB), `DeploymentCreateRequest`, `controller.py`, `inference_hot_path.py`, and `routes_v1/inference.py` carry full TensorRT provenance and also expose optional `allow_tf32` and `onnx_*` controls (closing the Phase 9.1 audit item).

## 5. Offline Build & Runtime Trust Flow

```mermaid
flowchart LR
    ONNX["Verified FP32 ONNX<br/>(SHA-256 + no custom ops)"] --> CONV["Optional FP16 Converter<br/>(mixed or pure)"]
    CONV --> BUILD["Isolated Build Subprocess<br/>(python -m engine.tensorrt.builder)"]
    BUILD -->|"WORKSPACE cap + flock<br/>+ separate timing cache"| CACHE["artifacts/tensorrt/engines/<br/>&lt;key&gt;.engine + .manifest.json"]
    CACHE --> VERIFY["Pre-Deserialize Gate (single O_NOFOLLOW read)<br/>(builder ID, server HMAC-SHA256, exact bytes,<br/>plugins=0, TRT ver, sm_89, precision, TF32)"]
    VERIFY --> EXEC["Isolated Worker Process<br/>TensorRTBackend.execute_async_v3()"]
```

## 6. Concurrency, Memory & Failure Isolation
- **Serialization per context:** `TensorRTBackend` protects its single `IExecutionContext`, dedicated CUDA stream, and pre-allocated reusable I/O buffers with `threading.Lock`, matching the single-worker design.
- **Safe output ownership:** `execute_async_v3()` is followed by `self._stream.synchronize()` and contiguous host copy *before* releasing the lock or reusing device buffers.
- **Explicit memory separation:** Engine device memory (`engine.device_memory_size_v2`), context device memory (`context.device_memory_size_v2`), and PyTorch-owned I/O buffer bytes (`io_buffer_bytes`) are tracked independently; `gpu_reserved_mib` reports `None`.
- **No silent fallback:** Missing TensorRT raises `UNSUPPORTED_BACKEND`; CPU requests raise `UNSUPPORTED_DEVICE`; out-of-profile shapes raise `INVALID_SHAPE`; CUDA OOM raises retryable `OUT_OF_MEMORY`; non-OOM runtime failures mark the context unhealthy and require explicit reload.
- **Immutable sidecar publication & key propagation (Phase 10.3):** `backend/registry/service.py::_write_trt_manifest_sidecar()` publishes verified manifests using atomic no-overwrite `os.link()` + directory `fsync` so concurrent writers cannot overwrite each other (identical writes remain idempotent; different metadata fails with `ARTIFACT_CORRUPT`; symlinks are never followed or replaced). `Settings.trt_manifest_signing_key` (stripped, `>= 32` non-whitespace chars, `repr=False`) is injected explicitly into `ModelRegistryService` and the spawn-isolated worker (`RuntimeManager` -> `WorkerSupervisor` -> `worker_main`, preserved across restarts). Standalone offline builder runs (`python -m engine.tensorrt.builder`) read `INFERGRID_TRT_MANIFEST_SIGNING_KEY` directly from the process environment (`.env` is loaded only by `Settings`, not exported into `os.environ`) and fail closed when unset.
