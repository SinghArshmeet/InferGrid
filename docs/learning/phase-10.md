# Phase 10 Learning Guide — Native NVIDIA TensorRT 11.5 Backend

This guide explains how TensorRT works from first principles, how TensorRT 11.5 differs from older tutorials you will find online, and how InferGrid integrates it safely without weakening numerical checks, memory safety, or API isolation.

## 1. Why TensorRT Exists
PyTorch executes operators eagerly one CUDA kernel at a time (or via `torch.compile`). ONNX Runtime parses a static graph and dispatches fused kernels across Execution Providers. **TensorRT** takes an ahead-of-time (AOT) compiler approach:
1. It parses the frozen ONNX graph into an internal `INetworkDefinition`.
2. It fuses adjacent layers (e.g., `Conv + Bias + ReLU` → a single fused kernel, cutting global VRAM reads/writes).
3. It benchmarks candidate CUDA kernels (*tactics*) directly on your exact GPU (`sm_89`, RTX 4060 Laptop GPU) and picks the fastest tactic for your shape profile.
4. It serializes the chosen plan into an opaque, hardware-specific `.engine` binary.

**Core trade-off:** compilation takes seconds to minutes up front, and the binary is tied to exact GPU compute capability (`sm_89`), TensorRT version (`11.5.0.63`), CUDA/cuDNN versions, and precision flags — in exchange for minimal runtime overhead and optimal kernel fusion.

## 2. Strongly Typed Networks in TensorRT 11.5
Most blog posts show old TensorRT 8/10 flags like `BuilderFlag.FP16` or `BuilderFlag.INT8`. **In TensorRT 11.5.0.63 (verified directly on this machine):**
- `trt.BuilderFlag.FP16` and `trt.BuilderFlag.INT8` are **removed**.
- `builder.platform_has_fast_fp16` and `builder.platform_has_tf32` are **removed**.
- **TF32 is enabled by default (`cfg.flags == 64`).**

InferGrid builds **strongly typed** networks (`builder.create_network()` with no deprecated flags) where precision is an explicit property of the ONNX graph itself:
- **`fp32_strict`**: original FP32 ONNX + explicit `config.clear_flag(trt.BuilderFlag.TF32)`. Guarantees IEEE FP32 math so ResNet-18 and ResNet-50 match PyTorch CPU FP32 (`maxAbs <= 1.05e-5`, zero `combined_v1` failures).
- **`fp32_tf32`**: original FP32 ONNX with `BuilderFlag.TF32` enabled. Truncates FP32 mantissas to 10 bits in Tensor Core matmuls/convs — noticeably faster, yet **fails strict `combined_v1` FP32** (`maxAbs` ~3e-3 to 1e-2 on ResNet-50!).
- **`fp16_mixed_fp32_io`**: deterministic offline conversion of weights/intermediate tensors to FP16 with explicit `Cast` boundaries so HTTP callers still send/receive FP32.
- **`fp16_pure`**: FP16 throughout including network input and output bindings (cuts host-device transfer bytes in half too).

## 3. Dynamic Shapes & Optimization Profiles
Because TensorRT chooses kernels at compile time, a dynamic batch dimension (`-1`) needs an `IOptimizationProfile` specifying `(min, opt, max)` batch sizes:
- `min` and `max` define legal runtime shapes (InferGrid rejects `bs=33` on a `1-16-32` engine with `INVALID_SHAPE`).
- `opt` tells TensorRT which batch size to optimize tactics for during profiling.
- Fixed profiles (`1-1-1` or `16-16-16`) narrow kernel tuning to one exact shape, while dynamic profiles (`1-16-32`) pair naturally with InferGrid's `DynamicBatchScheduler` (`preferred_batch_sizes=[4, 8, 16, 32]`).

## 4. Engine Cache vs Timing Cache
InferGrid strictly separates two caches under `artifacts/tensorrt/`:
- **`engines/`**: complete, immutable, SHA-256-verified `.engine` binaries paired with `.manifest.json` metadata. Keyed by source ONNX SHA-256, profile, precision mode, TF32, opt level, workspace cap, TensorRT version, CUDA runtime, and GPU CC.
- **`timing_cache/`**: reusable kernel-benchmarking records (`trt_11_5_0_63_sm89.timing.cache`). Never contains model weights or execution plans; it only saves seconds when compiling a new profile or precision variant on the same GPU (e.g., `resnet18_fp16_pure` built in `4.1s` after `resnet18_fp16_mixed` warmed the cache!).

## 5. Trust Boundary & Zero-Fallback Runtime Safety
Serialized TensorRT engines are opaque binary plans. InferGrid enforces:
1. **Offline subprocess compilation** (`python -m engine.tensorrt.builder`): never builds inside the live serving worker, preventing build-time VRAM spikes from crashing resident models.
2. **Server-authenticated manifests & exact-byte verification (Phase 10.2):** A public constant `trusted_builder` string plus SHA-256 only prove *integrity*, not *origin* — an attacker could supply both an arbitrary `.engine` and a matching self-declared manifest. InferGrid separates **integrity** (SHA-256), **origin** (HMAC-SHA256 signed with server-controlled `INFERGRID_TRT_MANIFEST_SIGNING_KEY`, schema `trt_manifest_v2`, failing closed when missing/unsigned), and **exact-byte loading** (`read_engine_bytes_verified` opens with `O_NOFOLLOW`, reads once into memory, verifies that exact buffer, and passes those exact bytes directly to `deserialize_cuda_engine()` with zero TOCTOU swap window).
3. **Explicit erroring, never silent fallback**: `TensorRTBackend` refuses CPU execution, rejects missing TensorRT cleanly (`UNSUPPORTED_BACKEND`), maps CUDA OOM to retryable `OUT_OF_MEMORY`, and reports engine/context/I/O-buffer bytes separately from PyTorch's caching allocator.

## 6. Why We Use Native TensorRT Instead of ORT `TensorrtExecutionProvider`
ORT's TRT EP delegates subgraphs to TensorRT while potentially leaving unsupported ops on CUDA/CPU EP, and couples InferGrid to whichever `libnvinfer.so.X` major ABI ORT 1.32 expects. Our native `TensorRTBackend` calls `tensorrt-cu13==11.5.0.63` directly with `execute_async_v3`, guaranteeing single-engine execution, exact TF32 control, and full provenance isolation via `format_execution_config_signature()`.
