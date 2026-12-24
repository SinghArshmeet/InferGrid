# ADR-013: ONNX Runtime Backend Integration & Strict Execution-Provider Policy

- **Status:** Accepted (Phase 9)
- **Context:** InferGrid requires an alternative, production-oriented inference runtime alongside PyTorch to evaluate graph compilation, execution-provider placement, CPU/GPU speedups, and cross-backend numerical parity without introducing database migrations, custom native kernels, or TensorRT yet.

## Decisions
1. **Isolated dependency groups (`onnxruntime` vs `onnxruntime-gpu`):** Add `onnx>=1.20.0`, `onnxscript>=0.5.0`, and `onnxruntime>=1.24.0` to the `cpu` dependency group; add `onnxruntime-gpu>=1.24.0` and `nvidia-curand>=10.0.0` (needed for `libcurand.so.10` alongside PyTorch `2.15.0+cu132`'s bundled CUDA 13.2 / cuDNN 9.26.0 libs) strictly to the `gpu` group. Preserve `uv.lock` conflict isolation so `onnxruntime` and `onnxruntime-gpu` are never co-installed.
2. **Reuse `InferenceBackend` and zero-migration registry schema:** Implement `engine/backends/onnxruntime.py` registered in `engine/backends/factory.py` under existing `BackendType.ONNXRUNTIME`. Map `ArtifactFormat.ONNX` → `BackendType.ONNXRUNTIME` in `backend/services/registry_adapter.py` and derive `backend` from artifact format in `backend/deployments/service.py` — zero database migrations required.
3. **Strict provider placement & `use_tf32` enforcement:** Refuse silent `CUDAExecutionProvider → CPUExecutionProvider` fallback whenever `device is DeviceKind.CUDA`. Explicitly pass `"use_tf32": 1 if cfg.precision.allow_tf32 else 0` to `CUDAExecutionProvider`, because ONNX Runtime enables TF32 by default on Ada Lovelace GPUs (which inflated FP32 errors ~1,000× from `4.9e-6` to `4.9e-3`).
4. **Security & safe artifact boundaries:** Verify SHA-256 via `hmac.compare_digest`, reject untrusted custom operator domains, block external-data path traversal (`..`, absolute paths, escaping symlinks), and run `onnx.checker.check_model` before session creation.
5. **Separate memory accounting:** Never report PyTorch caching allocator counters as ONNX Runtime GPU memory. Worker load/warmup PyTorch profiling explicitly skips `BackendType.ONNXRUNTIME`; `ONNXRuntimeBackend.get_memory_usage()` returns CPU RSS with `gpu_allocated_mib=None` / `gpu_reserved_mib=None`, while device-wide VRAM is observed separately via NVML.

## Consequences
- Enables side-by-side PyTorch and ONNX Runtime coexistence inside the spawned worker with zero parent-process CUDA initialization.
- Preserves strict anti-ambiguity when a model version contains both PyTorch and ONNX artifacts.
- Documents genuine limitations honestly (slower session initialization, `cudnn_frontend` fallback plan on `resnet50 ort_cuda bs=1,2`, and unmeasured BFC arena internals).
