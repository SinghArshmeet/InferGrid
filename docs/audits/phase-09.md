# Phase 9 Audit Report — ONNX Runtime Backend

- **Branch:** `feat/onnx-runtime` (local commits only — not pushed, no PR, no merge, no tags)
- **Dependency Compatibility:** `onnx==1.24.0`, `onnxscript==0.7.2`, `onnxruntime==1.32.0` (`cpu` group), `onnxruntime-gpu==1.32.0` + `nvidia-curand==10.4.5.76` (`gpu` group). Coexists cleanly with PyTorch `2.15.0+cu132`, CUDA `13.2`, cuDNN `9.26.0`, NumPy `2.5.5` — zero PyTorch downgrades, zero system CUDA modifications, zero `onnxruntime`/`onnxruntime-gpu` co-installation.

## Evidence Classification

| Capability | Status | Evidence |
|---|---|---|
| Export pipeline (`tiny_conv`, `resnet18`, `resnet50`) | **Implemented & verified** | `onnx.checker` passed, `opset=18`, dynamic batch axis, SHA-256 manifests (`artifacts/onnx/`, gitignored) |
| Strict CUDA EP activation & fallback prevention | **Implemented & RTX 4060 verified** | Caught missing `libcurand.so.10` fallback immediately; profiler confirms `147/147` (`R18`) and `366/366` (`R50`) nodes on `CUDAExecutionProvider`, `0` CPU fallbacks |
| `use_tf32=0` strict FP32 parity | **Confirmed trap → fixed & measured** | Default `use_tf32=1` gave `4.91e-3`; `use_tf32=0` dropped 1,000× to `3.82e-6–7.87e-6` (`comb_v1=True` on all `R18` `bs=1..32` and `R50` `bs=4..32`) |
| `resnet50 ort_cuda bs=1, 2` cuDNN frontend notice | **Genuine observed limitation** | `[cudnn_frontend] Error: No execution plans support the graph.` → `maxAbs=2.59e-4 / 2.69e-4` (`top1=1.000, top5=1.000`, `comb_v1=False`) |
| Security & artifact boundaries | **Implemented & unit-verified** | Rejects malformed bytes, SHA-256 mismatch, untrusted custom domains, external-data `..` traversal |
| Zero-migration registry & deployment integration | **Implemented & unit-verified** | `ArtifactFormat.ONNX` → `BackendType.ONNXRUNTIME`; mixed-format ambiguity rejected |
| Separate ORT memory telemetry | **Implemented & verified** | PyTorch allocator stats omitted (`None`) for ORT; device-wide VRAM via NVML; unavailable arena internals never fabricated |
| ORT OOM recovery | **Fault-injected & verified** | Structured `EngineError(OUT_OF_MEMORY, retryable=True)` on `session.run()` failure; recovers cleanly |
| CPU-only CI ONNX Runtime coverage | **Enabled & verified** | `onnxruntime` installed in `cpu` group; CPU unit tests run directly without skips |
