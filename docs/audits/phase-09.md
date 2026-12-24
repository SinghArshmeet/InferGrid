# Phase 9 / 9.1 Audit Report — ONNX Runtime Backend

- **Branch:** `feat/onnx-runtime` (PR opened for independent principal architect review; not merged, no release tags)
- **Dependency Compatibility:** `onnx==1.24.0`, `onnxscript==0.7.2`, `onnxruntime==1.32.0` (`cpu` group), `onnxruntime-gpu==1.32.0` + `nvidia-curand==10.4.5.76` (`gpu` group). Coexists cleanly with PyTorch `2.15.0+cu132`, CUDA `13.2`, cuDNN `9.26.0`, NumPy `2.5.5` — zero PyTorch downgrades, zero system CUDA modifications, zero `onnxruntime`/`onnxruntime-gpu` co-installation.

## Evidence Classification

| Capability | Status | Evidence |
|---|---|---|
| Export pipeline (`tiny_conv`, `resnet18`, `resnet50`) | **Production-eligible** | `onnx.checker` passed, `opset=18`, dynamic batch axis, SHA-256 manifests (`artifacts/onnx/`, gitignored) |
| Strict CUDA EP activation & fallback prevention | **Verified on RTX 4060** | Profiler confirms `147/147` (`R18`) and `366/366` (`R50`) nodes on `CUDAExecutionProvider`, `0` CPU fallbacks; unit tests reject hidden fallback |
| `use_tf32=0` strict FP32 parity (`R18` `bs=1..32`, `R50` `bs=3..32`) | **Production-eligible** | Default `use_tf32=1` gave `4.23e-3`; `use_tf32=0` dropped ~1,000× to `<= 7.87e-6` (`combined_v1=PASS`) |
| `resnet50 ort_cuda EXHAUSTIVE` `bs=1, 2` | **Numerical failure / Diagnostic-only** | cuDNN 9.26 frontend plan error with `use_tf32=0` (`831/1000` & `1659/2000` failing `combined_v1`); live HTTP `BS=1` deploy rejected (`precision_not_validated`) and `BS=1` request on `BS=4` deploy returned `HTTP 409`. `DEFAULT` algo search passes all `bs=1..32` at `+9%–64%` latency cost |
| Phase 9.1 integration fixes (`inference.py`, `controller.py`, `startup.py`, `process.py`, `manager.py`) | **Fixed & regression-tested** | Fixed hardcoded `PYTORCH_STATE_DICT` in HTTP routes, hardcoded `"pytorch"` in `refresh_validation_snapshot()`, backend-unaware `backend_version` / PyTorch allocator attribution in worker capabilities & `RuntimeManager` |
| ResNet-50 dynamic batching `-8.9%` regression | **Refuted on matched `avgBS=16.00`** | 5× alternating paired reps: ORT std `329.80 ± 4.07 rps` (`+4.6%`), I/O bind `329.31 ± 2.78 rps` (`+4.5%`) vs PyTorch `315.19 ± 6.30 rps` |
| Authenticated binary HTTP (`c=1..64`, PG16 + Redis7) | **Measured; DB pool bottleneck confirmed** | `0` errors / `0` rejections across `63` trials; all 3 models plateau at `~50–55 rps` due to default SQLAlchemy pool (`5+10`) saturation (`dbP95: 0.014 → 762.5 ms`) |
| `resnet50 BS=32` VRAM gap (`+286–392 MiB`) | **Root cause confirmed** | Isolated subprocess ablation: `enable_mem_pattern=1` adds `+344 MiB` (`2652.3` vs `2308.3 MiB` w/ `enable_mem_pattern=0`, vs PyTorch `2366.3 MiB`); algo search & `max_workspace` add `0 MiB` |
| 20-cycle memory lifecycle, coexistence & crash recovery | **Verified** | `R18` 20 cycles (`138 MiB` reclaimed/unload; host-desktop NVML noise ±15–30 MiB), `R50` 5 cycles (`-28.19 MiB` delta), PT+ORT coexistence (`ort_gpu_alloc_mib=None`, `max_abs=3.10e-6`), `SIGKILL` crash recovery (`max_abs=0.0`) |
| ImageNetV2 (`4 × 10,000` images) | **Verified w/ logit-placeholder caveat** | `10,000` unique IDs each, `resume_count=0`, `100%` Top-1/Top-5 agreement (`b=0, c=0, p=1.0`, bootstrap CI `[0.0, 0.0]`). CPU runs have measured logit diffs vs `logits.npz`; CUDA `comparison.json` `mean_abs_logit_error: 0.0` is an **unavailable-ref placeholder** (no CUDA `logits.npz` on disk) |
| Pytest warnings | **Classified (not suppressed)** | `torch.onnx.export(..., dynamo=False)` emits `DeprecationWarning` (2/export call) + `Starlette`/`httpx` deprecation warning |
| Security & artifact boundaries | **Verified** | Rejects malformed bytes, SHA-256 mismatch, untrusted custom domains, external-data `..` traversal |
| CPU-only CI ONNX Runtime coverage | **Enabled & verified** | `onnxruntime` installed in `cpu` group; CPU unit tests execute without skips |
| Phase 9.2 runtime CUDA fallback protection | **Hardened & regression-tested** | 4-layer guard: CUDA-only provider list + `session.disable_cpu_ep_fallback="1"`, `session.disable_fallback()`, `get_provider_graph_assignment_info()` zero-CPU-compute check (`7/7` `tiny_conv`, `49/49` `R18`, `122/122` `R50` on CUDA), pre/post-`infer()` `get_providers()[0]` check + unhealthy state |
| Phase 9.2 execution-config evidence identity | **Hardened & regression-tested** | Zero-migration `format_execution_config_signature()`: PyTorch unchanged; ORT binds `tf32`, `opt`, `algo`, `iobind`. `DEFAULT` evidence cannot authorize `EXHAUSTIVE`/`HEURISTIC`; legacy ORT evidence fails safely (`PRECISION_NOT_VALIDATED`) |
