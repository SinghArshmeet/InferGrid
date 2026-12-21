# Phase 2 Audit — PyTorch Inference & Benchmark Baseline

- **Date:** 2026-12-21
- **Branch:** `main` (uncommitted)
- **GPU Execution:** Verified via real `1024x1024` FP32 matmul on `NVIDIA GeForce RTX 4060 Laptop GPU` (`max_abs_diff_vs_cpu=6.866e-05`).

## Dependency Isolation Check

- Core & CI default dependencies (`uv sync --locked`): untouched lightweight FastAPI/Pydantic/structlog/dev stack (`default-groups = ["dev"]`).
- Optional GPU group (`uv sync --group gpu --locked`): `torch==2.15.0+cu132`, `torchvision==0.29.2+cu132`, `nvidia-cudnn-cu13==9.26.0.51`, `numpy==2.5.5`, `nvidia-ml-py==13.620.70`, `matplotlib==3.11.2`.
- Explicit index: `https://download.pytorch.org/whl/cu132` (`explicit = true`).
- Did **not** install: Linux NVIDIA display drivers, full CUDA Toolkit (`nvcc`), ONNX Runtime, TensorRT, Docker, PostgreSQL, Redis.

## Validation & Security

- Phase 1 regression tests: 33/33 passed (both pre-modification and post-modification).
- Phase 2 tests (unit + real GPU + end-to-end CLI/charts): 11/11 new tests passed (44/44 total).
- Ruff lint/format & strict Mypy: all clean across `backend`, `engine`, `benchmarks`, and `tests`.
- Security blocks: none. No Defender/firewall/WSL/driver modifications performed.

## Measurement Caveats & WSL Limitations

- Shared Windows host GPU: ~1.1–1.6 GiB VRAM was used outside WSL Python during sessions; NVML device-wide memory is logged separately from PyTorch process allocator stats.
- Directly measured: variance was elevated at `bs=1..8` (e.g., `std = 1.3–4.8 ms`) and lower at `bs=32` (`std = 0.123 ms` for ResNet-50 CUDA FP16 `model_only`).
- Hypotheses requiring profiling (not proven in Phase 2): eager PyTorch dispatch overhead, WSL2 `/dev/dxg` launch latency, Tensor Core utilization, and GPU compute/power saturation require `nsys`/`ncu` profiling to confirm.
- `cudnn.benchmark = False` was used intentionally for deterministic baseline stability; future optimized phases (cuDNN autotune, `torch.compile`, ONNX Runtime, TensorRT) will compare directly against this conservative baseline.
