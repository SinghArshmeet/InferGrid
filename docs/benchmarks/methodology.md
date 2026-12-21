# InferGrid Benchmark Methodology

## Purpose

Defines the reproducible measurement protocol used for InferGrid's Phase 2 PyTorch CPU/GPU baseline and future comparisons against ONNX Runtime, TensorRT, dynamic batching, and custom CUDA kernels.

## Execution Profiles

| Profile | Warm-up Iterations | Measured Iterations | Independent Repetitions | Total Samples / Config |
| --- | --- | --- | --- | --- |
| `smoke` | 3 | 10 | 1 | 10 batches |
| `standard` | 10 | 50 | 3 | 150 batches |
| `extended` | 30 | 200 | 5 | 1,000 batches |

## Timing Scopes

1. **`model_only`:** Model and input tensor are already resident on the target device (`cpu` or `cuda`). Excludes weight loading, input generation, and H2D/D2H transfers.
   - CPU timing: `time.perf_counter_ns()`
   - GPU timing: `torch.cuda.Event(enable_timing=True)` pairs synchronized **once** after each repetition loop.
2. **`end_to_end`:** Includes host-to-device copy (`to(device, dtype)`), forward pass (`model(x)`), and device-to-host output copy (`.cpu()`). Timed with synchronized wall-clock `time.perf_counter_ns()`.
3. **Cold start (reported separately):** Model instantiation/device placement and first un-warmed inference latency are measured outside steady-state timing loops.

## Precision & Determinism Rules

- Default **strict FP32**: `torch.backends.cuda.matmul.allow_tf32 = False` and `torch.backends.cudnn.allow_tf32 = False`.
- `cudnn.benchmark = False` to avoid non-deterministic auto-tuner variance across runs.
- Identical model weights (`state_dict` cloned from CPU) and identical seeded NCHW FP32 source input (`torch.Generator(device="cpu").manual_seed(42)`) across compared devices/precisions.
- All runs use `model.eval()` and `torch.inference_mode()`.
- Throughput is strictly **sequential** (`total_samples / total_elapsed_s`).

## Pre-Declared Numerical Correctness Tolerances

Evaluated against `cpu_fp32` on identical synthetic seeded inputs (measures numerical agreement, **not** dataset accuracy):

| Comparison | Max Abs | Mean Abs | Max Rel (`eps=1e-6`) | Min Cosine Sim | Min Top-1 | Min Top-5 |
| --- | --- | --- | --- | --- | --- | --- |
| `cuda_fp32` vs `cpu_fp32` | `1e-4` | `1e-5` | `1e-2` | `0.99999` | `1.00` | `1.00` |
| `cuda_fp16` vs `cpu_fp32` | `5e-2` | `5e-3` | `1e-1` | `0.99900` | `0.95` | `0.90` |

## Memory Telemetry Separation

- **Process-level GPU memory:** `torch.cuda.memory_allocated()`, `max_memory_allocated()`, `max_memory_reserved()` (tracks this Python process only).
- **Device-wide GPU memory:** `nvmlDeviceGetMemoryInfo()` (includes Windows host/compositor VRAM usage on WSL2).
- `torch.cuda.empty_cache()` is called **only between configurations**, never inside timed loops.

## Result Integrity

- Every run writes to a unique directory (`<run_id>/`) and never overwrites previous results.
- P99 estimates with `count < 100` are explicitly flagged as exploratory.
- Missing or skipped configurations are never interpolated in charts.
