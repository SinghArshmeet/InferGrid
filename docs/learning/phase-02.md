# Phase 2 Learning Guide — GPU Computing & PyTorch Inference Benchmarking

This guide explains the core computer science and GPU architecture concepts behind InferGrid's Phase 2 benchmark suite, referencing the actual implementation in `benchmarks/`.

## 1. CPU vs. GPU Architecture

- **CPU (AMD Ryzen 7 7435HS — 8 cores / 16 threads):** Optimized for **low-latency sequential control flow**. Large caches, sophisticated branch predictors, and deep out-of-order execution make single-threaded or small-task execution fast.
- **GPU (NVIDIA RTX 4060 Laptop GPU — Ada Lovelace, CC `8.9`, 8 GB VRAM):** Optimized for **massive data-parallel throughput**. Thousands of simpler CUDA cores execute the same instruction across many elements in parallel (SIMT: Single Instruction, Multiple Threads), hiding memory latency through warp scheduling.

## 2. Sequential vs. Parallel Execution & Tensors

Neural network inputs are multidimensional arrays called **tensors**. Our vision benchmarks use **NCHW** layout:
- `N` = batch size (number of images processed together)
- `C` = channels (`3` for RGB)
- `H` = height (`224`)
- `W` = width (`224`)

So a batch of 8 RGB images has shape `(8, 3, 224, 224)` and contains `8 * 3 * 224 * 224 = 1,204,224` floating-point elements (`~4.59 MiB` in FP32, `~2.30 MiB` in FP16).

## 3. Forward Propagation & Convolutions

In inference (`model.eval()` + `torch.inference_mode()`), we run **forward propagation only**—no gradient tracking, no backpropagation, and no optimizer state. ResNet-18 and ResNet-50 are dominated by **2D convolutions** (`Conv2d`), **batch normalization** (`BatchNorm2d`, using frozen running mean/var in `eval()`), residual additions, and `ReLU` activations. Convolution slides small filter kernels over spatial dimensions across channels—each output pixel is an independent dot product, which maps naturally onto GPU parallel matrix multiplications (via cuDNN / im2col / Winograd / implicit GEMM).

## 4. Batch Size: Why Small Workloads Can Be Slower on GPUs

Launching a GPU kernel has fixed overhead (CPU launch dispatch, WSL2 `/dev/dxg` virtualization layer, CUDA stream scheduling). For a tiny batch (`bs=1` on a small model), kernel launch and H2D/D2H memory transfer overhead can rival or exceed actual arithmetic time, leaving most GPU Streaming Multiprocessors (SMs) idle. Increasing `batch_size` amortizes kernel launch overhead and increases arithmetic intensity, letting the GPU saturate its compute units and achieve much higher **samples/second**.

## 5. FP32, FP16, TF32, CUDA Cores & Tensor Cores

| Format | Total Bits | Exponent | Mantissa | Notes |
| --- | --- | --- | --- | --- |
| **FP32** | 32 | 8 | 23 | Full single precision baseline; runs on FP32 CUDA Cores when TF32 is disabled. |
| **TF32** | 19 (stored in 32) | 8 | 10 | NVIDIA Tensor Core mode for FP32 inputs; faster but lower mantissa precision. |
| **FP16** | 16 | 5 | 10 | Half precision; halves memory footprint & bandwidth and activates Ada **Tensor Cores**. |

In `benchmarks/runner.py`, we explicitly set:
```python
torch.backends.cuda.matmul.allow_tf32 = config.allow_tf32
torch.backends.cudnn.allow_tf32 = config.allow_tf32
```
Default is `False` so strict FP32 is never silently mixed with TF32!

## 6. GPU Synchronization & Correct Timing

CUDA kernel launches are **asynchronous**: `model(x)` returns immediately on the CPU while the GPU is still computing!

- **Wrong way:** `t0 = time.perf_counter(); y = model(x); t1 = time.perf_counter()` measures *launch time*, not execution time.
- **Right way (Model-Only GPU):** In `benchmarks/timing.py::measure_cuda_model_only`, we record `torch.cuda.Event(enable_timing=True)` pairs around each iteration, call `torch.cuda.synchronize()` **once after the loop**, and read hardware timestamps with `start.elapsed_time(end)`.
- **Right way (End-to-End GPU):** In `measure_cuda_end_to_end`, we synchronize and measure wall-clock time (`time.perf_counter_ns()`) across H2D copy + inference + D2H copy (`.cpu()` forces synchronization).
- **Avoid in timed loops:** `torch.cuda.empty_cache()`, logging, random input generation, and unnecessary mid-loop syncs.

## 7. Latency vs. Throughput & Percentiles

- **Latency (ms/batch):** Time taken to complete one inference call.
- **Throughput (samples/sec):** Total completed samples divided by total elapsed measurement time (`benchmarks/metrics.py::compute_throughput`). Our Phase 2 benchmarks measure **sequential** throughput (one batch at a time).
- **Percentiles (`P50`/median, `P90`, `P95`, `P99`):** Averages hide tail spikes. `P95 = 12 ms` means 95% of runs finished in `<= 12 ms`. With fewer than 100 samples, `P99` is noisy, so `metrics.py` flags `p99_exploratory = True`.

## 8. Warm-up Iterations & Numerical Correctness

The first few inference calls trigger lazy CUDA context setup, kernel JIT/selection, cuDNN workspace allocation, and memory allocator growth. Running `warmup_iterations` before timing ensures steady-state measurements. Cold-start load and first-inference times are recorded **separately**.

In `benchmarks/correctness.py`, we compare `cuda_fp32` and `cuda_fp16` against `cpu_fp32` using synthetic seeded inputs:
- **Max/mean absolute error**
- **Safe relative error** (`|cand - ref| / max(|ref|, 1e-6)`)
- **Cosine similarity**
- **Top-1 agreement & Top-5 overlap**
- **NaN / Inf checks**

> **Important:** Agreement on synthetic random inputs verifies *numerical stability*, **not** ImageNet classification accuracy!

## 9. Guided Code Walkthrough

1. Start at [config.py](../../benchmarks/config.py) — pure-Python enums, `PROFILE_DEFAULTS`, and immutable `BenchmarkConfig` validation.
2. Read [metrics.py](../../benchmarks/metrics.py) — linear percentile interpolation, latency distribution stats, exploratory P99 flag, throughput, and speedup formulas.
3. Read [models.py](../../benchmarks/models.py) — `TinyConvNet`, official `torchvision` ResNet-18/50 loaders, deterministic input generator, and conservative VRAM estimation.
4. Read [timing.py](../../benchmarks/timing.py) — CPU `perf_counter_ns()`, batched CUDA event timing, and synchronized end-to-end timing.
5. Read [correctness.py](../../benchmarks/correctness.py) — pre-declared FP32/FP16 tolerances and error metric calculations.
6. Read [hardware.py](../../benchmarks/hardware.py) — separates **process-level** PyTorch allocator stats from **device-wide** NVML readings.
7. Read [runner.py](../../benchmarks/runner.py) — orchestrates profiles, cold-start timing, OOM recovery, `KeyboardInterrupt` preservation, and cleanup between configs.
8. Read [reporting.py](../../benchmarks/reporting.py) and [plotting.py](../../benchmarks/plotting.py) — non-overwriting JSON/CSV/Markdown exports and 7 PNG/SVG charts.
9. Run via [cli.py](../../benchmarks/cli.py).
