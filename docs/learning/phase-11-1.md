# Phase 11.1 Learning Guide — CUDA C++ Fundamentals & First Native Kernel

This guide explains InferGrid's first custom C++17 / CUDA kernel (`vector_add`) from first principles, targeting our **NVIDIA RTX 4060 Laptop GPU** (`sm_89`, Ada Lovelace, `8,187.5 MiB` VRAM, warp size `32`) under WSL2.

---

## 1. CPU vs GPU Execution

| Property | CPU (Ryzen 7 7435HS) | GPU (RTX 4060 Laptop, `sm_89`) |
|---|---|---|
| Design goal | Low single-thread latency | Massive parallel throughput |
| Execution units | Few powerful cores (8c / 16t), big caches, branch prediction | Many Streaming Multiprocessors (SMs), thousands of lightweight threads |
| Memory hierarchy | Large L1/L2/L3 caches, ~50–80 GB/s DDR5 | Smaller per-SM caches, **~256 GB/s** GDDR6 (theoretical peak, ~128-bit @ 16 Gbps) |
| Latency hiding | Out-of-order execution + speculative caches | Switching instantaneously between ready **warps** |

---

## 2. SIMD vs SIMT

- **SIMD (Single Instruction, Multiple Data — CPU AVX2/AVX-512):** One instruction explicitly packs 8 or 16 floats into a wide vector register (`__m256`, `__m512`). The programmer or compiler manages lanes together.
- **SIMT (Single Instruction, Multiple Threads — CUDA):** You write *scalar* code for **one thread** (`c[idx] = a[idx] + b[idx]`). The GPU hardware groups **32 consecutive threads into a warp** and issues the same instruction across all 32 lanes simultaneously, with per-thread predicates and independent register state.

---

## 3. CUDA Programming Model: Host, Device, Threads, Blocks & Grids

- **Host:** The CPU and system RAM (`std::vector`, NumPy arrays).
- **Device:** The GPU and VRAM (`cudaMalloc` pointers). Host and device have **separate address spaces** connected over PCIe (virtualized through WSL2/WDDM).
- **Thread hierarchy (1D for `vector_add`):**
  - **Thread:** Runs one copy of `__global__ void vector_add_kernel(...)`. Has unique `threadIdx.x` inside its block (`0 .. blockDim.x - 1`).
  - **Warp:** 32 consecutive threads (`warpSize == 32`). Minimum scheduling unit on an SM.
  - **Block (CTA):** Group of `blockDim.x` threads (e.g., 256 = 8 warps) assigned to **one SM**. Has unique `blockIdx.x` (`0 .. gridDim.x - 1`). Threads in a block can share `__shared__` memory and call `__syncthreads()`.
  - **Grid:** All blocks launched by one kernel call (`gridDim.x` blocks total).

```mermaid
flowchart TB
    G["Grid (gridDim.x = ceil(N / blockDim.x) blocks)"]
    G --> B0["Block 0 (blockIdx.x = 0)<br/>threadIdx.x = 0..255"]
    G --> B1["Block 1 (blockIdx.x = 1)<br/>threadIdx.x = 0..255"]
    G --> BL["Last Block (tail)<br/>idx >= N guarded by if (idx &lt; n)"]
```

### Global Thread Index Formula
```cpp
global_idx = blockIdx.x * blockDim.x + threadIdx.x;
```

### Worked Numerical Examples (`blockDim.x = 256`)

1. **`N = 1000` (non-aligned length):**
   - `gridDim.x = (1000 + 256 - 1) / 256 = 1255 / 256 = 4` blocks → `4 * 256 = 1024` launched threads.
   - Block 0 handles `idx = 0..255`.
   - Block 3 handles `idx = 768..1023`:
     - Thread `threadIdx.x = 231` → `3 * 256 + 231 = 999` (`999 < 1000` → executes!).
     - Thread `threadIdx.x = 232..255` → `1000..1023` (`>= 1000` → skipped by bounds check!).
2. **`N = 1,000,000`:**
   - `gridDim.x = (1000000 + 256 - 1) / 256 = 3907` blocks → `1,000,192` threads (192 tail threads idle).
3. **`N = 0`:**
   - Our wrapper returns immediately without launching a kernel (CUDA rejects `gridDim.x == 0`).

---

## 4. Line-by-Line Kernel Walkthrough ([`native/cuda/vector_add.cu`](../../native/cuda/vector_add.cu))

```cpp
__global__ void vector_add_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    std::size_t n
) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    if (idx < n) {
        c[idx] = a[idx] + b[idx];
    }
}
```

- `__global__`: Callable from the **host**, runs on the **device**, must return `void`.
- `const float* __restrict__`: Promises read-only inputs and non-aliasing pointers so the compiler can emit read-only cache / coalesced load instructions (`LDG.E`).
- `static_cast<std::size_t>(...)`: Prevents 32-bit unsigned overflow if `N` ever exceeds `2^32 - 1`.
- `if (idx < n)`: Mandatory bounds guard preventing out-of-bounds global memory access in the tail block.
- `c[idx] = a[idx] + b[idx]`: Adjacent threads read/write adjacent 4-byte floats → **perfectly coalesced** 128-byte cache-line transactions per warp!

### Kernel Launch Syntax
```cpp
vector_add_kernel<<<grid_size, block_size, 0, stream.get()>>>(
    d_a.get(), d_b.get(), d_c.get(), n
);
```
The four execution-configuration parameters inside `<<<...>>>` are:
1. `grid_size`: Number of blocks in the grid.
2. `block_size`: Number of threads per block (`1..1024`).
3. `0`: Dynamic shared-memory bytes per block (none needed here).
4. `stream.get()`: CUDA stream handle (ordered FIFO command queue).

---

## 5. Essential CUDA Runtime APIs, Streams & Events

- `cudaMalloc(&ptr, bytes)` / `cudaFree(ptr)`: Allocate and free device VRAM. Expensive on every call (tens to hundreds of microseconds) — reuse buffers with `VectorAddWorkspace` in hot loops!
- `cudaMemcpyAsync(dst, src, bytes, direction, stream)`: Copies memory between host and device asynchronously on `stream`.
- `cudaStream_t`: Ordered queue of GPU commands. Operations in the same stream run sequentially; different streams can overlap.
- `cudaEvent_t`: Hardware timestamp marker placed inside a stream. `cudaEventElapsedTime(&ms, start, stop)` measures **exact GPU-side duration** without host scheduling noise (never time async kernels with only `steady_clock` without synchronizing!).
- `cudaStreamSynchronize` / `cudaDeviceSynchronize`: Blocks the host thread until queued GPU work completes and surfaces asynchronous execution errors.
- `cudaGetLastError()`: Checks **synchronous launch configuration errors** (invalid grid/block dims) right after `<<<...>>>`.

---

## 6. Memory Bandwidth, Arithmetic Intensity & Why Simple Kernels Can Be Slower

For FP32 `C[i] = A[i] + B[i]`, every element performs:
- **2 reads + 1 write** = `3 * 4 = 12 bytes` of useful DRAM traffic.
- **1 floating-point addition** (`1 FLOP`).

$$\text{Arithmetic Intensity} = \frac{1\ \text{FLOP}}{12\ \text{bytes}} \approx 0.083\ \text{FLOP/byte}$$

This is **heavily memory-bandwidth bound**. Useful effective bandwidth is:

$$\text{Effective Bandwidth (GB/s)} = \frac{3 \times N \times 4\ \text{bytes}}{t_{\text{kernel}}\ (\text{s}) \times 10^9}$$

*(Note: decimal **GB/s** divides by `10^9`; binary **GiB/s** divides by `2^30 = 1,073,741,824` — roughly `6.9%` smaller numerically!)*

**Why simple GPU kernels lose to CPU at small `N` (and why benchmarking fairness matters):**
1. **`cudaMalloc`/`cudaFree` overhead** (~0.2–4 ms per one-shot call).
2. **PCIe H2D + D2H transfers** (`12 * N` bytes crossing host↔GPU twice dominates kernel time).
3. **Kernel launch + WSL2/WDDM virtualization latency** (~5–25 µs fixed floor).
4. **CPU cache locality:** For `N <= 100K` (`<= 1.2 MB` working set), all three arrays fit right inside Ryzen 7's L2/L3 cache!
5. **Cache-influenced vs DRAM bandwidth:** On RTX 4060 (`24 MB` L2 cache), `N = 1M` (`12 MB` total) measures **L2 cache bandwidth** (~`380–560 GB/s`), *not* physical GDDR6 DRAM bandwidth (~`220–233 GB/s` observed at `N = 10M–25M`, `120–300 MB`).
6. **Fresh CPU allocation / page-faulting trap:** Calling `tensor.cpu().numpy()` on a `100 MB` (`N = 25M`) result inside a timed loop adds ~`90–122 ms` of OS page-faulting and CPU allocation. Always compare **pre-allocated buffer vs pre-allocated buffer** when benchmarking H2D+kernel+D2H!

Only when **`N` is large enough** (or inputs **stay resident on the GPU** across fused operations / models) does GPU throughput pay off.

---

## 7. C++ RAII & Pybind11 Bindings

- **RAII (`native/include/infergrid/cuda_raii.hpp`):** `DeviceBuffer<T>`, `PinnedHostBuffer<T>`, `CudaStream`, and `CudaEvent` are **move-only** classes whose `noexcept` destructors always release CUDA resources — zero leaks even if an exception unwinds mid-call.
- **Pybind11 (`native/bindings/module.cpp`):** Exposes `_infergrid_cuda` as a thin Python C extension. It validates 1D contiguous `float32` NumPy arrays before entering C++, **releases Python's GIL (`py::gil_scoped_release`)**, calls the C++/CUDA library directly with zero copies beyond the output buffer, and translates failures to Python exceptions mapped to `EngineError`.

---

## 8. Compilation, Linking, Testing & Benchmarking Commands

```bash
# 1. Install build prerequisites (version-specific gcc-14, no global alternatives changed)
sudo apt-get install --no-install-recommends gcc-14 g++-14 cmake ninja-build

# 2. Build optional native extension & standalone C++ test binary (isolated CUDA 13.2)
uv run --group gpu --group tensorrt --group cuda-dev python scripts/build_native.py

# 3. Run standalone C++ test binary & Compute Sanitizer
./native/build/test_vector_add_cpp
"$HOME/opt/cuda-13.2/bin/compute-sanitizer" --tool memcheck ./native/build/test_vector_add_cpp
"$HOME/opt/cuda-13.2/bin/compute-sanitizer" --tool racecheck ./native/build/test_vector_add_cpp
"$HOME/opt/cuda-13.2/bin/compute-sanitizer" --tool initcheck ./native/build/test_vector_add_cpp
"$HOME/opt/cuda-13.2/bin/compute-sanitizer" --tool synccheck ./native/build/test_vector_add_cpp

# 4. Run Python unit + hardware correctness tests
uv run --group gpu --group tensorrt pytest tests/unit/test_native_vector_add.py -v

# 5. Run benchmark & regenerate PNG/SVG charts
uv run --group gpu --group tensorrt python scripts/bench_phase11_vector_add.py
```

---

## 9. Troubleshooting & Non-Destructive Rollback

- **`Unsupported gcc version`:** Pass `--host-compiler g++-14` to `scripts/build_native.py` (Ubuntu 26.04 defaults to `gcc-15`; keeping `gcc-14` installed side-by-side never changes global alternatives).
- **`libcudart.so.13` conflict with PyTorch/ORT/TRT:** Never export `$HOME/opt/cuda-13.2/lib64` into global `LD_LIBRARY_PATH`. `scripts/build_native.py` scopes `CUDA_HOME` and `PATH` strictly to the build subprocess.
- **CPU-only / unbuilt environment:** `engine/native/availability.py` never imports CUDA and reports `available=False` cleanly; all existing CI jobs stay green.
- **Non-destructive rollback:**
  1. Remove compiled build outputs: `rm -rf native/build`
  2. Remove user-local CUDA Toolkit (leaves Windows driver, `.venv`, PyTorch, ORT, TensorRT untouched): `rm -rf "$HOME/opt/cuda-13.2" "$HOME/opt/_downloads"`
  3. Optionally remove system build tools: `sudo apt-get remove gcc-14 g++-14 cmake ninja-build`
