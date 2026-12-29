# Phase 11.2 Learning Guide — Fused CUDA Image Preprocessing

This guide explains InferGrid's **fused RGB `UINT8 NHWC -> FP32 NCHW` CUDA preprocessing kernel** (`native/cuda/preprocess.cu`) from first principles, targeting **NVIDIA RTX 4060 Laptop GPU** (`sm_89`, `24 MB` L2 cache, warp `32`).

---

## 1. RGB Image Memory Layout: HWC vs CHW

A `224 x 224` RGB image has `H * W * C = 50,176 * 3 = 150,528` pixel values.

- **HWC / NHWC (Interleaved — PIL, OpenCV, NumPy default):**
  `[R0, G0, B0, R1, G1, B1, ..., R(HW-1), G(HW-1), B(HW-1)]`
  - Byte size as `UINT8`: **`150,528` bytes (`147 KiB`)**
- **CHW / NCHW (Planar — PyTorch, ONNX Runtime, TensorRT):**
  `[R0, R1, ..., R(HW-1),  G0, G1, ..., G(HW-1),  B0, B1, ..., B(HW-1)]`
  - Byte size as `FP32`: **`602,112` bytes (`588 KiB`) — `4x` larger!**

```text
NHWC (UINT8, 150 KB/img):  [R0 G0 B0 | R1 G1 B1 | R2 G2 B2 | ...]
                                   │
                1 Fused CUDA Kernel (uint8->fp32/255, transpose, normalize)
                                   ▼
NCHW (FP32,  602 KB/img):  [R0 R1 R2 ...][G0 G1 G2 ...][B0 B1 B2 ...]
```

---

## 2. CUDA Thread Indexing for Images

We map **1 thread per spatial pixel `p = (b, y, x)`** across the whole batch:

```cpp
const std::size_t p =
    static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
    static_cast<std::size_t>(threadIdx.x);
const std::size_t total_pixels = batch * hw;
if (p >= total_pixels) return;

const std::size_t b   = p / hw;
const std::size_t pos = p - (b * hw);
const std::size_t in_base  = p * 3U;
const std::size_t out_base = (b * 3U * hw) + pos;
```

- Using `std::size_t` prevents 32-bit overflow on large batches.
- `p >= total_pixels` safely guards tail-block threads for arbitrary odd heights/widths (e.g., `1x7x13x3`, `2x31x33x3`).

---

## 3. Warps & Memory Coalescing

On NVIDIA GPUs, **32 consecutive threads execute as one warp**:
- **Input read (`in_nhwc[p * 3 + c]`):** Threads `0..31` read `32 * 3 = 96` **contiguous bytes** (3 aligned 32-byte L1/L2 memory sectors — zero wasted cache lines!).
- **Output write (`out_nchw[out_base + c * hw]`):** Threads `0..31` write consecutive `float`s (`pos = 0..31`) into plane R, then plane G, then plane B — **three 100% coalesced 128-byte cache-line transactions!**

---

## 4. Kernel Fusion & Global Memory Traffic

Compare **3 separate kernels** vs **1 fused kernel** per pixel (`3` RGB channels):

| Approach | Kernel Launches | Intermediate VRAM Buffers | Global DRAM Traffic (Bytes / RGB Channel) |
|---|---:|---:|---:|
| **Separate 3 kernels** | `3` | `2 x FP32` (`1.2 MB/img`) | `1 (read u8) + 4 (write f32) + 4 (read f32) + 4 (write f32) + 4 (read f32) + 4 (write f32)` = **`21 bytes`** |
| **Fused 1 kernel** | **`1`** | **`0`** | `1 (read u8) + 4 (write f32)` = **`5 bytes`** (**`4.2x` less traffic!**) |

Each channel does only 3 FLOPs (`div 255`, `sub mean`, `div std`):
- **Fused arithmetic intensity:** `3 FLOP / 5 bytes = 0.60 FLOP/byte`
- **Separate arithmetic intensity:** `3 FLOP / 21 bytes = 0.14 FLOP/byte`

Both are **memory-bandwidth bound** — so cutting DRAM traffic by `4.2x` directly cuts resident GPU kernel time and eliminates `2` extra launch overheads plus `2` intermediate FP32 allocations (`38.5 MB` saved at `B=32`)!

> **Benchmarking caution (Phase 11.2.1):** Laptop GPUs aggressively drop P-states (`P0 1890/8001 MHz` → `P8 210/405 MHz`) whenever CPU-heavy loops leave the GPU idle. Always record `nvidia-smi` clock/power telemetry and separate repeated-buffer L2 bandwidth (`BS=16–32` fits in `24 MB` L2) from rotating-buffer `>L2` bandwidth (`192–240 MB` working set → `~164–203 GB/s` on RTX 4060 Laptop).

---

## 5. Pinned vs Pageable Memory, Streams & Asynchronous Execution

- **Pageable memory (`np.empty`, `std::vector`):** The OS can swap or move these pages anytime. When you call `cudaMemcpyAsync`, the CUDA driver must **first copy** your data on the CPU into a hidden internal pinned staging buffer before DMA can transfer it to the GPU!
- **Pinned (page-locked) memory (`cudaMallocHost` via RAII `PinnedHostBuffer<T>`):** Locked in physical RAM — the GPU's DMA engine reads/writes directly over PCIe at full link speed.
- **Buffer lifetime safety:** Because `cudaMemcpyAsync` returns before DMA finishes, you **must never overwrite** a pinned staging buffer or read a destination buffer until the owning `cudaStream_t` (or a `cudaEvent_t`) synchronizes. `PreprocessWorkspace` synchronizes on its dedicated non-blocking stream before returning or reusing buffers.
- **PCIe H2D transfer savings:** Uploading `UINT8` (`147 KiB/img`) instead of `FP32` (`588 KiB/img`) cuts PCIe H2D traffic by **`4x`** (`4.7 MB` vs `18.8 MB` at `B=32`!).

---

## 6. Amdahl's Law & End-to-End Pipelines

$$\text{Speedup}_{\text{total}} = \frac{1}{(1 - p) + \frac{p}{s}}$$

Even if fused CUDA preprocessing accelerates the `(convert + transpose + normalize + H2D)` fraction $p$ by `5x–10x`, **if synchronous CPU JPEG decode + PIL resize/center-crop account for 70–85% of total image-to-prediction time**, the total end-to-end speedup is strictly capped by that unaccelerated fraction!

That is why Phase 11.2 reports **three separate timing boundaries** honestly:
1. **Resident kernel-only** (`cudaEventElapsedTime` on GPU buffers)
2. **Host-to-host / GPU-resident preprocessing** (including staging + H2D + optional D2H)
3. **Complete ImageNetV2 image-to-prediction** (`PIL decode -> resize/crop -> preprocess -> model inference`)

---

## 7. Reproducing Build, Sanitizer & Benchmarks

```bash
# Build native extension + standalone test binaries (isolated CUDA 13.2)
uv run --group gpu --group tensorrt --group cuda-dev python scripts/build_native.py --host-compiler g++-14

# Run Compute Sanitizer (all 4 tools)
"$HOME/opt/cuda-13.2/bin/compute-sanitizer" --tool memcheck --leak-check full --error-exitcode 1 ./native/build/test_preprocess_cpp
"$HOME/opt/cuda-13.2/bin/compute-sanitizer" --tool racecheck --error-exitcode 1 ./native/build/test_preprocess_cpp
"$HOME/opt/cuda-13.2/bin/compute-sanitizer" --tool initcheck --error-exitcode 1 ./native/build/test_preprocess_cpp
"$HOME/opt/cuda-13.2/bin/compute-sanitizer" --tool synccheck --error-exitcode 1 ./native/build/test_preprocess_cpp

# Run 7-implementation benchmark + charts
PYTHONPATH=. uv run --group gpu --group tensorrt python scripts/bench_phase112_preprocess.py

# Run paired 1,000-sample ImageNetV2 ResNet-18 & ResNet-50 workload validation
PYTHONPATH=. uv run --group gpu --group tensorrt python scripts/eval_phase112_imagenetv2.py
```
