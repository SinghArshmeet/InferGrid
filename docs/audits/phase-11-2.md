# Phase 11.2 Audit — Fused CUDA Image Preprocessing

## 1. Implementation Scope & Architectural Boundaries
- **Isolated & experimental:** All kernels live inside `native/cuda/preprocess.cu` and `engine/native/preprocess.py`. Production inference routing, FastAPI lifespan, and backend execution paths were **not** modified; FastAPI never initializes CUDA.
- **CPU-only CI safe:** `_infergrid_cuda` remains strictly optional; default CPU-only CI runs cleanly without `nvcc`, CUDA, or compilers.
- **Zero PyTorch headers inside `native/`:** Zero-host-roundtrip D2D transfer uses `PreprocessWorkspace::copy_output_to_device_ptr(std::uintptr_t, std::size_t)` with non-null and capacity validation.
- **Exact transform preservation:** ResNet-18 (`resize=256`, `crop=224`, bilinear) and ResNet-50 (`resize=232`, `crop=224`, bilinear) keep decoding, resizing, and center cropping on CPU so interpolation remains bit-identical to `torchvision`.

## 2. Memory Safety, Overflow & Sanitizer Results (`sm_89`)
All four Compute Sanitizer tools passed against `./native/build/test_preprocess_cpp` (covering `6` shapes including `B=0`, `1x1`, odd `7x13`, `31x33`, `127x129`, `4x224x224`, standalone 3-kernel chain, separate, fused, workspace pinned/async/resident, invalid `std=0`, and `size_t` overflow):

| Tool | Exact Result | Exit Code |
|---|---|---|
| **`memcheck --leak-check full`** | `LEAK SUMMARY: 0 bytes leaked in 0 allocations`, `ERROR SUMMARY: 0 errors` | `0` |
| **`racecheck`** | `RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)` | `0` |
| **`initcheck`** | `ERROR SUMMARY: 0 errors` | `0` |
| **`synccheck`** | `ERROR SUMMARY: 0 errors` | `0` |
| **`nsys`** | `30` fused (`1.79 µs` med / `3.32 µs` avg) vs `21` each separate (`3.52 + 2.36 + 3.00 = 8.88 µs` avg); **`7.57 MB` H2D vs `30.26 MB` D2H (`3.995x` smaller!)** | `0` |
| **`ncu`** | Remains gated by Windows-host `ERR_NVGPUCTRPERM` (not modified automatically) | `0` *(counter warning)* |

## 3. Known Limitations
1. **CPU decode/resize dominates remaining E2E runtime:** Keeping JPEG decode and bilinear resize/center-crop on CPU leaves `70–85%` of total ImageNetV2 latency unaccelerated (consistent with Amdahl's law).
2. **Staging overhead vs pageable DMA for small H2D-only:** Explicit CPU `memcpy` into pinned staging (`0.299 ms` at `BS=32`) makes `fused_pin_async_gpu` (`1.553 ms`) slightly slower than `fused_page_gpu` (`1.431 ms`) when only copying `UINT8` H2D. Pinned staging wins for `4x` larger FP32 host-to-host copies (`3.957 ms` vs `4.548 ms`).
3. **Production integration deferred:** Wiring optional fused CUDA preprocessing into `engine/backends/` and HTTP binary ingestion is intentionally out of scope for Phase 11.2.
4. **Separate `preprocess.cu` lines not gcov-instrumented:** Python wrapper coverage is measured directly by `pytest-cov` without artificial exclusions.
