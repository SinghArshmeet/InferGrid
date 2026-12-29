# Phase 11.2.1 Audit — Independent Evidence, P-State Root Cause & Memory Ownership

## 1. Findings Summary (Confirmed vs Refuted)

| # | Finding Audited | Verdict | Evidence |
|---|---|---|---|
| 1 | `BS=2` missing from benchmark | **Refuted (reporting omission only)** | Present in `benchmarks/results/phase-11-2-archive/preprocess_bench.json` across all `5` trials × `30` repeats; exact baseline matrix = `7 × 6 × 5 × 30 = 6,300` measured iterations |
| 2 | `82.6×` fused-vs-PyTorch speedup at `BS=32` | **Refuted (laptop P-state downclock artifact!)** | `nvidia-smi` telemetry caught `RTX 4060 Laptop GPU` dropping from **`P0` (`1890 MHz` SM / `8001 MHz` MEM)** to **`P8` (`210–300 MHz` SM / `405 MHz` MEM — `9×` SM / `19.8×` MEM drop!)** between CPU-heavy loops. At steady warm clocks (`P0/P3`, `1890/7001–8001 MHz`), true resident speedups are **`5.19×–6.61×` vs pre-allocated PyTorch CUDA** and **`3.28×–3.59×` vs separate 3 CUDA kernels** |
| 3 | `392 GB/s` bandwidth exceeds DRAM peak | **Confirmed (L2 cache reuse + clock state)** | `BS=16` (`12 MB`) & `BS=32` (`24 MB`) fit partially/fully inside RTX 4060's `24 MB` L2 cache (`336 GB/s` @ `BS=16`, `264 GB/s` @ `BS=32` repeated at P0/P3). On **`192.7–240 MB` rotating buffers (`8 × BS=32` >> L2)**, fused effective BW is **`164.0–202.8 GB/s`**, physically consistent with ~`256 GB/s` nominal GDDR6 peak |
| 4 | ImageNetV2 `+19.9%` / `+24.5%` E2E gains | **Confirmed (5× alternating paired trials)** | Across `5` alternating trials (`fused_first=False/True`, warm page cache, `1,000` unique IDs/model, final partial batch `8`, strict FP32 `TF32=False`, owner-aware D2D): **ResNet-18 median `1.189×` (`[1.171..1.204]`, `126.0 → 148.7 img/s`)**, **ResNet-50 median `1.296×` (`[1.200..1.400]`, `107.9 → 138.3 img/s`)**, **`1000/1000` Top-1 agreement**, **`0.00e+00`** max input & logit error |
| 5 | `copy_output_to_device_ptr()` raw-pointer risk | **Confirmed & Fixed** | Added `cudaPointerGetAttributes` check (rejects null, host, unregistered, and wrong-device pointers) + owner-aware `copy_output_to_torch_tensor(ws, dst, batch, height, width)` validating CUDA, device, dtype, contiguity, exact shape, and lifetime |
| 6 | Concurrent `PreprocessWorkspace` access with GIL released | **Confirmed & Fixed** | Added `std::mutex` in `PreprocessWorkspace::Impl` serializing all mutating/executing calls |
| 7 | Stale output readable after failed execution | **Confirmed & Fixed** | Added `last_valid_elements` cleared before execution and updated only after sync succeeds; `download_output()` and `copy_output_to_device_ptr()` fail closed when invalid |
| 8 | `download_output` Pybind11 integer overflow | **Confirmed & Fixed** | Added overflow-safe `batch * 3 * height * width` checks before allocating NumPy output |

## 2. Historical Evidence Preservation
- Original Phase 11.2 raw JSONs preserved untouched at `benchmarks/results/phase-11-2-archive/` (gitignored).
- Corrected Phase 11.2.1 measurements written separately to `benchmarks/results/phase-11-2-audit/` (`controlled_bench.json`, `imagenetv2_paired_5trials.json`).

## 3. Compute Sanitizer Re-Verification (Hardened Native Code, `sm_89`)
Executed against rebuilt `./native/build/test_preprocess_cpp` (including new host-pointer rejection & stale-output invalidation tests):
- `memcheck --leak-check full`: `LEAK SUMMARY: 0 bytes leaked in 0 allocations`, `ERROR SUMMARY: 0 errors` (`exit 0`)
- `racecheck`: `RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)` (`exit 0`)
- `initcheck`: `ERROR SUMMARY: 0 errors` (`exit 0`)
- `synccheck`: `ERROR SUMMARY: 0 errors` (`exit 0`)
- `ncu`: remains gated by Windows-host `ERR_NVGPUCTRPERM` (not modified automatically).

## 4. Remaining Limitations
- Laptop GPU dynamic P-states (`P0 ↔ P8`) under WSL2 cause large latency variance whenever benchmarks interleave long CPU phases with short GPU kernels.
- Raw `copy_output_to_device_ptr()` cannot verify allocation byte-length from an integer pointer alone; callers should always prefer owner-aware `copy_output_to_torch_tensor()`.
- `PIL` JPEG decode + bilinear resize/center-crop remain `70–85%` of total ImageNetV2 E2E runtime.
