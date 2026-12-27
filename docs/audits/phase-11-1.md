# Phase 11.1 Audit — CUDA C++ Toolchain, Native Extension & WSL2 Limitations

## 1. Installed Toolchain & Integrity Verification

| Component | Version | Location / Origin | Notes |
|---|---|---|---|
| **CUDA Toolkit** | `release 13.2, V13.2.86` (`13.2.2` runfile) | `$HOME/opt/cuda-13.2` (`7.2G`) | Official NVIDIA `cuda_13.2.2_595.71.05_linux.run`; MD5 `5d7a0bc1f719655f2083fc711cacf7cf` verified; SHA-256 `ba1f73f356810870272e3bfa25fcde98ffe1abb0f603fb65fe3461df7fa85c22`; extracted with `--tmpdir=$HOME/opt/_tmp` (bypassing `5.8G` `/tmp` tmpfs); installer deleted after install |
| **Host Compilers** | `gcc-14` / `g++-14` `14.3.0-14ubuntu1.1` | `/usr/bin/gcc-14`, `/usr/bin/g++-14` | Version-specific selection (`-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14`); global GCC alternatives untouched |
| **CMake / Ninja** | `cmake 4.2.3`, `ninja 1.13.2` | `/usr/bin/cmake`, `/usr/bin/ninja` | Installed via `apt-get --no-install-recommends` (`0 upgraded, 30 newly installed, 0 to remove`) |
| **Pybind11** | `3.1.0` | Optional `[dependency-groups] cuda-dev` | Not in `default-groups`; zero changes to PyTorch, ONNX Runtime, TensorRT, or CPU-CI deps |
| **Compute Sanitizer** | `2026.1.1.0 (build 38000597)` | `$HOME/opt/cuda-13.2/bin/compute-sanitizer` | Present; runtime gated by WSL2 WDDM debugger interface (see §2) |
| **Nsight Systems** | `2025.6.3.541-256337736014v0` | `$HOME/opt/cuda-13.2/bin/nsys` | **Working** under WSL2 (`130` `vector_add_kernel` instances captured, `1.31 µs` median) |
| **Nsight Compute** | `2026.1.1.0 (build 37634170)` | `$HOME/opt/cuda-13.2/bin/ncu` | Present; runtime gated by `ERR_NVGPUCTRPERM` (see §2) |
| **CUPTI** | `13.2` (`cupti.h`, `libcupti.so.13`) | `$HOME/opt/cuda-13.2/extras/CUPTI/` | Present |
| **Global Env / Drivers** | Unchanged | No `/usr/local/cuda*`, no Linux drivers | `CUDA_HOME` and `PATH` scoped strictly to `scripts/build_native.py` subprocess |

## 2. Compute Sanitizer & Profiler Verification (Phase 11.1.1 Update)

Following Windows-host enablement of the WDDM debugger interface, **all four Compute Sanitizer tools now initialize cleanly and pass with zero errors and zero leaks** on `RTX 4060 Laptop GPU (sm_89)`:

| Tool | Exact Command / Mode | Result | Exit Code |
|---|---|---|---|
| **`memcheck`** | `--tool memcheck --leak-check full --error-exitcode 1` | **`LEAK SUMMARY: 0 bytes leaked in 0 allocations`**, **`ERROR SUMMARY: 0 errors`** | `0` |
| **`racecheck`** | `--tool racecheck --error-exitcode 1` | **`RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)`** | `0` |
| **`initcheck`** | `--tool initcheck --error-exitcode 1` | **`ERROR SUMMARY: 0 errors`** | `0` |
| **`synccheck`** | `--tool synccheck --error-exitcode 1` | **`ERROR SUMMARY: 0 errors`** | `0` |
| **`nsys`** | `nsys profile --stats=true` | **Working** (`130` kernel instances, `1.31 µs` med; `260` H2D, `130` D2H) | `0` |
| **`ncu`** | `--metrics gpu__time_duration.sum` | **Blocked:** `ERR_NVGPUCTRPERM` (Windows host GPU Performance Counters not enabled for non-admin sessions; *not* modified automatically) | `0` *(warning: ncu exits 0 despite counter error)* |

*(All sanitizer runs exercised `14` lengths × `5` block sizes plus overflow and invalid block-size exception-unwinding checks.)*

## 2b. Native Memory Safety & Overflow Corrections (Phase 11.1.1)
- Added `checked_buffer_bytes<T>(count)` in `native/include/infergrid/cuda_raii.hpp` and used it in `DeviceBuffer<T>`, `PinnedHostBuffer<T>`, and `native/cuda/vector_add.cu` to prevent `count * sizeof(T)` `size_t` overflow.
- Replaced `(n + bs - 1) / bs` in `compute_grid_size()` with overflow-safe `((n - 1) / bs) + 1` and validated `grid <= prop.maxGridSize[0]` before `static_cast<unsigned int>`.
- Removed unused `-DCMAKE_C_COMPILER` flag from `scripts/build_native.py` (clean CMake configure with zero warnings).
- Added C++ overflow & invalid-block-size exception-unwinding checks to `native/tests/test_vector_add_cpp.cpp` (verified `0` leaks under `memcheck --leak-check full`).
- Verified RAII move-only cleanup, empty inputs (`n == 0`), non-contiguous rejection, mismatched lengths, invalid dtypes/dims, and `CudaError` propagation.

## 3. Compatibility & Safety Checks

- **Existing ML backends unaffected:** Post-install smoke verified `torch==2.15.0+cu132` (`diff=0.00e+00`), `onnxruntime-gpu==1.32.0` (`CPU` + `CUDA` + `Tensorrt` EPs), and `tensorrt-cu13==11.5.0.63` (`trt.Runtime` initialized; historical unsigned `v1` manifests preserved untouched and untrusted).
- **Build isolation:** `native/build/` (`12M`) is gitignored; `engine/native/availability.py` never imports CUDA on module load; CPU-only CI runs cleanly with zero CUDA/compiler dependencies.
- **No dynamic-library shadowing:** Global `LD_LIBRARY_PATH` remains unset. The compiled extension (`_infergrid_cuda.cpython-312-x86_64-linux-gnu.so`, `301K`) resolves `libcudart.so.13` via `BUILD_RPATH` cleanly.

## 4. Regression & Coverage Summary

- **Ruff format / lint:** `339 files already formatted`, `All checks passed!`
- **Strict Mypy:** `Success: no issues found in 158 source files`
- **Standalone C++/CUDA binary (`test_vector_add_cpp`):** `PASS: 14 lengths x 5 block sizes` (`sm_89`, `warp=32`, runtime `13020`)
- **Focused native pytest (3x consecutive):** `19 passed` x 3 (`6.33s`, `3.29s`, `3.13s`)
- **Isolated CPU-only suite (`CUDA_VISIBLE_DEVICES=""`, PG16 + Redis `/13`):** `292 passed, 31 skipped`, **`85.96%`** coverage (`>= 85.00%` gate)
- **Full CUDA GPU + TensorRT 11.5 + native suite (PG16 + Redis `/14`):** `323 passed, 0 skipped`, **`87.53%`** coverage (`>= 85.00%` gate)
- **`engine/native/` Python coverage:** `availability.py` `93.44%`, `vector_add.py` `98.56%` (no artificial exclusions). Native C++ line coverage is not separately instrumented (`gcov`/`llvm-cov` omitted for this single educational kernel).
