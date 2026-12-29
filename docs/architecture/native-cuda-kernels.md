# Optional Native C++17 / CUDA Extension Architecture (Phase 11.1–11.2)

InferGrid isolates custom C++17 / CUDA kernels inside `native/` (built with CMake + Ninja + Pybind11 against user-local CUDA Toolkit `13.2` and `g++-14`, targeting `sm_89`) with zero impact on CPU-only CI or the FastAPI control plane.

## Directory Layout
```text
native/
├── CMakeLists.txt                   # C++17, CUDA C++17, explicit sm_89, Ninja, Pybind11
├── include/infergrid/
│   ├── cuda_error.hpp               # CudaError + INFERGRID_CUDA_CHECK / CHECK_LAST
│   ├── cuda_raii.hpp                # checked_buffer_bytes, DeviceBuffer, PinnedHostBuffer, CudaStream, CudaEvent
│   ├── vector_add.hpp               # Phase 11.1 FP32 vector addition API & workspace
│   └── preprocess.hpp               # Phase 11.2 RGB UINT8 NHWC -> FP32 NCHW API & workspace
├── src/vector_add_cpu.cpp           # Pure C++17 CPU reference
├── cuda/
│   ├── vector_add.cu                # Custom vector_add kernel + timing
│   └── preprocess.cu                # Standalone + separate + fused CUDA preprocessing kernels
├── bindings/module.cpp              # Thin Pybind11 `_infergrid_cuda` module (GIL released)
└── tests/
    ├── test_vector_add_cpp.cpp      # Standalone C++/CUDA sanitizer target
    └── test_preprocess_cpp.cpp      # Standalone C++/CUDA sanitizer target

engine/native/
├── __init__.py
├── availability.py                  # Pure-Python discovery (zero CUDA init on import)
├── vector_add.py                    # Typed optional vector_add wrappers
└── preprocess.py                    # Typed optional preprocessing wrappers & ImageNet constants
```

## Safety & Isolation Guarantees
- **Optional build:** Default `uv` environments and GitHub Actions CI never require `nvcc`, `gcc-14`, `cmake`, `ninja`, or `pybind11` (optional `[dependency-groups] cuda-dev`).
- **Zero CUDA in FastAPI parent:** `engine/native/availability.py` inspects build output via `importlib` without initializing CUDA; production inference routing is untouched.
- **Zero PyTorch headers in `native/`:** Zero-host-roundtrip integration with PyTorch GPU tensors uses owner-aware `copy_output_to_torch_tensor()` in `engine/native/preprocess.py` (validates CUDA storage, device match, `float32`, contiguity, exact shape, and lifetime) backed by `PreprocessWorkspace::copy_output_to_device_ptr()` (`cudaPointerGetAttributes` validates device-memory type & matching device index).
- **Thread & stale-output safety (Phase 11.2.1):** `PreprocessWorkspace` serializes all mutating/executing calls with an internal `std::mutex` (safe under `py::gil_scoped_release`) and tracks `last_valid_elements` so failed executions invalidate prior output and reads fail closed.
- **Memory & overflow safety:** Move-only RAII wrappers, `checked_buffer_bytes<T>()`, overflow-safe `compute_grid_1d()` with `maxGridSize[0]` checks, checked `download_output` shape multiplication, explicit `cudaStreamSynchronize()` before reusing pinned staging buffers, verified with `compute-sanitizer` (`memcheck --leak-check full`, `racecheck`, `initcheck`, `synccheck`).
