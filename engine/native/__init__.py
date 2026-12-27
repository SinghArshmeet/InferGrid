"""Optional native C++17 / CUDA extension wrappers (Phase 11.1)."""

from engine.native.availability import (
    NativeExtensionStatus,
    get_native_extension_status,
    load_native_module,
)
from engine.native.preprocess import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    PreprocessTimings,
    PreprocessWorkspace,
    hwc_to_chw_cuda,
    normalize_nchw_cuda,
    preprocess_cpp_ref,
    preprocess_fused_cuda,
    preprocess_numpy_ref,
    preprocess_separate_cuda,
    uint8_to_fp32_cuda,
)
from engine.native.vector_add import (
    VectorAddTimings,
    VectorAddWorkspace,
    vector_add_cpu,
    vector_add_cuda,
    vector_add_numpy,
)

__all__ = [
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "NativeExtensionStatus",
    "PreprocessTimings",
    "PreprocessWorkspace",
    "VectorAddTimings",
    "VectorAddWorkspace",
    "get_native_extension_status",
    "hwc_to_chw_cuda",
    "load_native_module",
    "normalize_nchw_cuda",
    "preprocess_cpp_ref",
    "preprocess_fused_cuda",
    "preprocess_numpy_ref",
    "preprocess_separate_cuda",
    "uint8_to_fp32_cuda",
    "vector_add_cpu",
    "vector_add_cuda",
    "vector_add_numpy",
]
