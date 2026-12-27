"""Optional native C++17 / CUDA extension wrappers (Phase 11.1)."""

from engine.native.availability import (
    NativeExtensionStatus,
    get_native_extension_status,
    load_native_module,
)
from engine.native.vector_add import (
    VectorAddTimings,
    VectorAddWorkspace,
    vector_add_cpu,
    vector_add_cuda,
    vector_add_numpy,
)

__all__ = [
    "NativeExtensionStatus",
    "VectorAddTimings",
    "VectorAddWorkspace",
    "get_native_extension_status",
    "load_native_module",
    "vector_add_cpu",
    "vector_add_cuda",
    "vector_add_numpy",
]
