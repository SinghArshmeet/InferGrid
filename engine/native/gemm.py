"""Typed Python wrappers for Phase 11.3 FP32 GEMM (naive, tiled, reg-blocked, cuBLAS)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from engine.native.availability import load_native_module
from engine.native.preprocess import _translate_native_error
from engine.runtime.exceptions import EngineError, EngineErrorCode

GemmVariantName = Literal["naive", "shared_tiled", "register_blocked", "cublas_pedantic_fp32"]


@dataclass(frozen=True)
class GemmTimings:
    m: int
    n: int
    k: int
    tile_size: int
    h2d_ms: float
    kernel_ms: float
    d2h_ms: float
    total_ms: float
    gflops: float
    variant: str
    math_mode: str

    @property
    def arithmetic_intensity(self) -> float:
        """FLOPs per byte assuming minimum traffic (A + B read, C written)."""
        traffic = (self.m * self.k + self.k * self.n + self.m * self.n) * 4
        if traffic <= 0:
            return 0.0
        return (2.0 * self.m * self.n * self.k) / float(traffic)


def _validate_matrices(a: np.ndarray[Any, Any], b: np.ndarray[Any, Any]) -> None:
    if a.ndim != 2 or b.ndim != 2:
        raise EngineError(
            EngineErrorCode.INVALID_SHAPE,
            f"Expected 2D matrices, got {a.shape} and {b.shape}.",
        )
    if a.dtype != np.float32 or b.dtype != np.float32:
        raise EngineError(
            EngineErrorCode.UNSUPPORTED_DTYPE,
            f"Expected float32 matrices, got {a.dtype} and {b.dtype}.",
        )
    if not (a.flags.c_contiguous and b.flags.c_contiguous):
        raise EngineError(
            EngineErrorCode.INVALID_INPUT,
            "Expected C-contiguous float32 matrices.",
        )
    if a.shape[1] != b.shape[0]:
        raise EngineError(
            EngineErrorCode.INVALID_SHAPE,
            f"GEMM inner dimension mismatch: {a.shape[1]} != {b.shape[0]}.",
        )


def _require_module() -> Any:
    mod = load_native_module()
    if mod is None or not hasattr(mod, "gemm_f32_cuda"):
        raise EngineError(
            EngineErrorCode.UNSUPPORTED_BACKEND,
            "Optional _infergrid_cuda Phase 11.3 extension is not built.",
        )
    return mod


def _to_timings(raw: dict[str, Any]) -> GemmTimings:
    return GemmTimings(
        m=int(raw["m"]),
        n=int(raw["n"]),
        k=int(raw["k"]),
        tile_size=int(raw["tile_size"]),
        h2d_ms=float(raw["h2d_ms"]),
        kernel_ms=float(raw["kernel_ms"]),
        d2h_ms=float(raw["d2h_ms"]),
        total_ms=float(raw["total_ms"]),
        gflops=float(raw["gflops"]),
        variant=str(raw["variant"]),
        math_mode=str(raw["math_mode"]),
    )


def gemm_f32_cuda(
    a: np.ndarray[Any, Any],
    b: np.ndarray[Any, Any],
    *,
    variant: GemmVariantName = "register_blocked",
    tile_size: int = 16,
    device_index: int = 0,
) -> tuple[np.ndarray[Any, Any], GemmTimings]:
    _validate_matrices(a, b)
    mod = _require_module()
    try:
        out, raw = mod.gemm_f32_cuda(a, b, variant, tile_size, device_index)
    except (ValueError, TypeError, RuntimeError) as exc:
        raise _translate_native_error(exc) from exc
    return np.asarray(out, dtype=np.float32), _to_timings(raw)


def gemm_f32_benchmark_resident(
    a: np.ndarray[Any, Any],
    b: np.ndarray[Any, Any],
    *,
    variant: GemmVariantName = "register_blocked",
    tile_size: int = 16,
    warmup: int = 5,
    repeats: int = 10,
    return_output: bool = False,
    device_index: int = 0,
) -> tuple[np.ndarray[Any, Any], GemmTimings]:
    _validate_matrices(a, b)
    mod = _require_module()
    try:
        out, raw = mod.gemm_f32_benchmark_resident(
            a, b, variant, tile_size, warmup, repeats, return_output, device_index
        )
    except (ValueError, TypeError, RuntimeError) as exc:
        raise _translate_native_error(exc) from exc
    return np.asarray(out, dtype=np.float32), _to_timings(raw)
