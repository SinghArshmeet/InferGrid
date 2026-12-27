"""Typed Python wrappers for Phase 11.3 FP32 parallel sum & max reductions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from engine.native.availability import load_native_module
from engine.native.preprocess import _translate_native_error
from engine.runtime.exceptions import EngineError, EngineErrorCode

ReduceVariantName = Literal["naive", "shared_tree", "warp_shuffle", "hierarchical"]


@dataclass(frozen=True)
class ReduceTimings:
    n: int
    block_size: int
    grid_size: int
    h2d_ms: float
    kernel_ms: float
    d2h_ms: float
    total_ms: float
    value: float
    variant: str

    @property
    def effective_bandwidth_gbps(self) -> float | None:
        if self.n <= 0 or self.kernel_ms <= 0.0:
            return None
        return float(self.n * 4) / (self.kernel_ms * 1e-3) / 1e9


def _validate_1d_f32(x: np.ndarray[Any, Any]) -> None:
    if x.ndim != 1:
        raise EngineError(
            EngineErrorCode.INVALID_SHAPE,
            f"Expected 1D FP32 array, got shape {x.shape}.",
        )
    if x.dtype != np.float32:
        raise EngineError(
            EngineErrorCode.UNSUPPORTED_DTYPE,
            f"Expected float32 array, got dtype {x.dtype}.",
        )
    if not x.flags.c_contiguous:
        raise EngineError(
            EngineErrorCode.INVALID_INPUT,
            "Expected C-contiguous 1D float32 array.",
        )


def _require_module() -> Any:
    mod = load_native_module()
    if mod is None or not hasattr(mod, "reduce_cuda"):
        raise EngineError(
            EngineErrorCode.UNSUPPORTED_BACKEND,
            "Optional _infergrid_cuda Phase 11.3 extension is not built.",
        )
    return mod


def _to_timings(raw: dict[str, Any]) -> ReduceTimings:
    return ReduceTimings(
        n=int(raw["n"]),
        block_size=int(raw["block_size"]),
        grid_size=int(raw["grid_size"]),
        h2d_ms=float(raw["h2d_ms"]),
        kernel_ms=float(raw["kernel_ms"]),
        d2h_ms=float(raw["d2h_ms"]),
        total_ms=float(raw["total_ms"]),
        value=float(raw["value"]),
        variant=str(raw["variant"]),
    )


def reduce_sum_cpu_f64(x: np.ndarray[Any, Any]) -> float:
    _validate_1d_f32(x)
    return float(_require_module().reduce_sum_cpu_f64(x))


def reduce_max_cpu_f64(x: np.ndarray[Any, Any]) -> float:
    _validate_1d_f32(x)
    return float(_require_module().reduce_max_cpu_f64(x))


def reduce_cuda(
    x: np.ndarray[Any, Any],
    *,
    is_max: bool = False,
    variant: ReduceVariantName = "hierarchical",
    block_size: int = 256,
    device_index: int = 0,
) -> ReduceTimings:
    _validate_1d_f32(x)
    mod = _require_module()
    try:
        raw = mod.reduce_cuda(x, is_max, variant, block_size, device_index)
    except (ValueError, TypeError, RuntimeError) as exc:
        raise _translate_native_error(exc) from exc
    return _to_timings(raw)


def reduce_benchmark_resident(
    x: np.ndarray[Any, Any],
    *,
    is_max: bool = False,
    variant: ReduceVariantName = "hierarchical",
    block_size: int = 256,
    warmup: int = 10,
    repeats: int = 30,
    device_index: int = 0,
) -> ReduceTimings:
    _validate_1d_f32(x)
    mod = _require_module()
    try:
        raw = mod.reduce_benchmark_resident(
            x, is_max, variant, block_size, warmup, repeats, device_index
        )
    except (ValueError, TypeError, RuntimeError) as exc:
        raise _translate_native_error(exc) from exc
    return _to_timings(raw)
