"""Typed Python wrappers for Phase 11.1 FP32 vector addition (CPU & custom CUDA).

Maintains strict separation from PyTorch/cuBLAS inside the custom CUDA path and
fails with structured ``EngineError`` when the optional extension or CUDA device
is unavailable (zero silent fallback).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from engine.native.availability import load_native_module
from engine.runtime.exceptions import EngineError, EngineErrorCode


@dataclass(frozen=True)
class VectorAddTimings:
    """Structured per-stage timing breakdown (milliseconds) for vector addition."""

    n: int
    block_size: int
    grid_size: int
    alloc_ms: float
    h2d_ms: float
    kernel_ms: float
    d2h_ms: float
    free_ms: float
    total_ms: float
    python_total_ms: float

    @property
    def effective_bandwidth_gbps(self) -> float | None:
        """Decimal GB/s (10^9 B/s) for 3 * N * 4 bytes of useful FP32 traffic."""
        if self.n <= 0 or self.kernel_ms <= 0.0:
            return None
        bytes_transferred = 3.0 * float(self.n) * 4.0
        return bytes_transferred / (self.kernel_ms * 1e-3) / 1e9

    @property
    def effective_bandwidth_gibps(self) -> float | None:
        """Binary GiB/s (2^30 B/s) for 3 * N * 4 bytes of useful FP32 traffic."""
        if self.n <= 0 or self.kernel_ms <= 0.0:
            return None
        bytes_transferred = 3.0 * float(self.n) * 4.0
        return bytes_transferred / (self.kernel_ms * 1e-3) / float(1024**3)


def _validate_inputs(a: np.ndarray[Any, Any], b: np.ndarray[Any, Any]) -> None:
    if a.ndim != 1 or b.ndim != 1:
        raise EngineError(
            EngineErrorCode.INVALID_SHAPE,
            f"vector_add expects 1D arrays, got ndim={a.ndim} and ndim={b.ndim}.",
        )
    if a.dtype != np.float32 or b.dtype != np.float32:
        raise EngineError(
            EngineErrorCode.UNSUPPORTED_DTYPE,
            f"vector_add expects float32 arrays, got {a.dtype} and {b.dtype}.",
        )
    if not a.flags.c_contiguous or not b.flags.c_contiguous:
        raise EngineError(
            EngineErrorCode.INVALID_INPUT,
            "vector_add expects C-contiguous float32 arrays.",
        )
    if a.size != b.size:
        raise EngineError(
            EngineErrorCode.INVALID_SHAPE,
            f"vector_add input length mismatch: {a.size} != {b.size}.",
        )


def _require_native_module() -> Any:
    mod = load_native_module()
    if mod is None:
        raise EngineError(
            EngineErrorCode.UNSUPPORTED_BACKEND,
            "Optional native CUDA extension (_infergrid_cuda) is not built or importable.",
        )
    return mod


def _to_timings(raw: dict[str, Any], python_total_ms: float) -> VectorAddTimings:
    return VectorAddTimings(
        n=int(raw["n"]),
        block_size=int(raw["block_size"]),
        grid_size=int(raw["grid_size"]),
        alloc_ms=float(raw["alloc_ms"]),
        h2d_ms=float(raw["h2d_ms"]),
        kernel_ms=float(raw["kernel_ms"]),
        d2h_ms=float(raw["d2h_ms"]),
        free_ms=float(raw["free_ms"]),
        total_ms=float(raw["total_ms"]),
        python_total_ms=float(python_total_ms),
    )


def vector_add_numpy(
    a: np.ndarray[Any, Any],
    b: np.ndarray[Any, Any],
) -> tuple[np.ndarray[Any, Any], float]:
    """NumPy FP32 reference implementation returning ``(result, elapsed_ms)``."""
    _validate_inputs(a, b)
    t0 = time.perf_counter()
    out = np.add(a, b, dtype=np.float32)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out, elapsed_ms


def vector_add_cpu(
    a: np.ndarray[Any, Any],
    b: np.ndarray[Any, Any],
) -> tuple[np.ndarray[Any, Any], float]:
    """Native C++17 CPU implementation returning ``(result, elapsed_ms)``."""
    _validate_inputs(a, b)
    mod = _require_native_module()
    try:
        out, elapsed_ms = mod.vector_add_cpu(a, b)
    except (ValueError, TypeError) as exc:
        raise EngineError(EngineErrorCode.INVALID_INPUT, str(exc)) from exc
    return np.asarray(out, dtype=np.float32), float(elapsed_ms)


def vector_add_cuda(
    a: np.ndarray[Any, Any],
    b: np.ndarray[Any, Any],
    *,
    block_size: int = 256,
    device_index: int = 0,
) -> tuple[np.ndarray[Any, Any], VectorAddTimings]:
    """One-shot custom CUDA implementation (alloc -> H2D -> kernel -> D2H -> free)."""
    _validate_inputs(a, b)
    mod = _require_native_module()
    t0 = time.perf_counter()
    try:
        out, raw_timings = mod.vector_add_cuda(a, b, block_size, device_index)
    except (ValueError, TypeError) as exc:
        raise EngineError(EngineErrorCode.INVALID_INPUT, str(exc)) from exc
    except RuntimeError as exc:
        msg = str(exc)
        code = (
            EngineErrorCode.UNSUPPORTED_DEVICE
            if "No CUDA-capable" in msg or "insufficient driver" in msg.lower()
            else EngineErrorCode.BACKEND_ERROR
        )
        raise EngineError(code, msg) from exc
    py_total_ms = (time.perf_counter() - t0) * 1000.0
    return np.asarray(out, dtype=np.float32), _to_timings(raw_timings, py_total_ms)


class VectorAddWorkspace:
    """Reusable CUDA buffer workspace separating kernel/transfer time from allocation."""

    def __init__(self, max_elements: int, *, device_index: int = 0) -> None:
        if max_elements < 0:
            raise EngineError(
                EngineErrorCode.INVALID_INPUT,
                f"max_elements must be >= 0, got {max_elements}.",
            )
        mod = _require_native_module()
        try:
            self._inner: Any = mod.VectorAddWorkspace(max_elements, device_index)
        except RuntimeError as exc:
            raise EngineError(EngineErrorCode.UNSUPPORTED_DEVICE, str(exc)) from exc

    @property
    def capacity(self) -> int:
        return int(self._inner.capacity)

    @property
    def device_index(self) -> int:
        return int(self._inner.device_index)

    def run_from_host(
        self,
        a: np.ndarray[Any, Any],
        b: np.ndarray[Any, Any],
        *,
        block_size: int = 256,
    ) -> tuple[np.ndarray[Any, Any], VectorAddTimings]:
        _validate_inputs(a, b)
        t0 = time.perf_counter()
        try:
            out, raw_timings = self._inner.run_from_host(a, b, block_size)
        except (ValueError, TypeError) as exc:
            raise EngineError(EngineErrorCode.INVALID_INPUT, str(exc)) from exc
        except RuntimeError as exc:
            raise EngineError(EngineErrorCode.BACKEND_ERROR, str(exc)) from exc
        py_total_ms = (time.perf_counter() - t0) * 1000.0
        return np.asarray(out, dtype=np.float32), _to_timings(raw_timings, py_total_ms)

    def upload_inputs(self, a: np.ndarray[Any, Any], b: np.ndarray[Any, Any]) -> None:
        _validate_inputs(a, b)
        try:
            self._inner.upload_inputs(a, b)
        except (ValueError, TypeError) as exc:
            raise EngineError(EngineErrorCode.INVALID_INPUT, str(exc)) from exc

    def run_kernel_only(self, n: int, *, block_size: int = 256) -> VectorAddTimings:
        t0 = time.perf_counter()
        try:
            raw_timings = self._inner.run_kernel_only(n, block_size)
        except (ValueError, TypeError) as exc:
            raise EngineError(EngineErrorCode.INVALID_INPUT, str(exc)) from exc
        except RuntimeError as exc:
            raise EngineError(EngineErrorCode.BACKEND_ERROR, str(exc)) from exc
        py_total_ms = (time.perf_counter() - t0) * 1000.0
        return _to_timings(raw_timings, py_total_ms)

    def download_output(self, n: int) -> np.ndarray[Any, Any]:
        try:
            out = self._inner.download_output(n)
        except (ValueError, TypeError) as exc:
            raise EngineError(EngineErrorCode.INVALID_INPUT, str(exc)) from exc
        return np.asarray(out, dtype=np.float32)
