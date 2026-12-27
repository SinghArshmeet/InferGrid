"""Typed Python wrappers for Phase 11.2 RGB UINT8 NHWC -> FP32 NCHW preprocessing.

Experimental and isolated: never initializes CUDA inside FastAPI and never
modifies production inference routing. Fails cleanly with structured
``EngineError`` when the optional ``_infergrid_cuda`` extension or CUDA device
is unavailable.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from engine.native.availability import load_native_module
from engine.runtime.exceptions import EngineError, EngineErrorCode

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class PreprocessTimings:
    """Per-stage timing breakdown (milliseconds) for image preprocessing."""

    batch: int
    height: int
    width: int
    block_size: int
    grid_size: int
    alloc_ms: float
    stage_ms: float
    h2d_ms: float
    kernel_ms: float
    d2h_ms: float
    free_ms: float
    total_ms: float
    python_total_ms: float
    output_generation: int = 0

    @property
    def fused_useful_bytes(self) -> int:
        """Minimum useful global memory traffic for fused uint8->fp32: 1B read + 4B write."""
        return self.batch * self.height * self.width * 3 * 5

    @property
    def effective_bandwidth_gbps(self) -> float | None:
        """Decimal GB/s (10^9 B/s) for fused minimum global traffic over kernel_ms."""
        if self.fused_useful_bytes <= 0 or self.kernel_ms <= 0.0:
            return None
        return float(self.fused_useful_bytes) / (self.kernel_ms * 1e-3) / 1e9

    @property
    def effective_bandwidth_gibps(self) -> float | None:
        """Binary GiB/s (2^30 B/s) for fused minimum global traffic over kernel_ms."""
        if self.fused_useful_bytes <= 0 or self.kernel_ms <= 0.0:
            return None
        return float(self.fused_useful_bytes) / (self.kernel_ms * 1e-3) / float(1024**3)


def _validate_params(
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
) -> tuple[list[float], list[float]]:
    if len(mean) != 3 or len(std) != 3:
        raise EngineError(
            EngineErrorCode.INVALID_INPUT,
            f"mean and std must each have length 3, got {len(mean)} and {len(std)}.",
        )
    for m, s in zip(mean, std, strict=True):
        if not (math.isfinite(m) and math.isfinite(s)):
            raise EngineError(
                EngineErrorCode.INVALID_INPUT,
                "Preprocessing mean and std values must be finite.",
            )
        if s <= 0.0:
            raise EngineError(
                EngineErrorCode.INVALID_INPUT,
                f"Preprocessing std values must be > 0, got {s}.",
            )
    return [float(x) for x in mean], [float(x) for x in std]


def _validate_nhwc_u8(images: np.ndarray[Any, Any]) -> None:
    if images.ndim != 4 or images.shape[3] != 3:
        raise EngineError(
            EngineErrorCode.INVALID_SHAPE,
            f"Expected 4D NHWC RGB array [B, H, W, 3], got shape {images.shape}.",
        )
    if images.dtype != np.uint8:
        raise EngineError(
            EngineErrorCode.UNSUPPORTED_DTYPE,
            f"Expected uint8 NHWC array, got dtype {images.dtype}.",
        )
    if not images.flags.c_contiguous:
        raise EngineError(
            EngineErrorCode.INVALID_INPUT,
            "Expected C-contiguous uint8 NHWC array.",
        )


def _validate_nchw_f32(images: np.ndarray[Any, Any]) -> None:
    if images.ndim != 4 or images.shape[1] != 3:
        raise EngineError(
            EngineErrorCode.INVALID_SHAPE,
            f"Expected 4D NCHW RGB array [B, 3, H, W], got shape {images.shape}.",
        )
    if images.dtype != np.float32:
        raise EngineError(
            EngineErrorCode.UNSUPPORTED_DTYPE,
            f"Expected float32 NCHW array, got dtype {images.dtype}.",
        )
    if not images.flags.c_contiguous:
        raise EngineError(
            EngineErrorCode.INVALID_INPUT,
            "Expected C-contiguous float32 NCHW array.",
        )


def _require_module() -> Any:
    mod = load_native_module()
    if mod is None or not hasattr(mod, "preprocess_fused_cuda"):
        raise EngineError(
            EngineErrorCode.UNSUPPORTED_BACKEND,
            "Optional _infergrid_cuda preprocessing extension is not built.",
        )
    return mod


def _to_timings(raw: dict[str, Any], py_total_ms: float) -> PreprocessTimings:
    return PreprocessTimings(
        batch=int(raw["batch"]),
        height=int(raw["height"]),
        width=int(raw["width"]),
        block_size=int(raw["block_size"]),
        grid_size=int(raw["grid_size"]),
        alloc_ms=float(raw["alloc_ms"]),
        stage_ms=float(raw["stage_ms"]),
        h2d_ms=float(raw["h2d_ms"]),
        kernel_ms=float(raw["kernel_ms"]),
        d2h_ms=float(raw["d2h_ms"]),
        free_ms=float(raw["free_ms"]),
        total_ms=float(raw["total_ms"]),
        python_total_ms=float(py_total_ms),
        output_generation=int(raw.get("output_generation", 0)),
    )


def _translate_native_error(exc: BaseException) -> EngineError:
    if isinstance(exc, (ValueError, TypeError)):
        return EngineError(EngineErrorCode.INVALID_INPUT, str(exc))
    msg = str(exc)
    if "No CUDA-capable" in msg or "insufficient driver" in msg.lower():
        return EngineError(EngineErrorCode.UNSUPPORTED_DEVICE, msg)
    return EngineError(EngineErrorCode.BACKEND_ERROR, msg)


def preprocess_numpy_ref(
    images: np.ndarray[Any, Any],
    *,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> tuple[np.ndarray[Any, Any], float]:
    """Vectorized NumPy FP32 reference: UINT8 NHWC -> FP32 NCHW normalized."""
    _validate_nhwc_u8(images)
    m_list, s_list = _validate_params(mean, std)
    t0 = time.perf_counter()
    m_arr = np.asarray(m_list, dtype=np.float32).reshape(1, 3, 1, 1)
    s_arr = np.asarray(s_list, dtype=np.float32).reshape(1, 3, 1, 1)
    f32 = images.astype(np.float32) / np.float32(255.0)
    nchw = np.ascontiguousarray(f32.transpose(0, 3, 1, 2))
    out = (nchw - m_arr) / s_arr
    ms = (time.perf_counter() - t0) * 1000.0
    return out, ms


def preprocess_cpp_ref(
    images: np.ndarray[Any, Any],
    *,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> tuple[np.ndarray[Any, Any], float]:
    """Native C++17 CPU reference: UINT8 NHWC -> FP32 NCHW normalized."""
    _validate_nhwc_u8(images)
    m_list, s_list = _validate_params(mean, std)
    mod = _require_module()
    try:
        out, ms = mod.preprocess_cpu_ref(images, m_list, s_list)
    except (ValueError, TypeError, RuntimeError) as exc:
        raise _translate_native_error(exc) from exc
    return np.asarray(out, dtype=np.float32), float(ms)


def uint8_to_fp32_cuda(
    data: np.ndarray[Any, Any],
    *,
    block_size: int = 256,
    device_index: int = 0,
) -> tuple[np.ndarray[Any, Any], PreprocessTimings]:
    if data.dtype != np.uint8:
        raise EngineError(EngineErrorCode.UNSUPPORTED_DTYPE, f"Expected uint8, got {data.dtype}.")
    if not data.flags.c_contiguous:
        raise EngineError(EngineErrorCode.INVALID_INPUT, "Expected C-contiguous uint8 array.")
    mod = _require_module()
    t0 = time.perf_counter()
    try:
        out, raw = mod.uint8_to_fp32_cuda(data, block_size, device_index)
    except (ValueError, TypeError, RuntimeError) as exc:
        raise _translate_native_error(exc) from exc
    return np.asarray(out, dtype=np.float32), _to_timings(raw, (time.perf_counter() - t0) * 1000.0)


def hwc_to_chw_cuda(
    images: np.ndarray[Any, Any],
    *,
    block_size: int = 256,
    device_index: int = 0,
) -> tuple[np.ndarray[Any, Any], PreprocessTimings]:
    if images.ndim != 4 or images.shape[3] != 3:
        raise EngineError(
            EngineErrorCode.INVALID_SHAPE,
            f"Expected 4D NHWC float32 [B, H, W, 3], got {images.shape}.",
        )
    if images.dtype != np.float32:
        raise EngineError(
            EngineErrorCode.UNSUPPORTED_DTYPE, f"Expected float32, got {images.dtype}."
        )
    if not images.flags.c_contiguous:
        raise EngineError(EngineErrorCode.INVALID_INPUT, "Expected C-contiguous float32 array.")
    mod = _require_module()
    t0 = time.perf_counter()
    try:
        out, raw = mod.hwc_to_chw_cuda(images, block_size, device_index)
    except (ValueError, TypeError, RuntimeError) as exc:
        raise _translate_native_error(exc) from exc
    return np.asarray(out, dtype=np.float32), _to_timings(raw, (time.perf_counter() - t0) * 1000.0)


def normalize_nchw_cuda(
    images: np.ndarray[Any, Any],
    *,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
    block_size: int = 256,
    device_index: int = 0,
) -> tuple[np.ndarray[Any, Any], PreprocessTimings]:
    _validate_nchw_f32(images)
    m_list, s_list = _validate_params(mean, std)
    mod = _require_module()
    t0 = time.perf_counter()
    try:
        out, raw = mod.normalize_nchw_cuda(images, m_list, s_list, block_size, device_index)
    except (ValueError, TypeError, RuntimeError) as exc:
        raise _translate_native_error(exc) from exc
    return np.asarray(out, dtype=np.float32), _to_timings(raw, (time.perf_counter() - t0) * 1000.0)


def preprocess_separate_cuda(
    images: np.ndarray[Any, Any],
    *,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
    block_size: int = 256,
    device_index: int = 0,
) -> tuple[np.ndarray[Any, Any], PreprocessTimings]:
    _validate_nhwc_u8(images)
    m_list, s_list = _validate_params(mean, std)
    mod = _require_module()
    t0 = time.perf_counter()
    try:
        out, raw = mod.preprocess_separate_cuda(images, m_list, s_list, block_size, device_index)
    except (ValueError, TypeError, RuntimeError) as exc:
        raise _translate_native_error(exc) from exc
    return np.asarray(out, dtype=np.float32), _to_timings(raw, (time.perf_counter() - t0) * 1000.0)


def preprocess_fused_cuda(
    images: np.ndarray[Any, Any],
    *,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
    block_size: int = 256,
    device_index: int = 0,
) -> tuple[np.ndarray[Any, Any], PreprocessTimings]:
    _validate_nhwc_u8(images)
    m_list, s_list = _validate_params(mean, std)
    mod = _require_module()
    t0 = time.perf_counter()
    try:
        out, raw = mod.preprocess_fused_cuda(images, m_list, s_list, block_size, device_index)
    except (ValueError, TypeError, RuntimeError) as exc:
        raise _translate_native_error(exc) from exc
    return np.asarray(out, dtype=np.float32), _to_timings(raw, (time.perf_counter() - t0) * 1000.0)


class PreprocessWorkspace:
    """Reusable CUDA preprocessing workspace with optional pinned host staging."""

    def __init__(
        self,
        max_elements: int,
        *,
        device_index: int = 0,
        allocate_pinned_host: bool = True,
    ) -> None:
        if max_elements < 0:
            raise EngineError(
                EngineErrorCode.INVALID_INPUT,
                f"max_elements must be >= 0, got {max_elements}.",
            )
        mod = _require_module()
        try:
            self._inner: Any = mod.PreprocessWorkspace(
                max_elements, device_index, allocate_pinned_host
            )
        except (ValueError, TypeError, RuntimeError) as exc:
            raise _translate_native_error(exc) from exc

    @property
    def capacity_elements(self) -> int:
        return int(self._inner.capacity_elements)

    @property
    def device_index(self) -> int:
        return int(self._inner.device_index)

    @property
    def has_pinned_host(self) -> bool:
        return bool(self._inner.has_pinned_host)

    @property
    def output_generation(self) -> int:
        return int(self._inner.output_generation)

    def run_separate(
        self,
        images: np.ndarray[Any, Any],
        *,
        mean: tuple[float, float, float] = IMAGENET_MEAN,
        std: tuple[float, float, float] = IMAGENET_STD,
        block_size: int = 256,
        use_pinned_staging: bool = False,
        sync_transfers: bool = False,
        copy_to_host: bool = True,
    ) -> tuple[np.ndarray[Any, Any], PreprocessTimings]:
        _validate_nhwc_u8(images)
        m_list, s_list = _validate_params(mean, std)
        t0 = time.perf_counter()
        try:
            out, raw = self._inner.run_separate(
                images,
                m_list,
                s_list,
                block_size,
                use_pinned_staging,
                sync_transfers,
                copy_to_host,
            )
        except (ValueError, TypeError, RuntimeError) as exc:
            raise _translate_native_error(exc) from exc
        return np.asarray(out, dtype=np.float32), _to_timings(
            raw, (time.perf_counter() - t0) * 1000.0
        )

    def run_fused(
        self,
        images: np.ndarray[Any, Any],
        *,
        mean: tuple[float, float, float] = IMAGENET_MEAN,
        std: tuple[float, float, float] = IMAGENET_STD,
        block_size: int = 256,
        use_pinned_staging: bool = False,
        sync_transfers: bool = False,
        copy_to_host: bool = True,
    ) -> tuple[np.ndarray[Any, Any], PreprocessTimings]:
        _validate_nhwc_u8(images)
        m_list, s_list = _validate_params(mean, std)
        t0 = time.perf_counter()
        try:
            out, raw = self._inner.run_fused(
                images,
                m_list,
                s_list,
                block_size,
                use_pinned_staging,
                sync_transfers,
                copy_to_host,
            )
        except (ValueError, TypeError, RuntimeError) as exc:
            raise _translate_native_error(exc) from exc
        return np.asarray(out, dtype=np.float32), _to_timings(
            raw, (time.perf_counter() - t0) * 1000.0
        )

    def upload_uint8(self, images: np.ndarray[Any, Any]) -> None:
        _validate_nhwc_u8(images)
        try:
            self._inner.upload_uint8(images)
        except (ValueError, TypeError, RuntimeError) as exc:
            raise _translate_native_error(exc) from exc

    def run_separate_resident(
        self,
        batch: int,
        height: int,
        width: int,
        *,
        mean: tuple[float, float, float] = IMAGENET_MEAN,
        std: tuple[float, float, float] = IMAGENET_STD,
        block_size: int = 256,
    ) -> PreprocessTimings:
        m_list, s_list = _validate_params(mean, std)
        t0 = time.perf_counter()
        try:
            raw = self._inner.run_separate_resident(
                batch, height, width, m_list, s_list, block_size
            )
        except (ValueError, TypeError, RuntimeError) as exc:
            raise _translate_native_error(exc) from exc
        return _to_timings(raw, (time.perf_counter() - t0) * 1000.0)

    def run_fused_resident(
        self,
        batch: int,
        height: int,
        width: int,
        *,
        mean: tuple[float, float, float] = IMAGENET_MEAN,
        std: tuple[float, float, float] = IMAGENET_STD,
        block_size: int = 256,
    ) -> PreprocessTimings:
        m_list, s_list = _validate_params(mean, std)
        t0 = time.perf_counter()
        try:
            raw = self._inner.run_fused_resident(batch, height, width, m_list, s_list, block_size)
        except (ValueError, TypeError, RuntimeError) as exc:
            raise _translate_native_error(exc) from exc
        return _to_timings(raw, (time.perf_counter() - t0) * 1000.0)

    def download_output(
        self,
        batch: int,
        height: int,
        width: int,
        *,
        expected_generation: int,
    ) -> np.ndarray[Any, Any]:
        """Download FP32 NCHW output bound strictly to ``expected_generation >= 1``."""
        if expected_generation < 1:
            raise EngineError(
                EngineErrorCode.INVALID_INPUT,
                "expected_generation must be >= 1 to enforce request-level output ownership.",
            )
        try:
            out = self._inner.download_output(batch, height, width, expected_generation)
        except (ValueError, TypeError, RuntimeError) as exc:
            raise _translate_native_error(exc) from exc
        return np.asarray(out, dtype=np.float32)

    def copy_output_to_device_ptr(
        self,
        dst_device_ptr: int,
        count: int,
        *,
        expected_generation: int,
    ) -> None:
        """Low-level expert API copying into a validated CUDA device-memory pointer.

        Caller MUST guarantee ``dst_device_ptr`` remains alive and holds at least
        ``count * 4`` writable bytes on ``self.device_index``. Requires
        ``expected_generation >= 1`` to prevent cross-request silent overwrite reads.
        Prefer ``copy_output_to_torch_tensor()`` or ``run_fused_to_torch_tensor()``.
        """
        if expected_generation < 1:
            raise EngineError(
                EngineErrorCode.INVALID_INPUT,
                "expected_generation must be >= 1 to enforce request-level output ownership.",
            )
        try:
            self._inner.copy_output_to_device_ptr(dst_device_ptr, count, expected_generation)
        except (ValueError, TypeError, RuntimeError) as exc:
            raise _translate_native_error(exc) from exc

    def copy_output_to_torch_tensor(
        self,
        dst_tensor: Any,
        *,
        batch: int,
        height: int,
        width: int,
        expected_generation: int,
    ) -> None:
        """Owner-aware, bounds-checked D2D copy straight into a PyTorch CUDA tensor.

        Validates CUDA storage, matching device index, float32 dtype, C-contiguity,
        exact ``(batch, 3, height, width)`` shape, mandatory generation ownership
        (``expected_generation >= 1``), and synchronizes PyTorch's current CUDA
        stream before copying on the workspace stream while retaining ``dst_tensor``
        alive across the copy.
        """
        if expected_generation < 1:
            raise EngineError(
                EngineErrorCode.INVALID_INPUT,
                "expected_generation must be >= 1 to enforce request-level output ownership.",
            )
        expected_shape = (int(batch), 3, int(height), int(width))
        if not getattr(dst_tensor, "is_cuda", False):
            raise EngineError(
                EngineErrorCode.UNSUPPORTED_DEVICE,
                "Destination tensor must reside on a CUDA device.",
            )
        if tuple(dst_tensor.shape) != expected_shape:
            raise EngineError(
                EngineErrorCode.INVALID_SHAPE,
                f"Destination tensor shape {tuple(dst_tensor.shape)} != expected {expected_shape}.",
            )
        if str(dst_tensor.dtype) != "torch.float32":
            raise EngineError(
                EngineErrorCode.UNSUPPORTED_DTYPE,
                f"Destination tensor must be float32, got {dst_tensor.dtype}.",
            )
        if not dst_tensor.is_contiguous():
            raise EngineError(
                EngineErrorCode.INVALID_INPUT,
                "Destination tensor must be C-contiguous.",
            )
        dst_dev_idx = int(dst_tensor.get_device())
        if dst_dev_idx != self.device_index:
            raise EngineError(
                EngineErrorCode.UNSUPPORTED_DEVICE,
                f"Destination tensor device {dst_dev_idx} != workspace device {self.device_index}.",
            )
        # Ensure prior pending writes/reads to dst_tensor on PyTorch's current
        # stream (including non-default streams) complete before our D2D copy.
        import torch

        torch.cuda.current_stream(dst_dev_idx).synchronize()
        count = int(batch) * 3 * int(height) * int(width)
        self.copy_output_to_device_ptr(
            int(dst_tensor.data_ptr()),
            count,
            expected_generation=expected_generation,
        )

    def run_fused_to_torch_tensor(
        self,
        images: np.ndarray[Any, Any],
        dst_tensor: Any,
        *,
        mean: tuple[float, float, float] = IMAGENET_MEAN,
        std: tuple[float, float, float] = IMAGENET_STD,
        block_size: int = 256,
        use_pinned_staging: bool = True,
        sync_transfers: bool = False,
    ) -> PreprocessTimings:
        """Run fused preprocessing and copy into ``dst_tensor`` using its captured generation."""
        _, timings = self.run_fused(
            images,
            mean=mean,
            std=std,
            block_size=block_size,
            use_pinned_staging=use_pinned_staging,
            sync_transfers=sync_transfers,
            copy_to_host=False,
        )
        b, h, w = int(images.shape[0]), int(images.shape[1]), int(images.shape[2])
        self.copy_output_to_torch_tensor(
            dst_tensor,
            batch=b,
            height=h,
            width=w,
            expected_generation=timings.output_generation,
        )
        return timings
