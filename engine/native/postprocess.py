"""Typed Python wrappers for Phase 11.3 batched softmax, Top-K & fused postprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from engine.native.availability import load_native_module
from engine.native.preprocess import _translate_native_error
from engine.runtime.exceptions import EngineError, EngineErrorCode

SoftmaxVariantName = Literal["multi_stage", "shared_mem", "warp_shuffle", "fused_online"]


@dataclass(frozen=True)
class PostprocessTimings:
    batch: int
    classes: int
    k: int
    block_size: int
    h2d_ms: float
    kernel_ms: float
    d2h_ms: float
    total_ms: float
    host_output_bytes: int
    intermediate_bytes: int
    kernel_launches: int
    output_generation: int
    variant: str


def _validate_2d_f32(x: np.ndarray[Any, Any]) -> None:
    if x.ndim != 2:
        raise EngineError(
            EngineErrorCode.INVALID_SHAPE,
            f"Expected 2D [B, C] float32 logits, got {x.shape}.",
        )
    if x.dtype != np.float32:
        raise EngineError(
            EngineErrorCode.UNSUPPORTED_DTYPE,
            f"Expected float32 logits, got {x.dtype}.",
        )
    if not x.flags.c_contiguous:
        raise EngineError(
            EngineErrorCode.INVALID_INPUT,
            "Expected C-contiguous 2D float32 logits.",
        )


def _require_module() -> Any:
    mod = load_native_module()
    if mod is None or not hasattr(mod, "softmax_cuda"):
        raise EngineError(
            EngineErrorCode.UNSUPPORTED_BACKEND,
            "Optional _infergrid_cuda Phase 11.3 extension is not built.",
        )
    return mod


def _to_timings(raw: dict[str, Any]) -> PostprocessTimings:
    return PostprocessTimings(
        batch=int(raw["batch"]),
        classes=int(raw["classes"]),
        k=int(raw["k"]),
        block_size=int(raw["block_size"]),
        h2d_ms=float(raw["h2d_ms"]),
        kernel_ms=float(raw["kernel_ms"]),
        d2h_ms=float(raw["d2h_ms"]),
        total_ms=float(raw["total_ms"]),
        host_output_bytes=int(raw["host_output_bytes"]),
        intermediate_bytes=int(raw["intermediate_bytes"]),
        kernel_launches=int(raw["kernel_launches"]),
        output_generation=int(raw["output_generation"]),
        variant=str(raw["variant"]),
    )


def softmax_cpu_f64(x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    _validate_2d_f32(x)
    return np.asarray(_require_module().softmax_cpu_f64(x), dtype=np.float32)


def softmax_cuda(
    x: np.ndarray[Any, Any],
    *,
    variant: SoftmaxVariantName = "fused_online",
    block_size: int = 256,
    device_index: int = 0,
) -> tuple[np.ndarray[Any, Any], PostprocessTimings]:
    _validate_2d_f32(x)
    mod = _require_module()
    try:
        out, raw = mod.softmax_cuda(x, variant, block_size, device_index)
    except (ValueError, TypeError, RuntimeError) as exc:
        raise _translate_native_error(exc) from exc
    return np.asarray(out, dtype=np.float32), _to_timings(raw)


def softmax_benchmark_resident(
    x: np.ndarray[Any, Any],
    *,
    variant: SoftmaxVariantName = "fused_online",
    block_size: int = 256,
    warmup: int = 10,
    repeats: int = 30,
    device_index: int = 0,
) -> PostprocessTimings:
    _validate_2d_f32(x)
    mod = _require_module()
    try:
        raw = mod.softmax_benchmark_resident(x, variant, block_size, warmup, repeats, device_index)
    except (ValueError, TypeError, RuntimeError) as exc:
        raise _translate_native_error(exc) from exc
    return _to_timings(raw)


def topk_cpu_ref(
    x: np.ndarray[Any, Any], k: int
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    _validate_2d_f32(x)
    try:
        vals, idx = _require_module().topk_cpu_ref(x, int(k))
    except (ValueError, TypeError, RuntimeError) as exc:
        raise _translate_native_error(exc) from exc
    return np.asarray(vals, dtype=np.float32), np.asarray(idx, dtype=np.int64)


def topk_cuda(
    x: np.ndarray[Any, Any],
    k: int,
    *,
    block_size: int = 256,
    device_index: int = 0,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], PostprocessTimings]:
    _validate_2d_f32(x)
    try:
        vals, idx, raw = _require_module().topk_cuda(x, int(k), block_size, device_index)
    except (ValueError, TypeError, RuntimeError) as exc:
        raise _translate_native_error(exc) from exc
    return (
        np.asarray(vals, dtype=np.float32),
        np.asarray(idx, dtype=np.int64),
        _to_timings(raw),
    )


def softmax_topk_separate_cuda(
    x: np.ndarray[Any, Any],
    k: int,
    *,
    block_size: int = 256,
    device_index: int = 0,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], PostprocessTimings]:
    _validate_2d_f32(x)
    try:
        vals, idx, raw = _require_module().softmax_topk_separate_cuda(
            x, int(k), block_size, device_index
        )
    except (ValueError, TypeError, RuntimeError) as exc:
        raise _translate_native_error(exc) from exc
    return (
        np.asarray(vals, dtype=np.float32),
        np.asarray(idx, dtype=np.int64),
        _to_timings(raw),
    )


def softmax_topk_fused_cuda(
    x: np.ndarray[Any, Any],
    k: int,
    *,
    block_size: int = 256,
    device_index: int = 0,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], PostprocessTimings]:
    _validate_2d_f32(x)
    try:
        vals, idx, raw = _require_module().softmax_topk_fused_cuda(
            x, int(k), block_size, device_index
        )
    except (ValueError, TypeError, RuntimeError) as exc:
        raise _translate_native_error(exc) from exc
    return (
        np.asarray(vals, dtype=np.float32),
        np.asarray(idx, dtype=np.int64),
        _to_timings(raw),
    )


def validate_topk_outputs(
    vals: np.ndarray[Any, Any],
    idx: np.ndarray[Any, Any],
    *,
    batch: int,
    k: int,
    classes: int,
    are_probabilities: bool = True,
    fail_closed_nonfinite: bool = True,
    prob_tol: float = 1e-5,
) -> None:
    """Fail-closed contract validator for Top-K postprocessing outputs.

    Enforces shape/dtype invariants, valid unique class indices in [0, classes),
    finite values (when ``fail_closed_nonfinite=True``), and probability bounds
    ``[0, 1]`` (with ``sum(row_probs) <= 1 + prob_tol``) when returning probabilities.
    """
    if vals.shape != (batch, k) or idx.shape != (batch, k):
        raise EngineError(
            EngineErrorCode.INVALID_SHAPE,
            f"Expected Top-K output shapes ({batch}, {k}), got {vals.shape} and {idx.shape}.",
        )
    if vals.dtype != np.float32:
        raise EngineError(
            EngineErrorCode.UNSUPPORTED_DTYPE,
            f"Expected float32 Top-K values, got {vals.dtype}.",
        )
    if idx.dtype != np.int64:
        raise EngineError(
            EngineErrorCode.UNSUPPORTED_DTYPE,
            f"Expected int64 Top-K indices, got {idx.dtype}.",
        )
    if batch == 0 or k == 0:
        return
    if fail_closed_nonfinite and not np.all(np.isfinite(vals)):
        raise EngineError(
            EngineErrorCode.BACKEND_ERROR,
            "Non-finite value (NaN/Inf) detected in Top-K postprocessing output.",
        )
    if np.any(idx < 0) or np.any(idx >= classes):
        raise EngineError(
            EngineErrorCode.BACKEND_ERROR,
            f"Out-of-range class index detected in Top-K output (classes={classes}).",
        )
    for row in range(batch):
        if len(set(idx[row].tolist())) != k:
            raise EngineError(
                EngineErrorCode.BACKEND_ERROR,
                f"Duplicate class index detected in Top-K output row {row}.",
            )
    if are_probabilities and np.all(np.isfinite(vals)):
        if np.any(vals < -prob_tol) or np.any(vals > 1.0 + prob_tol):
            raise EngineError(
                EngineErrorCode.BACKEND_ERROR,
                "Top-K probability outside valid range [0, 1].",
            )
        if np.any(vals.sum(axis=-1) > 1.0 + prob_tol):
            raise EngineError(
                EngineErrorCode.BACKEND_ERROR,
                "Top-K probability row sum exceeds 1.0.",
            )


class PostprocessWorkspace:
    """Reusable GPU-resident postprocessing workspace with mandatory generation ownership."""

    def __init__(
        self,
        max_batch: int,
        max_classes: int,
        *,
        max_k: int = 64,
        device_index: int = 0,
    ) -> None:
        mod = _require_module()
        try:
            self._inner: Any = mod.PostprocessWorkspace(
                int(max_batch), int(max_classes), int(max_k), int(device_index)
            )
        except (ValueError, TypeError, RuntimeError) as exc:
            raise _translate_native_error(exc) from exc

    @property
    def output_generation(self) -> int:
        return int(self._inner.output_generation)

    @property
    def device_index(self) -> int:
        return int(self._inner.device_index)

    def upload_logits(self, logits: np.ndarray[Any, Any]) -> None:
        _validate_2d_f32(logits)
        try:
            self._inner.upload_logits(logits)
        except (ValueError, TypeError, RuntimeError) as exc:
            raise _translate_native_error(exc) from exc

    def copy_logits_from_torch_tensor(self, logits_tensor: Any) -> None:
        """Owner-aware D2D copy from a contiguous FP32 CUDA tensor (syncs current stream)."""
        if not getattr(logits_tensor, "is_cuda", False):
            raise EngineError(EngineErrorCode.UNSUPPORTED_DEVICE, "Logits tensor must be on CUDA.")
        if logits_tensor.ndim != 2:
            raise EngineError(EngineErrorCode.INVALID_SHAPE, "Logits tensor must be 2D [B, C].")
        if str(logits_tensor.dtype) != "torch.float32":
            raise EngineError(EngineErrorCode.UNSUPPORTED_DTYPE, "Logits tensor must be float32.")
        if not logits_tensor.is_contiguous():
            raise EngineError(EngineErrorCode.INVALID_INPUT, "Logits tensor must be contiguous.")
        dev_idx = int(logits_tensor.get_device())
        if dev_idx != self.device_index:
            raise EngineError(EngineErrorCode.UNSUPPORTED_DEVICE, "Logits tensor device mismatch.")
        import torch

        torch.cuda.current_stream(dev_idx).synchronize()
        b, c = int(logits_tensor.shape[0]), int(logits_tensor.shape[1])
        try:
            self._inner.copy_logits_from_device_ptr(int(logits_tensor.data_ptr()), b, c)
        except (ValueError, TypeError, RuntimeError) as exc:
            raise _translate_native_error(exc) from exc

    def run_fused_resident(
        self,
        batch: int,
        classes: int,
        k: int,
        *,
        compute_probs: bool = True,
        block_size: int = 256,
    ) -> PostprocessTimings:
        try:
            raw = self._inner.run_fused_resident(
                int(batch), int(classes), int(k), bool(compute_probs), int(block_size)
            )
        except (ValueError, TypeError, RuntimeError) as exc:
            raise _translate_native_error(exc) from exc
        return _to_timings(raw)

    def run_separate_resident(
        self,
        batch: int,
        classes: int,
        k: int,
        *,
        block_size: int = 256,
    ) -> PostprocessTimings:
        try:
            raw = self._inner.run_separate_resident(
                int(batch), int(classes), int(k), int(block_size)
            )
        except (ValueError, TypeError, RuntimeError) as exc:
            raise _translate_native_error(exc) from exc
        return _to_timings(raw)

    def download_topk(
        self,
        batch: int,
        k: int,
        *,
        expected_generation: int,
    ) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        if expected_generation < 1:
            raise EngineError(
                EngineErrorCode.INVALID_INPUT,
                "expected_generation must be >= 1 to enforce request-level output ownership.",
            )
        try:
            vals, idx = self._inner.download_topk(int(batch), int(k), int(expected_generation))
        except (ValueError, TypeError, RuntimeError) as exc:
            raise _translate_native_error(exc) from exc
        return np.asarray(vals, dtype=np.float32), np.asarray(idx, dtype=np.int64)
