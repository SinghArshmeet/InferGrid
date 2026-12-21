"""Input and output tensor validation (pure Python, zero GPU allocation on reject)."""

from __future__ import annotations

import math
import struct

from engine.contracts.configuration import ModelSpec, TensorDType, TensorSpec
from engine.contracts.requests import TensorPayload
from engine.runtime.exceptions import EngineError, EngineErrorCode


def _shapes_compatible(
    spec_shape: tuple[int, ...],
    actual_shape: tuple[int, ...],
    min_batch: int,
    max_batch: int,
) -> tuple[bool, str]:
    if len(actual_shape) != len(spec_shape):
        return (
            False,
            f"Rank mismatch: expected {len(spec_shape)}D shape matching {spec_shape}, "
            f"got {actual_shape}.",
        )
    for idx, (exp, got) in enumerate(zip(spec_shape, actual_shape, strict=True)):
        if got <= 0:
            return False, f"Non-positive dimension {got} at axis {idx}."
        if exp == -1:
            if idx == 0 and not (min_batch <= got <= max_batch):
                return (
                    False,
                    f"Batch size {got} outside allowed range [{min_batch}, {max_batch}].",
                )
        elif exp != got:
            return (
                False,
                f"Dimension mismatch at axis {idx}: expected {exp}, got {got}.",
            )
    return True, ""


def _check_finite_bytes(payload: TensorPayload) -> None:
    """Scan raw IEEE-754 bytes for NaN or Inf before dispatching to GPU."""
    # Fast path using NumPy when installed; pure-Python struct fallback for CPU CI.
    try:
        import numpy as np

        np_dtype = np.float32 if payload.dtype is TensorDType.FLOAT32 else np.float16
        arr = np.frombuffer(payload.data, dtype=np_dtype)
        if not bool(np.isfinite(arr).all()):
            raise EngineError(
                EngineErrorCode.INVALID_INPUT,
                f"Input tensor '{payload.name}' contains NaN or Inf values.",
            )
        return
    except ImportError:
        pass

    fmt = f"<{payload.element_count}{payload.dtype.struct_format}"
    for val in struct.unpack(fmt, payload.data):
        if not math.isfinite(val):
            raise EngineError(
                EngineErrorCode.INVALID_INPUT,
                f"Input tensor '{payload.name}' contains NaN or Inf values.",
            )


def validate_input_payload(spec: ModelSpec, payload: TensorPayload) -> None:
    """Validate payload size, dtype, shape, batch bounds, and finiteness."""
    if payload.byte_size == 0 or payload.element_count == 0:
        raise EngineError(
            EngineErrorCode.INVALID_INPUT,
            f"Input tensor '{payload.name}' is empty.",
        )

    if payload.byte_size > spec.max_input_bytes:
        raise EngineError(
            EngineErrorCode.INVALID_INPUT,
            f"Input tensor '{payload.name}' size ({payload.byte_size} bytes) exceeds "
            f"limit ({spec.max_input_bytes} bytes).",
        )

    if payload.dtype is not spec.input_spec.dtype:
        raise EngineError(
            EngineErrorCode.UNSUPPORTED_DTYPE,
            f"Input dtype '{payload.dtype.value}' does not match expected "
            f"'{spec.input_spec.dtype.value}'.",
        )

    ok, reason = _shapes_compatible(
        spec.input_spec.shape,
        payload.shape,
        spec.min_batch_size,
        spec.max_batch_size,
    )
    if not ok:
        raise EngineError(EngineErrorCode.INVALID_SHAPE, reason)

    _check_finite_bytes(payload)


def validate_output_payload(
    output_spec: TensorSpec, batch_size: int, payload: TensorPayload
) -> None:
    """Verify backend output matches expected shape, batch size, and dtype."""
    if payload.dtype is not output_spec.dtype:
        raise EngineError(
            EngineErrorCode.BACKEND_ERROR,
            f"Output dtype '{payload.dtype.value}' does not match expected "
            f"'{output_spec.dtype.value}'.",
        )
    ok, reason = _shapes_compatible(
        output_spec.shape,
        payload.shape,
        batch_size,
        batch_size,
    )
    if not ok:
        raise EngineError(
            EngineErrorCode.BACKEND_ERROR,
            f"Output shape validation failed: {reason}",
        )
