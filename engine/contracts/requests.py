"""Backend-neutral inference request and binary tensor payload contracts."""

from __future__ import annotations

import math
from dataclasses import dataclass

from engine.contracts.configuration import (
    ExecutionMode,
    ModelIdentity,
    PrecisionKind,
    TensorDType,
)
from engine.contracts.native_exec import NativeExecutionConfig


@dataclass(frozen=True)
class TensorPayload:
    """Contiguous C-order raw byte buffer representing a numeric tensor.

    Avoids passing GPU tensors or arbitrary pickled Python objects across
    process boundaries.
    """

    name: str
    shape: tuple[int, ...]
    dtype: TensorDType
    data: bytes

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("tensor payload name must not be empty")
        if not self.shape or any(d <= 0 for d in self.shape):
            raise ValueError(f"tensor payload shape must contain positive ints, got {self.shape}")
        if not isinstance(self.data, bytes):
            raise TypeError("tensor payload data must be immutable bytes")
        expected = math.prod(self.shape) * self.dtype.itemsize
        if len(self.data) != expected:
            raise ValueError(
                f"tensor payload byte length mismatch: got {len(self.data)}, "
                f"expected {expected} for shape={self.shape} dtype={self.dtype.value}"
            )

    @property
    def element_count(self) -> int:
        """Total number of scalar elements in the tensor."""
        return math.prod(self.shape)

    @property
    def byte_size(self) -> int:
        """Total size in bytes of the contiguous buffer."""
        return len(self.data)


@dataclass(frozen=True)
class InferenceRequest:
    """Backend-neutral single-model inference request."""

    request_id: str
    model: ModelIdentity
    tensor: TensorPayload
    precision: PrecisionKind | None = None
    execution_mode: ExecutionMode | None = None
    deadline_ms: float | None = None
    native_exec: NativeExecutionConfig | None = None

    def __post_init__(self) -> None:
        if not self.request_id.strip():
            raise ValueError("request_id must not be empty")
        if self.deadline_ms is not None and (
            not math.isfinite(self.deadline_ms) or self.deadline_ms <= 0.0
        ):
            raise ValueError("deadline_ms must be finite and positive when specified")
