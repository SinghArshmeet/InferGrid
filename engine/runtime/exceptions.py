"""Typed exceptions and stable error codes for the InferGrid inference engine."""

from __future__ import annotations

from enum import StrEnum


class EngineErrorCode(StrEnum):
    """Stable machine-readable error identifiers safe to expose to callers."""

    MODEL_NOT_FOUND = "MODEL_NOT_FOUND"
    MODEL_NOT_READY = "MODEL_NOT_READY"
    MODEL_ALREADY_LOADED = "MODEL_ALREADY_LOADED"
    INVALID_STATE_TRANSITION = "INVALID_STATE_TRANSITION"
    INVALID_INPUT = "INVALID_INPUT"
    INVALID_SHAPE = "INVALID_SHAPE"
    UNSUPPORTED_DTYPE = "UNSUPPORTED_DTYPE"
    UNSUPPORTED_DEVICE = "UNSUPPORTED_DEVICE"
    UNSUPPORTED_BACKEND = "UNSUPPORTED_BACKEND"
    UNSUPPORTED_PRECISION = "UNSUPPORTED_PRECISION"
    PRECISION_NOT_VALIDATED = "PRECISION_NOT_VALIDATED"
    QUEUE_FULL = "QUEUE_FULL"
    QUEUE_MEMORY_EXCEEDED = "QUEUE_MEMORY_EXCEEDED"
    INVALID_BATCHING_CONFIG = "INVALID_BATCHING_CONFIG"
    SCHEDULER_UNAVAILABLE = "SCHEDULER_UNAVAILABLE"
    REQUEST_TIMEOUT = "REQUEST_TIMEOUT"
    REQUEST_CANCELLED = "REQUEST_CANCELLED"
    DUPLICATE_REQUEST_ID = "DUPLICATE_REQUEST_ID"
    WORKER_UNAVAILABLE = "WORKER_UNAVAILABLE"
    BACKEND_ERROR = "BACKEND_ERROR"
    OUT_OF_MEMORY = "OUT_OF_MEMORY"


class EngineError(Exception):
    """Base exception carrying a stable error code and sanitized caller message."""

    def __init__(
        self,
        code: EngineErrorCode,
        message: str,
        *,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable

    def __str__(self) -> str:
        return f"[{self.code.value}] {self.message}"
