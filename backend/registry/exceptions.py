"""Model registry exceptions and stable error codes."""

from __future__ import annotations

from enum import StrEnum


class RegistryErrorCode(StrEnum):
    """Machine-readable error codes for the model registry and artifact store."""

    MODEL_NOT_FOUND = "MODEL_NOT_FOUND"
    MODEL_ALREADY_EXISTS = "MODEL_ALREADY_EXISTS"
    VERSION_NOT_FOUND = "VERSION_NOT_FOUND"
    VERSION_ALREADY_EXISTS = "VERSION_ALREADY_EXISTS"
    VERSION_IMMUTABLE = "VERSION_IMMUTABLE"
    INVALID_VERSION = "INVALID_VERSION"
    INVALID_INPUT = "INVALID_INPUT"
    INVALID_STATE_TRANSITION = "INVALID_STATE_TRANSITION"
    INVALID_STORAGE_KEY = "INVALID_STORAGE_KEY"
    ARTIFACT_MISSING = "ARTIFACT_MISSING"
    ARTIFACT_CORRUPT = "ARTIFACT_CORRUPT"
    ARTIFACT_TOO_LARGE = "ARTIFACT_TOO_LARGE"
    CHECKSUM_MISMATCH = "CHECKSUM_MISMATCH"
    TAG_ALREADY_EXISTS = "TAG_ALREADY_EXISTS"
    PRECISION_NOT_VALIDATED = "PRECISION_NOT_VALIDATED"
    DATABASE_ERROR = "DATABASE_ERROR"


class RegistryError(Exception):
    """Typed exception emitted by registry services and artifact storage."""

    def __init__(self, code: RegistryErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message

    def __str__(self) -> str:
        return f"[{self.code.value}] {self.message}"
