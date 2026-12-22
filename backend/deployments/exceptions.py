"""Structured exception types for persistent deployment management."""

from __future__ import annotations

from enum import StrEnum


class DeploymentErrorCode(StrEnum):
    """Stable machine-readable deployment error codes."""

    NOT_FOUND = "deployment_not_found"
    OPERATION_NOT_FOUND = "deployment_operation_not_found"
    INVALID_STATE_TRANSITION = "invalid_deployment_transition"
    INVALID_CONFIGURATION = "invalid_deployment_configuration"
    IDEMPOTENCY_CONFLICT = "idempotency_key_conflict"
    OPERATION_IN_PROGRESS = "deployment_operation_in_progress"
    ACTIVATION_CONFLICT = "activation_generation_conflict"
    INSUFFICIENT_RESOURCES = "insufficient_resources"
    TELEMETRY_UNAVAILABLE = "memory_telemetry_unavailable"
    DEVICE_UNAVAILABLE = "device_unavailable"
    HARDWARE_MISMATCH = "hardware_identity_mismatch"
    PRECISION_NOT_VALIDATED = "precision_not_validated"
    ARTIFACT_INVALID = "artifact_invalid"
    MODEL_NOT_ELIGIBLE = "model_not_eligible"
    DRAIN_TIMEOUT = "deployment_drain_timeout"
    DEPLOYMENT_NOT_ACTIVE = "deployment_not_active"
    DEPLOYMENT_DRAINING = "deployment_draining"
    ROLLBACK_INVALID = "invalid_rollback_target"
    WORKER_UNAVAILABLE = "worker_unavailable"
    LOAD_FAILED = "deployment_load_failed"
    PERMISSION_DENIED = "deployment_permission_denied"
    OPERATION_TIMEOUT = "deployment_operation_timeout"


class DeploymentError(Exception):
    """Domain error carrying a stable code and HTTP status suggestion."""

    def __init__(
        self,
        code: DeploymentErrorCode,
        message: str,
        *,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable
