"""Backend-neutral domain contracts for InferGrid persistent deployments."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any
from uuid import UUID


class DeploymentState(StrEnum):
    """Authoritative deployment lifecycle states persisted in PostgreSQL."""

    PENDING = "pending"
    VALIDATING = "validating"
    LOADING = "loading"
    WARMING = "warming"
    READY = "ready"
    ACTIVE = "active"
    DRAINING = "draining"
    STOPPED = "stopped"
    DEGRADED = "degraded"
    RECOVERING = "recovering"
    FAILED = "failed"


class OperationType(StrEnum):
    """Asynchronous deployment operation categories."""

    DEPLOY = "deploy"
    ACTIVATE = "activate"
    STOP = "stop"
    RESTART = "restart"
    ROLLBACK = "rollback"
    RECONCILE = "reconcile"


class OperationStatus(StrEnum):
    """Terminal and non-terminal operation statuses."""

    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class DeploymentConfig:
    """Validated deployment runtime options persisted in ``deployment_config`` JSONB."""

    warmup_iterations: int = 1
    drain_timeout_s: float = 30.0
    operation_timeout_s: float = 120.0
    auto_activate: bool = True
    estimated_vram_mib: float | None = None
    validation_batch_size: int = 1
    policy_version: str = "combined_v1"
    require_memory_telemetry: bool = True
    unload_previous_on_activate: bool = True
    max_retries: int = 3
    allow_tf32: bool = False
    onnx_graph_opt_level: str = "all"
    onnx_enable_io_binding: bool = False
    onnx_cudnn_conv_algo_search: str = "EXHAUSTIVE"
    trt_source_onnx_sha256: str | None = None
    trt_profile_id: str | None = None
    trt_builder_opt_level: int = 3
    trt_workspace_limit_bytes: int | None = None
    trt_fp16_io: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "warmup_iterations": self.warmup_iterations,
            "drain_timeout_s": self.drain_timeout_s,
            "operation_timeout_s": self.operation_timeout_s,
            "auto_activate": self.auto_activate,
            "estimated_vram_mib": self.estimated_vram_mib,
            "validation_batch_size": self.validation_batch_size,
            "policy_version": self.policy_version,
            "require_memory_telemetry": self.require_memory_telemetry,
            "unload_previous_on_activate": self.unload_previous_on_activate,
            "max_retries": self.max_retries,
            "allow_tf32": self.allow_tf32,
            "onnx_graph_opt_level": self.onnx_graph_opt_level,
            "onnx_enable_io_binding": self.onnx_enable_io_binding,
            "onnx_cudnn_conv_algo_search": self.onnx_cudnn_conv_algo_search,
            "trt_source_onnx_sha256": self.trt_source_onnx_sha256,
            "trt_profile_id": self.trt_profile_id,
            "trt_builder_opt_level": self.trt_builder_opt_level,
            "trt_workspace_limit_bytes": self.trt_workspace_limit_bytes,
            "trt_fp16_io": self.trt_fp16_io,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DeploymentConfig:
        opt_level = str(data.get("onnx_graph_opt_level", "all"))
        algo = str(data.get("onnx_cudnn_conv_algo_search", "EXHAUSTIVE"))
        if opt_level not in {"disabled", "basic", "extended", "all"}:
            raise ValueError(f"Invalid onnx_graph_opt_level: '{opt_level}'.")
        if algo not in {"EXHAUSTIVE", "HEURISTIC", "DEFAULT"}:
            raise ValueError(f"Invalid onnx_cudnn_conv_algo_search: '{algo}'.")
        trt_opt = int(data.get("trt_builder_opt_level", 3))
        if not (0 <= trt_opt <= 5):
            raise ValueError(f"Invalid trt_builder_opt_level: {trt_opt}.")
        raw_trt_ws = data.get("trt_workspace_limit_bytes")
        trt_ws = int(raw_trt_ws) if raw_trt_ws is not None else None
        if trt_ws is not None and trt_ws <= 0:
            raise ValueError("trt_workspace_limit_bytes must be positive.")
        raw_trt_src = data.get("trt_source_onnx_sha256")
        trt_src = str(raw_trt_src).strip().lower() if raw_trt_src is not None else None
        raw_trt_prof = data.get("trt_profile_id")
        trt_prof = str(raw_trt_prof).strip() if raw_trt_prof is not None else None
        return cls(
            warmup_iterations=int(data.get("warmup_iterations", 1)),
            drain_timeout_s=float(data.get("drain_timeout_s", 30.0)),
            operation_timeout_s=float(data.get("operation_timeout_s", 120.0)),
            auto_activate=bool(data.get("auto_activate", True)),
            estimated_vram_mib=(
                float(data["estimated_vram_mib"])
                if data.get("estimated_vram_mib") is not None
                else None
            ),
            validation_batch_size=int(data.get("validation_batch_size", 1)),
            policy_version=str(data.get("policy_version", "combined_v1")),
            require_memory_telemetry=bool(data.get("require_memory_telemetry", True)),
            unload_previous_on_activate=bool(data.get("unload_previous_on_activate", True)),
            max_retries=int(data.get("max_retries", 3)),
            allow_tf32=bool(data.get("allow_tf32", False)),
            onnx_graph_opt_level=opt_level,
            onnx_enable_io_binding=bool(data.get("onnx_enable_io_binding", False)),
            onnx_cudnn_conv_algo_search=algo,
            trt_source_onnx_sha256=trt_src,
            trt_profile_id=trt_prof,
            trt_builder_opt_level=trt_opt,
            trt_workspace_limit_bytes=trt_ws,
            trt_fp16_io=bool(data.get("trt_fp16_io", False)),
        )


@dataclass(frozen=True)
class DeploymentRecord:
    """Immutable view of a persisted ``deployments`` row."""

    id: UUID
    model_id: UUID
    model_version_id: UUID
    artifact_id: UUID
    artifact_sha256: str
    backend: str
    backend_version: str
    device_type: str
    device_identity: str
    precision: str
    validated_batch_sizes: tuple[int, ...]
    validation_policy_version: str
    max_batch_size: int
    deployment_config: dict[str, Any]
    runtime_instance_key: str
    desired_state: DeploymentState
    observed_state: DeploymentState
    generation: int
    created_by_user_id: UUID | None
    created_by_actor: str
    previous_deployment_id: UUID | None
    created_at: datetime
    updated_at: datetime
    activated_at: datetime | None
    last_health_check_at: datetime | None
    failure_code: str | None
    failure_reason: str | None
    retry_count: int


@dataclass(frozen=True)
class DeploymentEventRecord:
    """Immutable view of an append-only ``deployment_events`` row."""

    id: UUID
    deployment_id: UUID
    event_type: str
    previous_state: str | None
    new_state: str
    actor: str
    correlation_id: str | None
    metadata: dict[str, Any]
    failure_info: dict[str, Any] | None
    created_at: datetime


@dataclass(frozen=True)
class ModelRouteRecord:
    """Authoritative default active deployment pointer for a logical model."""

    model_id: UUID
    active_deployment_id: UUID
    activation_generation: int
    activated_by: str
    activated_at: datetime
    updated_at: datetime


@dataclass(frozen=True)
class DeploymentOperationRecord:
    """Persistent operation record supporting async polling and idempotency."""

    id: UUID
    operation_type: OperationType
    idempotency_key: str | None
    request_fingerprint: str | None
    deployment_id: UUID
    actor: str
    status: OperationStatus
    correlation_id: str | None
    result_summary: dict[str, Any] | None
    failure_code: str | None
    failure_detail: str | None
    deadline_at: datetime | None
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None


@dataclass(frozen=True)
class ResourceAdmissionResult:
    """Outcome and accounting snapshot of a pre-load resource admission check."""

    admitted: bool
    device_type: str
    device_identity: str | None
    estimated_required_mib: float
    safety_headroom_mib: float
    available_before_mib: float | None
    in_flight_reserved_mib: float
    effective_available_mib: float | None
    reason: str = ""
    reservation_id: str | None = None


@dataclass(frozen=True)
class DeploymentHealthSnapshot:
    """Lightweight health view combining persisted state, routing, and worker telemetry."""

    deployment_id: UUID
    model_id: UUID
    observed_state: DeploymentState
    desired_state: DeploymentState
    worker_available: bool
    model_ready: bool
    warmup_completed: bool
    is_routed_active: bool
    is_draining: bool
    in_flight_requests: int
    activation_generation: int
    last_successful_inference_at: datetime | None
    last_health_check_at: datetime
    recent_failure_code: str | None
    recent_failure_reason: str | None
    memory: dict[str, Any] = field(default_factory=dict)


def compute_request_fingerprint(operation_type: OperationType, payload: dict[str, Any]) -> str:
    """Return a stable SHA-256 hex fingerprint for idempotency conflict detection."""
    canonical = json.dumps(
        {"operation_type": operation_type.value, "payload": payload},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()
