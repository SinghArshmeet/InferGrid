"""Typed Pydantic v2 request/response schemas for Phase 5 REST APIs."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

# --- Auth & User Schemas ---


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=255)
    password: str = Field(..., min_length=1, max_length=256)


class RefreshRequest(BaseModel):
    refresh_token: str = Field(..., min_length=16, max_length=512)


class LogoutRequest(BaseModel):
    refresh_token: str = Field(..., min_length=16, max_length=512)


class UserResponse(BaseModel):
    id: UUID
    email: str
    display_name: str
    role: str
    auth_method: str
    scopes: list[str] = Field(default_factory=list)


class TokenResponse(BaseModel):
    access_token: str
    access_expires_at: datetime
    refresh_token: str
    refresh_expires_at: datetime
    token_type: Literal["bearer"] = "bearer"  # noqa: S105
    user: UserResponse


# --- API Key Schemas ---


class ApiKeyCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=128)
    scopes: list[str] = Field(..., min_length=1)
    expires_in_days: int | None = Field(default=90, ge=1, le=3650)


class ApiKeySummaryResponse(BaseModel):
    id: UUID
    name: str
    public_id: str
    scopes: list[str]
    created_at: datetime
    expires_at: datetime | None
    revoked_at: datetime | None
    last_used_at: datetime | None


class ApiKeyCreatedResponse(ApiKeySummaryResponse):
    secret_key: str = Field(
        ...,
        description="Plaintext API key returned strictly once at creation time.",
    )


# --- Model Registry Schemas ---


class ModelCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=128)
    description: str = Field(default="", max_length=2000)
    task_type: str = Field(..., min_length=1, max_length=64)
    architecture: str = Field(..., min_length=1, max_length=64)
    visibility: Literal["private", "shared"] = "private"


class ModelResponse(BaseModel):
    id: UUID
    name: str
    normalized_name: str
    description: str
    task_type: str
    architecture: str
    owner_user_id: UUID | None
    visibility: str
    created_at: datetime
    updated_at: datetime
    archived_at: datetime | None


class ModelListResponse(BaseModel):
    items: list[ModelResponse]
    limit: int
    offset: int


class VersionCreateRequest(BaseModel):
    version: str = Field(..., min_length=5, max_length=32)
    framework: str = Field(default="pytorch", min_length=1, max_length=32)
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]
    model_metadata: dict[str, Any] = Field(default_factory=dict)


class VersionResponse(BaseModel):
    id: UUID
    model_id: UUID
    version: str
    framework: str
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]
    model_metadata: dict[str, Any]
    status: str
    created_at: datetime
    archived_at: datetime | None


class VersionListResponse(BaseModel):
    items: list[VersionResponse]
    limit: int
    offset: int


class ArtifactResponse(BaseModel):
    id: UUID
    model_version_id: UUID
    artifact_format: str
    storage_backend: str
    sha256_digest: str
    size_bytes: int
    metadata: dict[str, Any]
    created_at: datetime


class ValidationRecordResponse(BaseModel):
    id: UUID
    artifact_id: UUID
    artifact_digest: str
    backend: str
    backend_version: str
    device_type: str
    device_hardware_identity: str
    precision: str
    batch_size: int
    input_signature: str
    validation_policy_version: str
    numerical_metrics: dict[str, Any]
    validation_status: str
    created_at: datetime


# --- Inference & Runtime Schemas ---


class InferenceHttpRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str | None = Field(default=None, min_length=1, max_length=32)
    deployment_id: UUID | None = None
    request_id: str | None = Field(default=None, max_length=128)
    tensor_name: str = Field(default="input", min_length=1, max_length=64)
    shape: list[int] = Field(..., min_length=1, max_length=8)
    dtype: Literal["float32", "float16"] = "float32"
    data: list[float] = Field(..., min_length=1)
    precision: Literal["fp32", "fp16"] | None = None
    artifact_id: UUID | None = None
    artifact_sha256: str | None = Field(default=None, min_length=64, max_length=64)
    timeout_ms: int | None = Field(default=None, ge=10, le=60000)


class InferenceTimingResponse(BaseModel):
    queue_wait_ms: float
    h2d_transfer_ms: float
    model_exec_ms: float
    d2h_transfer_ms: float
    worker_total_ms: float
    runtime_total_ms: float
    batch_id: str | None = None
    batch_size: int = 1
    batch_queue_wait_ms: float | None = None
    batch_exec_ms: float | None = None
    is_batched: bool = False
    native_mode: str = "standard"
    native_preprocess_ms: float = 0.0
    native_postprocess_ms: float = 0.0


class InferenceHttpResponse(BaseModel):
    request_id: str
    deployment_id: str | None = None
    model_id: str
    version: str
    artifact_id: str | None = None
    artifact_sha256: str | None
    backend: str = "pytorch"
    device: str
    precision: str
    output_shape: list[int]
    output_dtype: str
    output_data: list[float]
    timing: InferenceTimingResponse
    native_mode: str = "standard"
    output_mode: str = "full_logits"
    top_k: int | None = None
    full_classes: int | None = None
    topk_probabilities: list[list[float]] | None = None
    topk_indices: list[list[int]] | None = None


class InferenceCapabilitiesResponse(BaseModel):
    """Sanitized capability discovery payload (zero secrets or raw pointers)."""

    native_contract_version: str
    default_mode: str
    supported_native_modes: list[str]
    supported_input_layouts: list[str]
    supported_output_modes: list[str]
    supported_input_dtypes: list[str]
    supported_preprocessing_ids: list[str]
    eligible_backends: list[str]
    requires_device: str
    requires_precision: str
    requires_allow_tf32: bool
    top_k_min: int
    top_k_max: int
    max_inference_bytes: int
    compact_binary_format: str


class RuntimeStatusResponse(BaseModel):
    application_status: str
    database_ready: bool
    redis_ready: bool
    inference_enabled: bool
    worker_status: str
    worker_alive: bool
    worker_pid: int | None
    loaded_models: int
    ready_models: int
    queue_depth: int
    queue_capacity: int
    counters: dict[str, Any]
    memory: dict[str, Any] | None = None
    batch_scheduler: dict[str, Any] | None = None
    memory_management: dict[str, Any] | None = None


class RuntimeMemoryResponse(BaseModel):
    worker_alive: bool
    worker_generation: int
    memory_management_enabled: bool
    eviction_enabled: bool
    snapshot: dict[str, Any] | None = None
    admission_metrics: dict[str, Any] | None = None
    runtime_metrics: dict[str, Any] | None = None
    profiles: list[dict[str, Any]] = Field(default_factory=list)


# --- Phase 6: Deployment Management Schemas ---


class DeploymentCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: UUID
    version: str = Field(..., min_length=1, max_length=32)
    artifact_id: UUID | None = None
    artifact_sha256: str | None = Field(default=None, min_length=64, max_length=64)
    device_type: Literal["cpu", "cuda"] = "cpu"
    precision: Literal["fp32", "fp16"] = "fp32"
    max_batch_size: int = Field(default=1, ge=1, le=256)
    warmup_iterations: int = Field(default=1, ge=0, le=50)
    drain_timeout_s: float = Field(default=30.0, gt=0.0, le=600.0)
    operation_timeout_s: float = Field(default=120.0, gt=0.0, le=900.0)
    auto_activate: bool = True
    estimated_vram_mib: float | None = Field(default=None, gt=0.0)
    validation_batch_size: int = Field(default=1, ge=1, le=256)
    require_memory_telemetry: bool = True
    unload_previous_on_activate: bool = True
    max_retries: int = Field(default=3, ge=0, le=20)
    allow_tf32: bool = False
    onnx_graph_opt_level: Literal["disabled", "basic", "extended", "all"] = "all"
    onnx_enable_io_binding: bool = False
    onnx_cudnn_conv_algo_search: Literal["EXHAUSTIVE", "HEURISTIC", "DEFAULT"] = "EXHAUSTIVE"
    trt_source_onnx_sha256: str | None = Field(default=None, min_length=64, max_length=64)
    trt_profile_id: str | None = Field(default=None, max_length=32)
    trt_builder_opt_level: int = Field(default=3, ge=0, le=5)
    trt_workspace_limit_bytes: int | None = Field(default=None, gt=0)
    trt_fp16_io: bool = False


class DeploymentActivateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_generation: int | None = Field(default=None, ge=0)


class DeploymentStopRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    drain_timeout_s: float | None = Field(default=None, gt=0.0, le=600.0)


class DeploymentRollbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_deployment_id: UUID
    reason: str = Field(..., min_length=1, max_length=500)


class DeploymentResponse(BaseModel):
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
    validated_batch_sizes: list[int]
    validation_policy_version: str
    max_batch_size: int
    deployment_config: dict[str, Any]
    runtime_instance_key: str
    desired_state: str
    observed_state: str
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


class DeploymentListResponse(BaseModel):
    items: list[DeploymentResponse]
    limit: int
    offset: int


class DeploymentOperationResponse(BaseModel):
    id: UUID
    operation_type: str
    idempotency_key: str | None
    deployment_id: UUID
    actor: str
    status: str
    correlation_id: str | None
    result_summary: dict[str, Any] | None
    failure_code: str | None
    failure_detail: str | None
    deadline_at: datetime | None
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None


class DeploymentAcceptedResponse(BaseModel):
    deployment_id: UUID
    operation_id: UUID
    operation_status: str
    replayed: bool = False


class DeploymentEventResponse(BaseModel):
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


class DeploymentHealthResponse(BaseModel):
    deployment_id: UUID
    model_id: UUID
    observed_state: str
    desired_state: str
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
    memory: dict[str, Any]


class ActiveDeploymentResponse(BaseModel):
    model_id: UUID
    active_deployment_id: UUID
    activation_generation: int
    activated_by: str
    activated_at: datetime
    deployment: DeploymentResponse
