"""Pure domain contracts for the InferGrid model registry."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any
from uuid import UUID


class VersionStatus(StrEnum):
    """Persistent registry lifecycle states (distinct from runtime/deployment states)."""

    REGISTERED = "registered"
    VALIDATING = "validating"
    READY = "ready"
    FAILED = "failed"
    ARCHIVED = "archived"


class ArtifactFormat(StrEnum):
    """Supported (and reserved provenance) artifact formats."""

    PYTORCH_STATE_DICT = "pytorch_state_dict"
    # Reserved provenance formats (execution backends added in later phases):
    ONNX = "onnx"
    TENSORRT_ENGINE = "tensorrt_engine"


class ValidationOutcome(StrEnum):
    """Persisted numerical validation outcome for a specific artifact digest."""

    VALIDATED_PASS = "validated_pass"  # noqa: S105
    VALIDATED_FAIL = "validated_fail"
    UNVALIDATED = "unvalidated"


@dataclass(frozen=True)
class ModelRecord:
    """Logical model family registered in InferGrid."""

    id: UUID
    name: str
    normalized_name: str
    description: str
    task_type: str
    architecture: str
    created_at: datetime
    updated_at: datetime
    owner_user_id: UUID | None = None
    visibility: str = "private"
    archived_at: datetime | None = None


@dataclass(frozen=True)
class ModelVersionRecord:
    """Immutable semantic version of a registered model."""

    id: UUID
    model_id: UUID
    version: str
    version_major: int
    version_minor: int
    version_patch: int
    framework: str
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]
    model_metadata: dict[str, Any]
    status: VersionStatus
    created_at: datetime
    archived_at: datetime | None = None


@dataclass(frozen=True)
class ArtifactRecord:
    """Immutable artifact metadata linked to a model version and checksum."""

    id: UUID
    model_version_id: UUID
    artifact_format: ArtifactFormat
    storage_backend: str
    storage_key: str
    sha256_digest: str
    size_bytes: int
    source_artifact_id: UUID | None
    metadata: dict[str, Any]
    created_at: datetime


@dataclass(frozen=True)
class ValidationEvidenceRecord:
    """Numerical validation evidence pinned strictly to an artifact SHA-256 digest."""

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
    validation_status: ValidationOutcome
    created_at: datetime


@dataclass(frozen=True)
class VersionTagRecord:
    """Searchable label assigned to a model version."""

    id: UUID
    model_version_id: UUID
    tag: str
    created_at: datetime


@dataclass(frozen=True)
class RegistryEventRecord:
    """Append-only audit event recording registry mutations and failures."""

    id: UUID
    event_type: str
    model_id: UUID | None
    version_id: UUID | None
    actor: str
    metadata: dict[str, Any]
    correlation_id: str | None
    created_at: datetime


@dataclass(frozen=True)
class ConsistencyReport:
    """Non-destructive report comparing database artifact records to storage files."""

    checked_db_artifacts: int
    checked_storage_keys: int
    missing_in_storage: list[str] = field(default_factory=list)
    corrupt_in_storage: list[str] = field(default_factory=list)
    orphan_in_storage: list[str] = field(default_factory=list)

    @property
    def is_consistent(self) -> bool:
        return not (self.missing_in_storage or self.corrupt_in_storage or self.orphan_in_storage)
