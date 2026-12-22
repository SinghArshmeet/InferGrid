"""Normalized PostgreSQL ORM schema for the InferGrid model registry."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database.base import Base


def _utcnow() -> datetime:
    return datetime.now(tz=UTC)


class ModelORM(Base):
    """Logical model family (`models` table)."""

    __tablename__ = "models"
    __table_args__ = (
        CheckConstraint("visibility IN ('private', 'shared')", name="valid_model_visibility"),
        Index("ix_models_owner_visibility", "owner_user_id", "visibility"),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    normalized_name: Mapped[str] = mapped_column(String(128), nullable=False, unique=True)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    task_type: Mapped[str] = mapped_column(String(64), nullable=False)
    architecture: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    owner_user_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )
    visibility: Mapped[str] = mapped_column(
        String(16),
        nullable=False,
        default="private",
        server_default="private",
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow
    )
    archived_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    versions: Mapped[list[ModelVersionORM]] = relationship(
        back_populates="model",
        passive_deletes=True,
    )


class ModelVersionORM(Base):
    """Immutable semantic version of a model (`model_versions` table)."""

    __tablename__ = "model_versions"
    __table_args__ = (
        UniqueConstraint("model_id", "version", name="uq_model_versions_model_id_version"),
        CheckConstraint("version_major >= 0", name="version_major_non_negative"),
        CheckConstraint("version_minor >= 0", name="version_minor_non_negative"),
        CheckConstraint("version_patch >= 0", name="version_patch_non_negative"),
        CheckConstraint(
            "status IN ('registered', 'validating', 'ready', 'failed', 'archived')",
            name="valid_version_status",
        ),
        Index(
            "ix_model_versions_model_semver",
            "model_id",
            "version_major",
            "version_minor",
            "version_patch",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    model_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("models.id", ondelete="RESTRICT"),
        nullable=False,
    )
    version: Mapped[str] = mapped_column(String(32), nullable=False)
    version_major: Mapped[int] = mapped_column(Integer, nullable=False)
    version_minor: Mapped[int] = mapped_column(Integer, nullable=False)
    version_patch: Mapped[int] = mapped_column(Integer, nullable=False)
    framework: Mapped[str] = mapped_column(String(32), nullable=False)
    input_schema: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    output_schema: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    model_metadata: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    status: Mapped[str] = mapped_column(
        String(24), nullable=False, default="registered", index=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )
    archived_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    model: Mapped[ModelORM] = relationship(back_populates="versions")
    artifacts: Mapped[list[ModelArtifactORM]] = relationship(
        back_populates="model_version",
        passive_deletes=True,
    )
    tags: Mapped[list[VersionTagORM]] = relationship(
        back_populates="model_version",
        passive_deletes=True,
    )


class ModelArtifactORM(Base):
    """Immutable binary artifact provenance metadata (`model_artifacts` table)."""

    __tablename__ = "model_artifacts"
    __table_args__ = (
        CheckConstraint("size_bytes > 0", name="artifact_size_positive"),
        CheckConstraint("length(sha256_digest) = 64", name="artifact_sha256_length"),
        CheckConstraint(
            "artifact_format IN ('pytorch_state_dict', 'onnx', 'tensorrt_engine')",
            name="valid_artifact_format",
        ),
        UniqueConstraint(
            "model_version_id",
            "artifact_format",
            "sha256_digest",
            name="uq_model_artifacts_version_format_digest",
        ),
        Index("ix_model_artifacts_sha256", "sha256_digest"),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    model_version_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("model_versions.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    artifact_format: Mapped[str] = mapped_column(String(32), nullable=False)
    storage_backend: Mapped[str] = mapped_column(String(32), nullable=False)
    storage_key: Mapped[str] = mapped_column(String(256), nullable=False)
    sha256_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    source_artifact_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("model_artifacts.id", ondelete="SET NULL"),
        nullable=True,
    )
    artifact_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata",
        JSONB,
        nullable=False,
        default=dict,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )

    model_version: Mapped[ModelVersionORM] = relationship(back_populates="artifacts")
    validation_records: Mapped[list[ValidationRecordORM]] = relationship(
        back_populates="artifact",
        passive_deletes=True,
    )


class ValidationRecordORM(Base):
    """Digest-pinned numerical validation evidence (`validation_records` table)."""

    __tablename__ = "validation_records"
    __table_args__ = (
        CheckConstraint("batch_size > 0", name="validation_batch_size_positive"),
        CheckConstraint("length(artifact_digest) = 64", name="validation_digest_length"),
        CheckConstraint(
            "validation_status IN ('validated_pass', 'validated_fail', 'unvalidated')",
            name="valid_validation_status",
        ),
        Index(
            "ix_validation_records_lookup",
            "artifact_id",
            "artifact_digest",
            "backend",
            "device_type",
            "precision",
            "batch_size",
            "validation_policy_version",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    artifact_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("model_artifacts.id", ondelete="RESTRICT"),
        nullable=False,
    )
    artifact_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    backend: Mapped[str] = mapped_column(String(32), nullable=False)
    backend_version: Mapped[str] = mapped_column(String(64), nullable=False)
    device_type: Mapped[str] = mapped_column(String(16), nullable=False)
    device_hardware_identity: Mapped[str] = mapped_column(String(128), nullable=False)
    precision: Mapped[str] = mapped_column(String(16), nullable=False)
    batch_size: Mapped[int] = mapped_column(Integer, nullable=False)
    input_signature: Mapped[str] = mapped_column(String(128), nullable=False)
    validation_policy_version: Mapped[str] = mapped_column(String(32), nullable=False)
    numerical_metrics: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    validation_status: Mapped[str] = mapped_column(String(24), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )

    artifact: Mapped[ModelArtifactORM] = relationship(back_populates="validation_records")


class VersionTagORM(Base):
    """Searchable version tags (`version_tags` table)."""

    __tablename__ = "version_tags"
    __table_args__ = (
        UniqueConstraint("model_version_id", "tag", name="uq_version_tags_version_tag"),
        Index("ix_version_tags_tag", "tag"),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    model_version_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("model_versions.id", ondelete="RESTRICT"),
        nullable=False,
    )
    tag: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )

    model_version: Mapped[ModelVersionORM] = relationship(back_populates="tags")


class RegistryEventORM(Base):
    """Append-only registry audit log (`registry_events` table)."""

    __tablename__ = "registry_events"
    __table_args__ = (
        Index("ix_registry_events_type_created", "event_type", "created_at"),
        Index("ix_registry_events_model_created", "model_id", "created_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    event_type: Mapped[str] = mapped_column(String(64), nullable=False)
    model_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("models.id", ondelete="SET NULL"),
        nullable=True,
    )
    version_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("model_versions.id", ondelete="SET NULL"),
        nullable=True,
    )
    actor: Mapped[str] = mapped_column(String(128), nullable=False, default="system")
    event_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata",
        JSONB,
        nullable=False,
        default=dict,
    )
    correlation_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )
