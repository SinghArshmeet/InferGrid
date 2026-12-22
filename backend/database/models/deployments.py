"""Normalized PostgreSQL ORM schema for persistent model deployment management."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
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
from sqlalchemy.orm import Mapped, mapped_column

from backend.database.base import Base


def _utcnow() -> datetime:
    return datetime.now(tz=UTC)


_VALID_STATES_SQL = (
    "'pending', 'validating', 'loading', 'warming', 'ready', 'active', "
    "'draining', 'stopped', 'degraded', 'recovering', 'failed'"
)


class DeploymentORM(Base):
    """Persistent deployment record linking registry provenance to desired/observed state."""

    __tablename__ = "deployments"
    __table_args__ = (
        CheckConstraint("length(artifact_sha256) = 64", name="deployment_sha256_length"),
        CheckConstraint("device_type IN ('cpu', 'cuda')", name="valid_deployment_device"),
        CheckConstraint("precision IN ('fp32', 'fp16')", name="valid_deployment_precision"),
        CheckConstraint("max_batch_size > 0", name="deployment_max_batch_positive"),
        CheckConstraint("generation >= 1", name="deployment_generation_positive"),
        CheckConstraint("retry_count >= 0", name="deployment_retry_non_negative"),
        CheckConstraint(f"desired_state IN ({_VALID_STATES_SQL})", name="valid_desired_state"),
        CheckConstraint(f"observed_state IN ({_VALID_STATES_SQL})", name="valid_observed_state"),
        UniqueConstraint("runtime_instance_key", name="uq_deployments_runtime_instance_key"),
        Index("ix_deployments_model_observed", "model_id", "observed_state"),
        Index("ix_deployments_desired_state", "desired_state"),
        Index("ix_deployments_version_id", "model_version_id"),
        Index("ix_deployments_artifact_id", "artifact_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    model_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("models.id", ondelete="RESTRICT"),
        nullable=False,
    )
    model_version_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("model_versions.id", ondelete="RESTRICT"),
        nullable=False,
    )
    artifact_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("model_artifacts.id", ondelete="RESTRICT"),
        nullable=False,
    )
    artifact_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    backend: Mapped[str] = mapped_column(String(32), nullable=False)
    backend_version: Mapped[str] = mapped_column(String(64), nullable=False)
    device_type: Mapped[str] = mapped_column(String(16), nullable=False)
    device_identity: Mapped[str] = mapped_column(String(128), nullable=False, default="")
    precision: Mapped[str] = mapped_column(String(16), nullable=False)
    validated_batch_sizes: Mapped[list[int]] = mapped_column(JSONB, nullable=False, default=list)
    validation_policy_version: Mapped[str] = mapped_column(
        String(32), nullable=False, default="combined_v1"
    )
    max_batch_size: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    deployment_config: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    runtime_instance_key: Mapped[str] = mapped_column(String(256), nullable=False)
    desired_state: Mapped[str] = mapped_column(String(24), nullable=False, default="active")
    observed_state: Mapped[str] = mapped_column(String(24), nullable=False, default="pending")
    generation: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    created_by_user_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )
    created_by_actor: Mapped[str] = mapped_column(String(128), nullable=False, default="system")
    previous_deployment_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("deployments.id", ondelete="SET NULL"),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow
    )
    activated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_health_check_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    failure_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    failure_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    retry_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)


class DeploymentEventORM(Base):
    """Append-only deployment lifecycle & audit history (`deployment_events` table)."""

    __tablename__ = "deployment_events"
    __table_args__ = (
        Index("ix_deployment_events_dep_created", "deployment_id", "created_at"),
        Index("ix_deployment_events_type_created", "event_type", "created_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    deployment_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("deployments.id", ondelete="CASCADE"),
        nullable=False,
    )
    event_type: Mapped[str] = mapped_column(String(64), nullable=False)
    previous_state: Mapped[str | None] = mapped_column(String(24), nullable=True)
    new_state: Mapped[str] = mapped_column(String(24), nullable=False)
    actor: Mapped[str] = mapped_column(String(128), nullable=False, default="system")
    correlation_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    event_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata",
        JSONB,
        nullable=False,
        default=dict,
    )
    failure_info: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )


class ModelRoutingORM(Base):
    """Authoritative default active deployment mapping per model (`model_routing` table).

    ``model_id`` as PRIMARY KEY guarantees at most one default active deployment
    per model within this single-runtime deployment scope.
    """

    __tablename__ = "model_routing"
    __table_args__ = (
        CheckConstraint("activation_generation >= 1", name="routing_generation_positive"),
        UniqueConstraint("active_deployment_id", name="uq_model_routing_active_deployment"),
    )

    model_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("models.id", ondelete="RESTRICT"),
        primary_key=True,
    )
    active_deployment_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("deployments.id", ondelete="RESTRICT"),
        nullable=False,
    )
    activation_generation: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    activated_by: Mapped[str] = mapped_column(String(128), nullable=False, default="system")
    activated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow
    )


class DeploymentOperationORM(Base):
    """Persistent asynchronous operation tracking with idempotency (`deployment_operations`)."""

    __tablename__ = "deployment_operations"
    __table_args__ = (
        CheckConstraint(
            "operation_type IN ('deploy', 'activate', 'stop', 'restart', 'rollback', 'reconcile')",
            name="valid_operation_type",
        ),
        CheckConstraint(
            "status IN ('pending', 'running', 'succeeded', 'failed', 'cancelled')",
            name="valid_operation_status",
        ),
        UniqueConstraint("idempotency_key", name="uq_deployment_operations_idempotency_key"),
        Index("ix_deployment_ops_dep_created", "deployment_id", "created_at"),
        Index("ix_deployment_ops_status", "status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    operation_type: Mapped[str] = mapped_column(String(32), nullable=False)
    idempotency_key: Mapped[str | None] = mapped_column(String(128), nullable=True)
    request_fingerprint: Mapped[str | None] = mapped_column(String(64), nullable=True)
    deployment_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("deployments.id", ondelete="CASCADE"),
        nullable=False,
    )
    actor: Mapped[str] = mapped_column(String(128), nullable=False, default="system")
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="pending")
    correlation_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    result_summary: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    failure_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    failure_detail: Mapped[str | None] = mapped_column(Text, nullable=True)
    deadline_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
