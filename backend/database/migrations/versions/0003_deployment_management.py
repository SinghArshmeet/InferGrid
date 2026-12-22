"""Add deployments, deployment_events, model_routing, and deployment_operations.

Revision ID: 0003_deployment_management
Revises: 0002_auth_rbac_ownership
Create Date: 2026-12-22
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0003_deployment_management"
down_revision: str | None = "0002_auth_rbac_ownership"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_VALID_STATES_SQL = (
    "'pending', 'validating', 'loading', 'warming', 'ready', 'active', "
    "'draining', 'stopped', 'degraded', 'recovering', 'failed'"
)


def upgrade() -> None:
    op.create_table(
        "deployments",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("model_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("model_version_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("artifact_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("artifact_sha256", sa.String(length=64), nullable=False),
        sa.Column("backend", sa.String(length=32), nullable=False),
        sa.Column("backend_version", sa.String(length=64), nullable=False),
        sa.Column("device_type", sa.String(length=16), nullable=False),
        sa.Column("device_identity", sa.String(length=128), nullable=False),
        sa.Column("precision", sa.String(length=16), nullable=False),
        sa.Column(
            "validated_batch_sizes",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column("validation_policy_version", sa.String(length=32), nullable=False),
        sa.Column("max_batch_size", sa.Integer(), nullable=False),
        sa.Column(
            "deployment_config",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column("runtime_instance_key", sa.String(length=256), nullable=False),
        sa.Column("desired_state", sa.String(length=24), nullable=False),
        sa.Column("observed_state", sa.String(length=24), nullable=False),
        sa.Column("generation", sa.Integer(), nullable=False),
        sa.Column("created_by_user_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("created_by_actor", sa.String(length=128), nullable=False),
        sa.Column("previous_deployment_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("activated_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_health_check_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("failure_code", sa.String(length=64), nullable=True),
        sa.Column("failure_reason", sa.Text(), nullable=True),
        sa.Column("retry_count", sa.Integer(), nullable=False),
        sa.CheckConstraint(
            "length(artifact_sha256) = 64",
            name=op.f("ck_deployments_deployment_sha256_length"),
        ),
        sa.CheckConstraint(
            "device_type IN ('cpu', 'cuda')",
            name=op.f("ck_deployments_valid_deployment_device"),
        ),
        sa.CheckConstraint(
            "precision IN ('fp32', 'fp16')",
            name=op.f("ck_deployments_valid_deployment_precision"),
        ),
        sa.CheckConstraint(
            "max_batch_size > 0",
            name=op.f("ck_deployments_deployment_max_batch_positive"),
        ),
        sa.CheckConstraint(
            "generation >= 1",
            name=op.f("ck_deployments_deployment_generation_positive"),
        ),
        sa.CheckConstraint(
            "retry_count >= 0",
            name=op.f("ck_deployments_deployment_retry_non_negative"),
        ),
        sa.CheckConstraint(
            f"desired_state IN ({_VALID_STATES_SQL})",
            name=op.f("ck_deployments_valid_desired_state"),
        ),
        sa.CheckConstraint(
            f"observed_state IN ({_VALID_STATES_SQL})",
            name=op.f("ck_deployments_valid_observed_state"),
        ),
        sa.ForeignKeyConstraint(
            ["model_id"],
            ["models.id"],
            name=op.f("fk_deployments_model_id_models"),
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["model_version_id"],
            ["model_versions.id"],
            name=op.f("fk_deployments_model_version_id_model_versions"),
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["artifact_id"],
            ["model_artifacts.id"],
            name=op.f("fk_deployments_artifact_id_model_artifacts"),
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["created_by_user_id"],
            ["users.id"],
            name=op.f("fk_deployments_created_by_user_id_users"),
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["previous_deployment_id"],
            ["deployments.id"],
            name=op.f("fk_deployments_previous_deployment_id_deployments"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_deployments")),
        sa.UniqueConstraint(
            "runtime_instance_key",
            name=op.f("uq_deployments_runtime_instance_key"),
        ),
    )
    op.create_index(
        "ix_deployments_model_observed",
        "deployments",
        ["model_id", "observed_state"],
        unique=False,
    )
    op.create_index(
        "ix_deployments_desired_state",
        "deployments",
        ["desired_state"],
        unique=False,
    )
    op.create_index(
        "ix_deployments_version_id",
        "deployments",
        ["model_version_id"],
        unique=False,
    )
    op.create_index(
        "ix_deployments_artifact_id",
        "deployments",
        ["artifact_id"],
        unique=False,
    )

    op.create_table(
        "deployment_events",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("deployment_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("event_type", sa.String(length=64), nullable=False),
        sa.Column("previous_state", sa.String(length=24), nullable=True),
        sa.Column("new_state", sa.String(length=24), nullable=False),
        sa.Column("actor", sa.String(length=128), nullable=False),
        sa.Column("correlation_id", sa.String(length=128), nullable=True),
        sa.Column("metadata", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("failure_info", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["deployment_id"],
            ["deployments.id"],
            name=op.f("fk_deployment_events_deployment_id_deployments"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_deployment_events")),
    )
    op.create_index(
        "ix_deployment_events_dep_created",
        "deployment_events",
        ["deployment_id", "created_at"],
        unique=False,
    )
    op.create_index(
        "ix_deployment_events_type_created",
        "deployment_events",
        ["event_type", "created_at"],
        unique=False,
    )
    op.create_index(
        op.f("ix_deployment_events_correlation_id"),
        "deployment_events",
        ["correlation_id"],
        unique=False,
    )

    op.create_table(
        "model_routing",
        sa.Column("model_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("active_deployment_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("activation_generation", sa.Integer(), nullable=False),
        sa.Column("activated_by", sa.String(length=128), nullable=False),
        sa.Column("activated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "activation_generation >= 1",
            name=op.f("ck_model_routing_routing_generation_positive"),
        ),
        sa.ForeignKeyConstraint(
            ["model_id"],
            ["models.id"],
            name=op.f("fk_model_routing_model_id_models"),
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["active_deployment_id"],
            ["deployments.id"],
            name=op.f("fk_model_routing_active_deployment_id_deployments"),
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("model_id", name=op.f("pk_model_routing")),
        sa.UniqueConstraint(
            "active_deployment_id",
            name=op.f("uq_model_routing_active_deployment"),
        ),
    )

    op.create_table(
        "deployment_operations",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("operation_type", sa.String(length=32), nullable=False),
        sa.Column("idempotency_key", sa.String(length=128), nullable=True),
        sa.Column("request_fingerprint", sa.String(length=64), nullable=True),
        sa.Column("deployment_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("actor", sa.String(length=128), nullable=False),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column("correlation_id", sa.String(length=128), nullable=True),
        sa.Column("result_summary", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("failure_code", sa.String(length=64), nullable=True),
        sa.Column("failure_detail", sa.Text(), nullable=True),
        sa.Column("deadline_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "operation_type IN ('deploy', 'activate', 'stop', 'restart', 'rollback', 'reconcile')",
            name=op.f("ck_deployment_operations_valid_operation_type"),
        ),
        sa.CheckConstraint(
            "status IN ('pending', 'running', 'succeeded', 'failed', 'cancelled')",
            name=op.f("ck_deployment_operations_valid_operation_status"),
        ),
        sa.ForeignKeyConstraint(
            ["deployment_id"],
            ["deployments.id"],
            name=op.f("fk_deployment_operations_deployment_id_deployments"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_deployment_operations")),
        sa.UniqueConstraint(
            "idempotency_key",
            name=op.f("uq_deployment_operations_idempotency_key"),
        ),
    )
    op.create_index(
        "ix_deployment_ops_dep_created",
        "deployment_operations",
        ["deployment_id", "created_at"],
        unique=False,
    )
    op.create_index(
        "ix_deployment_ops_status",
        "deployment_operations",
        ["status"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_deployment_ops_status", table_name="deployment_operations")
    op.drop_index("ix_deployment_ops_dep_created", table_name="deployment_operations")
    op.drop_table("deployment_operations")

    op.drop_table("model_routing")

    op.drop_index(op.f("ix_deployment_events_correlation_id"), table_name="deployment_events")
    op.drop_index("ix_deployment_events_type_created", table_name="deployment_events")
    op.drop_index("ix_deployment_events_dep_created", table_name="deployment_events")
    op.drop_table("deployment_events")

    op.drop_index("ix_deployments_artifact_id", table_name="deployments")
    op.drop_index("ix_deployments_version_id", table_name="deployments")
    op.drop_index("ix_deployments_desired_state", table_name="deployments")
    op.drop_index("ix_deployments_model_observed", table_name="deployments")
    op.drop_table("deployments")
