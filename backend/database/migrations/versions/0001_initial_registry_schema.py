"""Initial PostgreSQL model registry schema.

Revision ID: 0001_initial_registry
Revises: None
Create Date: 2026-12-21
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001_initial_registry"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "models",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("name", sa.String(length=128), nullable=False),
        sa.Column("normalized_name", sa.String(length=128), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("task_type", sa.String(length=64), nullable=False),
        sa.Column("architecture", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("archived_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id", name="pk_models"),
        sa.UniqueConstraint("normalized_name", name="uq_models_normalized_name"),
    )
    op.create_index("ix_models_architecture", "models", ["architecture"], unique=False)

    op.create_table(
        "model_versions",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("model_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("version", sa.String(length=32), nullable=False),
        sa.Column("version_major", sa.Integer(), nullable=False),
        sa.Column("version_minor", sa.Integer(), nullable=False),
        sa.Column("version_patch", sa.Integer(), nullable=False),
        sa.Column("framework", sa.String(length=32), nullable=False),
        sa.Column("input_schema", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("output_schema", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("model_metadata", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("archived_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "version_major >= 0", name="ck_model_versions_version_major_non_negative"
        ),
        sa.CheckConstraint(
            "version_minor >= 0", name="ck_model_versions_version_minor_non_negative"
        ),
        sa.CheckConstraint(
            "version_patch >= 0", name="ck_model_versions_version_patch_non_negative"
        ),
        sa.CheckConstraint(
            "status IN ('registered', 'validating', 'ready', 'failed', 'archived')",
            name="ck_model_versions_valid_version_status",
        ),
        sa.ForeignKeyConstraint(
            ["model_id"],
            ["models.id"],
            name="fk_model_versions_model_id_models",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_model_versions"),
        sa.UniqueConstraint("model_id", "version", name="uq_model_versions_model_id_version"),
    )
    op.create_index("ix_model_versions_status", "model_versions", ["status"], unique=False)
    op.create_index(
        "ix_model_versions_model_semver",
        "model_versions",
        ["model_id", "version_major", "version_minor", "version_patch"],
        unique=False,
    )

    op.create_table(
        "model_artifacts",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("model_version_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("artifact_format", sa.String(length=32), nullable=False),
        sa.Column("storage_backend", sa.String(length=32), nullable=False),
        sa.Column("storage_key", sa.String(length=256), nullable=False),
        sa.Column("sha256_digest", sa.String(length=64), nullable=False),
        sa.Column("size_bytes", sa.BigInteger(), nullable=False),
        sa.Column("source_artifact_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("metadata", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("size_bytes > 0", name="ck_model_artifacts_artifact_size_positive"),
        sa.CheckConstraint(
            "length(sha256_digest) = 64",
            name="ck_model_artifacts_artifact_sha256_length",
        ),
        sa.CheckConstraint(
            "artifact_format IN ('pytorch_state_dict', 'onnx', 'tensorrt_engine')",
            name="ck_model_artifacts_valid_artifact_format",
        ),
        sa.ForeignKeyConstraint(
            ["model_version_id"],
            ["model_versions.id"],
            name="fk_model_artifacts_model_version_id_model_versions",
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["source_artifact_id"],
            ["model_artifacts.id"],
            name="fk_model_artifacts_source_artifact_id_model_artifacts",
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_model_artifacts"),
        sa.UniqueConstraint(
            "model_version_id",
            "artifact_format",
            "sha256_digest",
            name="uq_model_artifacts_version_format_digest",
        ),
    )
    op.create_index(
        "ix_model_artifacts_model_version_id",
        "model_artifacts",
        ["model_version_id"],
        unique=False,
    )
    op.create_index("ix_model_artifacts_sha256", "model_artifacts", ["sha256_digest"], unique=False)

    op.create_table(
        "validation_records",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("artifact_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("artifact_digest", sa.String(length=64), nullable=False),
        sa.Column("backend", sa.String(length=32), nullable=False),
        sa.Column("backend_version", sa.String(length=64), nullable=False),
        sa.Column("device_type", sa.String(length=16), nullable=False),
        sa.Column("device_hardware_identity", sa.String(length=128), nullable=False),
        sa.Column("precision", sa.String(length=16), nullable=False),
        sa.Column("batch_size", sa.Integer(), nullable=False),
        sa.Column("input_signature", sa.String(length=128), nullable=False),
        sa.Column("validation_policy_version", sa.String(length=32), nullable=False),
        sa.Column("numerical_metrics", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("validation_status", sa.String(length=24), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "batch_size > 0",
            name="ck_validation_records_validation_batch_size_positive",
        ),
        sa.CheckConstraint(
            "length(artifact_digest) = 64",
            name="ck_validation_records_validation_digest_length",
        ),
        sa.CheckConstraint(
            "validation_status IN ('validated_pass', 'validated_fail', 'unvalidated')",
            name="ck_validation_records_valid_validation_status",
        ),
        sa.ForeignKeyConstraint(
            ["artifact_id"],
            ["model_artifacts.id"],
            name="fk_validation_records_artifact_id_model_artifacts",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_validation_records"),
    )
    op.create_index(
        "ix_validation_records_lookup",
        "validation_records",
        [
            "artifact_id",
            "artifact_digest",
            "backend",
            "device_type",
            "precision",
            "batch_size",
            "validation_policy_version",
        ],
        unique=False,
    )

    op.create_table(
        "version_tags",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("model_version_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tag", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["model_version_id"],
            ["model_versions.id"],
            name="fk_version_tags_model_version_id_model_versions",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_version_tags"),
        sa.UniqueConstraint("model_version_id", "tag", name="uq_version_tags_version_tag"),
    )
    op.create_index("ix_version_tags_tag", "version_tags", ["tag"], unique=False)

    op.create_table(
        "registry_events",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("event_type", sa.String(length=64), nullable=False),
        sa.Column("model_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("version_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("actor", sa.String(length=128), nullable=False),
        sa.Column("metadata", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("correlation_id", sa.String(length=64), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["model_id"],
            ["models.id"],
            name="fk_registry_events_model_id_models",
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["version_id"],
            ["model_versions.id"],
            name="fk_registry_events_version_id_model_versions",
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_registry_events"),
    )
    op.create_index(
        "ix_registry_events_type_created",
        "registry_events",
        ["event_type", "created_at"],
        unique=False,
    )
    op.create_index(
        "ix_registry_events_model_created",
        "registry_events",
        ["model_id", "created_at"],
        unique=False,
    )
    op.create_index(
        "ix_registry_events_correlation_id",
        "registry_events",
        ["correlation_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_registry_events_correlation_id", table_name="registry_events")
    op.drop_index("ix_registry_events_model_created", table_name="registry_events")
    op.drop_index("ix_registry_events_type_created", table_name="registry_events")
    op.drop_table("registry_events")

    op.drop_index("ix_version_tags_tag", table_name="version_tags")
    op.drop_table("version_tags")

    op.drop_index("ix_validation_records_lookup", table_name="validation_records")
    op.drop_table("validation_records")

    op.drop_index("ix_model_artifacts_sha256", table_name="model_artifacts")
    op.drop_index("ix_model_artifacts_model_version_id", table_name="model_artifacts")
    op.drop_table("model_artifacts")

    op.drop_index("ix_model_versions_model_semver", table_name="model_versions")
    op.drop_index("ix_model_versions_status", table_name="model_versions")
    op.drop_table("model_versions")

    op.drop_index("ix_models_architecture", table_name="models")
    op.drop_table("models")
