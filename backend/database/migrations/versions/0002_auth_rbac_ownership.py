"""Add users, api_keys, auth_sessions, security_audit_events, and model ownership.

Revision ID: 0002_auth_rbac_ownership
Revises: 0001_initial_registry
Create Date: 2026-12-22

Existing pre-Phase-5 models retain ``owner_user_id = NULL`` and
``visibility = 'private'`` so they remain accessible only to ADMIN accounts
until explicitly assigned or shared. No rows are silently reassigned.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0002_auth_rbac_ownership"
down_revision: str | None = "0001_initial_registry"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("email", sa.String(length=255), nullable=False),
        sa.Column("password_hash", sa.String(length=255), nullable=False),
        sa.Column("display_name", sa.String(length=128), nullable=False),
        sa.Column("role", sa.String(length=24), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_login_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "role IN ('admin', 'developer', 'viewer')",
            name=op.f("ck_users_valid_user_role"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_users")),
        sa.UniqueConstraint("email", name=op.f("uq_users_email")),
    )
    op.create_index("ix_users_role_active", "users", ["role", "is_active"], unique=False)

    op.create_table(
        "api_keys",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("name", sa.String(length=128), nullable=False),
        sa.Column("public_id", sa.String(length=32), nullable=False),
        sa.Column("key_digest", sa.String(length=64), nullable=False),
        sa.Column("scopes", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "length(key_digest) = 64",
            name=op.f("ck_api_keys_api_key_digest_length"),
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.id"],
            name=op.f("fk_api_keys_user_id_users"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_api_keys")),
        sa.UniqueConstraint("public_id", name=op.f("uq_api_keys_public_id")),
    )
    op.create_index("ix_api_keys_user_revoked", "api_keys", ["user_id", "revoked_at"], unique=False)

    op.create_table(
        "auth_sessions",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("refresh_token_digest", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("replaced_by_session_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.CheckConstraint(
            "length(refresh_token_digest) = 64",
            name=op.f("ck_auth_sessions_refresh_digest_length"),
        ),
        sa.ForeignKeyConstraint(
            ["replaced_by_session_id"],
            ["auth_sessions.id"],
            name=op.f("fk_auth_sessions_replaced_by_session_id_auth_sessions"),
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.id"],
            name=op.f("fk_auth_sessions_user_id_users"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_auth_sessions")),
        sa.UniqueConstraint(
            "refresh_token_digest",
            name=op.f("uq_auth_sessions_refresh_token_digest"),
        ),
    )
    op.create_index(
        "ix_auth_sessions_user_revoked", "auth_sessions", ["user_id", "revoked_at"], unique=False
    )

    op.create_table(
        "security_audit_events",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("actor", sa.String(length=128), nullable=False),
        sa.Column("event_type", sa.String(length=64), nullable=False),
        sa.Column("correlation_id", sa.String(length=64), nullable=True),
        sa.Column("metadata", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_security_audit_events")),
    )
    op.create_index(
        "ix_security_audit_type_created",
        "security_audit_events",
        ["event_type", "created_at"],
        unique=False,
    )
    op.create_index(
        "ix_security_audit_actor_created",
        "security_audit_events",
        ["actor", "created_at"],
        unique=False,
    )
    op.create_index(
        op.f("ix_security_audit_events_correlation_id"),
        "security_audit_events",
        ["correlation_id"],
        unique=False,
    )

    op.add_column(
        "models",
        sa.Column("owner_user_id", postgresql.UUID(as_uuid=True), nullable=True),
    )
    op.add_column(
        "models",
        sa.Column(
            "visibility",
            sa.String(length=16),
            nullable=False,
            server_default="private",
        ),
    )
    op.create_foreign_key(
        op.f("fk_models_owner_user_id_users"),
        "models",
        "users",
        ["owner_user_id"],
        ["id"],
        ondelete="SET NULL",
    )
    op.create_check_constraint(
        op.f("ck_models_valid_model_visibility"),
        "models",
        "visibility IN ('private', 'shared')",
    )
    op.create_index(
        "ix_models_owner_visibility",
        "models",
        ["owner_user_id", "visibility"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_models_owner_visibility", table_name="models")
    op.drop_constraint(op.f("ck_models_valid_model_visibility"), "models", type_="check")
    op.drop_constraint(op.f("fk_models_owner_user_id_users"), "models", type_="foreignkey")
    op.drop_column("models", "visibility")
    op.drop_column("models", "owner_user_id")

    op.drop_index(
        op.f("ix_security_audit_events_correlation_id"), table_name="security_audit_events"
    )
    op.drop_index("ix_security_audit_actor_created", table_name="security_audit_events")
    op.drop_index("ix_security_audit_type_created", table_name="security_audit_events")
    op.drop_table("security_audit_events")

    op.drop_index("ix_auth_sessions_user_revoked", table_name="auth_sessions")
    op.drop_table("auth_sessions")

    op.drop_index("ix_api_keys_user_revoked", table_name="api_keys")
    op.drop_table("api_keys")

    op.drop_index("ix_users_role_active", table_name="users")
    op.drop_table("users")
