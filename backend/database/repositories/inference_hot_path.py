"""Low-overhead SQLAlchemy Core hot path for authenticated inference.

Design guarantees:
- Uses parameterized SQLAlchemy Core ``text()`` queries directly on an
  ``AsyncConnection`` — zero ``AsyncSession``, zero ORM hydration, zero
  ``autoflush``, zero unnecessary ``COMMIT`` on pure read requests.
- Preserves EVERY security and consistency check live against PostgreSQL:
  - Constant-time API key digest verification
  - Immediate revocation, expiration, disabled-owner, role, and scope checks
  - Live model ownership, visibility, archival status
  - Live version status and archival status
  - Live deployment observed state and routing pointer
  - Live exact-config validation evidence (including newly inserted failures)
- Caches ONLY immutable version/artifact schema descriptors in
  ``ImmutableMetadataCache``.
- Debounces ``api_keys.last_used_at`` with an atomic conditional ``UPDATE``
  (zero row locks, zero WAL bloat on hot API keys).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

from engine.runtime.precision import (
    ArtifactBatchValidationSnapshot,
    extract_normalization_config,
    format_execution_config_signature,
)
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from backend.auth.api_keys import parse_api_key_public_id, verify_api_key_digest
from backend.auth.permissions import AuthenticatedPrincipal, Permission, Role
from backend.auth.service import AuthConfig, AuthError
from backend.auth.tokens import TokenError, decode_access_token
from backend.core.profiling import get_active_stage_record, time_stage
from backend.deployments.contracts import DeploymentConfig
from backend.services.metadata_cache import (
    ImmutableArtifactDescriptor,
    ImmutableMetadataCache,
)

_VALID_PERMISSION_VALUES: frozenset[str] = frozenset(p.value for p in Permission)

_SQL_API_KEY_WITH_OWNER_PG = """
    SELECT k.id, k.user_id, k.key_digest, k.scopes,
           k.expires_at, k.revoked_at, k.last_used_at,
           u.email, u.display_name, u.role, u.is_active
    FROM api_keys k
    JOIN users u ON u.id = k.user_id
    WHERE k.public_id = $1
"""

_SQL_UPDATE_API_KEY_LAST_USED_PG = """
    UPDATE api_keys
    SET last_used_at = $2
    WHERE id = $1
      AND (last_used_at IS NULL OR last_used_at < $3)
"""

_SQL_USER_BY_ID_PG = """
    SELECT id, email, display_name, role, is_active
    FROM users
    WHERE id = $1
"""

_SQL_ACTIVE_ROUTE_CONTEXT_PG = """
    SELECT m.id AS model_id,
           m.normalized_name,
           m.architecture,
           m.owner_user_id,
           m.visibility,
           m.archived_at AS model_archived_at,
           r.active_deployment_id,
           d.id AS dep_id,
           d.model_version_id,
           d.artifact_id,
           d.artifact_sha256,
           d.backend,
           d.backend_version,
           d.device_type,
           d.device_identity,
           d.precision,
           d.validation_policy_version,
           d.deployment_config,
           d.runtime_instance_key,
           d.observed_state,
           v.version,
           v.framework,
           v.status AS version_status,
           v.archived_at AS version_archived_at,
           v.input_schema,
           v.output_schema,
           v.model_metadata,
           a.artifact_format,
           a.sha256_digest,
           a.size_bytes,
           (
               SELECT COALESCE(
                   array_agg(
                       vr.batch_size || '|' || vr.validation_status || '|' || vr.input_signature
                   ),
                   ARRAY[]::text[]
               )
               FROM validation_records vr
               WHERE vr.artifact_id = a.id
                 AND vr.artifact_digest = a.sha256_digest
                 AND vr.backend = d.backend
                 AND vr.backend_version = d.backend_version
                 AND vr.device_type = d.device_type
                 AND (
                     (d.device_type = 'cpu' AND btrim(COALESCE(d.device_identity, '')) = '')
                     OR vr.device_hardware_identity = btrim(d.device_identity)
                 )
                 AND vr.precision = d.precision
                 AND vr.validation_policy_version = d.validation_policy_version
           ) AS validation_entries
    FROM models m
    LEFT JOIN model_routing r ON r.model_id = m.id
    LEFT JOIN deployments d ON d.id = r.active_deployment_id
    LEFT JOIN model_versions v ON v.id = d.model_version_id
    LEFT JOIN model_artifacts a ON a.id = d.artifact_id
    WHERE m.id = $1
"""

_SQL_DEPLOYMENT_CONTEXT_PG = """
    SELECT m.id AS model_id,
           m.normalized_name,
           m.architecture,
           m.owner_user_id,
           m.visibility,
           m.archived_at AS model_archived_at,
           d.id AS dep_id,
           d.model_id AS dep_model_id,
           d.model_version_id,
           d.artifact_id,
           d.artifact_sha256,
           d.backend,
           d.backend_version,
           d.device_type,
           d.device_identity,
           d.precision,
           d.validation_policy_version,
           d.deployment_config,
           d.runtime_instance_key,
           d.observed_state,
           v.version,
           v.framework,
           v.status AS version_status,
           v.archived_at AS version_archived_at,
           v.input_schema,
           v.output_schema,
           v.model_metadata,
           a.artifact_format,
           a.sha256_digest,
           a.size_bytes,
           (
               SELECT COALESCE(
                   array_agg(
                       vr.batch_size || '|' || vr.validation_status || '|' || vr.input_signature
                   ),
                   ARRAY[]::text[]
               )
               FROM validation_records vr
               WHERE vr.artifact_id = a.id
                 AND vr.artifact_digest = a.sha256_digest
                 AND vr.backend = d.backend
                 AND vr.backend_version = d.backend_version
                 AND vr.device_type = d.device_type
                 AND (
                     (d.device_type = 'cpu' AND btrim(COALESCE(d.device_identity, '')) = '')
                     OR vr.device_hardware_identity = btrim(d.device_identity)
                 )
                 AND vr.precision = d.precision
                 AND vr.validation_policy_version = d.validation_policy_version
           ) AS validation_entries
    FROM models m
    LEFT JOIN deployments d ON d.id = $2 AND d.model_id = m.id
    LEFT JOIN model_versions v ON v.id = d.model_version_id
    LEFT JOIN model_artifacts a ON a.id = d.artifact_id
    WHERE m.id = $1
"""

_SQL_API_KEY_ACTIVE_ROUTE_PG = """
    SELECT k.id AS key_id, k.user_id, k.key_digest, k.scopes,
           k.expires_at, k.revoked_at, k.last_used_at,
           u.email, u.display_name, u.role, u.is_active,
           m.id AS model_id,
           m.normalized_name,
           m.architecture,
           m.owner_user_id,
           m.visibility,
           m.archived_at AS model_archived_at,
           r.active_deployment_id,
           d.id AS dep_id,
           d.model_version_id,
           d.artifact_id,
           d.artifact_sha256,
           d.backend,
           d.backend_version,
           d.device_type,
           d.device_identity,
           d.precision,
           d.validation_policy_version,
           d.deployment_config,
           d.runtime_instance_key,
           d.observed_state,
           v.version,
           v.framework,
           v.status AS version_status,
           v.archived_at AS version_archived_at,
           v.input_schema,
           v.output_schema,
           v.model_metadata,
           a.artifact_format,
           a.sha256_digest,
           a.size_bytes,
           (
               SELECT COALESCE(
                   array_agg(
                       vr.batch_size || '|' || vr.validation_status || '|' || vr.input_signature
                   ),
                   ARRAY[]::text[]
               )
               FROM validation_records vr
               WHERE vr.artifact_id = a.id
                 AND vr.artifact_digest = a.sha256_digest
                 AND vr.backend = d.backend
                 AND vr.backend_version = d.backend_version
                 AND vr.device_type = d.device_type
                 AND (
                     (d.device_type = 'cpu' AND btrim(COALESCE(d.device_identity, '')) = '')
                     OR vr.device_hardware_identity = btrim(d.device_identity)
                 )
                 AND vr.precision = d.precision
                 AND vr.validation_policy_version = d.validation_policy_version
           ) AS validation_entries
    FROM api_keys k
    JOIN users u ON u.id = k.user_id
    LEFT JOIN models m ON m.id = $2
    LEFT JOIN model_routing r ON r.model_id = m.id
    LEFT JOIN deployments d ON d.id = r.active_deployment_id
    LEFT JOIN model_versions v ON v.id = d.model_version_id
    LEFT JOIN model_artifacts a ON a.id = d.artifact_id
    WHERE k.public_id = $1
"""

_SQL_API_KEY_DEPLOYMENT_PG = """
    SELECT k.id AS key_id, k.user_id, k.key_digest, k.scopes,
           k.expires_at, k.revoked_at, k.last_used_at,
           u.email, u.display_name, u.role, u.is_active,
           m.id AS model_id,
           m.normalized_name,
           m.architecture,
           m.owner_user_id,
           m.visibility,
           m.archived_at AS model_archived_at,
           d.id AS dep_id,
           d.model_id AS dep_model_id,
           d.model_version_id,
           d.artifact_id,
           d.artifact_sha256,
           d.backend,
           d.backend_version,
           d.device_type,
           d.device_identity,
           d.precision,
           d.validation_policy_version,
           d.deployment_config,
           d.runtime_instance_key,
           d.observed_state,
           v.version,
           v.framework,
           v.status AS version_status,
           v.archived_at AS version_archived_at,
           v.input_schema,
           v.output_schema,
           v.model_metadata,
           a.artifact_format,
           a.sha256_digest,
           a.size_bytes,
           (
               SELECT COALESCE(
                   array_agg(
                       vr.batch_size || '|' || vr.validation_status || '|' || vr.input_signature
                   ),
                   ARRAY[]::text[]
               )
               FROM validation_records vr
               WHERE vr.artifact_id = a.id
                 AND vr.artifact_digest = a.sha256_digest
                 AND vr.backend = d.backend
                 AND vr.backend_version = d.backend_version
                 AND vr.device_type = d.device_type
                 AND (
                     (d.device_type = 'cpu' AND btrim(COALESCE(d.device_identity, '')) = '')
                     OR vr.device_hardware_identity = btrim(d.device_identity)
                 )
                 AND vr.precision = d.precision
                 AND vr.validation_policy_version = d.validation_policy_version
           ) AS validation_entries
    FROM api_keys k
    JOIN users u ON u.id = k.user_id
    LEFT JOIN models m ON m.id = $2
    LEFT JOIN deployments d ON d.id = $3 AND d.model_id = m.id
    LEFT JOIN model_versions v ON v.id = d.model_version_id
    LEFT JOIN model_artifacts a ON a.id = d.artifact_id
    WHERE k.public_id = $1
"""

_SQL_USER_ACTIVE_ROUTE_PG = """
    SELECT u.id AS user_id, u.email, u.display_name, u.role, u.is_active,
           m.id AS model_id,
           m.normalized_name,
           m.architecture,
           m.owner_user_id,
           m.visibility,
           m.archived_at AS model_archived_at,
           r.active_deployment_id,
           d.id AS dep_id,
           d.model_version_id,
           d.artifact_id,
           d.artifact_sha256,
           d.backend,
           d.backend_version,
           d.device_type,
           d.device_identity,
           d.precision,
           d.validation_policy_version,
           d.deployment_config,
           d.runtime_instance_key,
           d.observed_state,
           v.version,
           v.framework,
           v.status AS version_status,
           v.archived_at AS version_archived_at,
           v.input_schema,
           v.output_schema,
           v.model_metadata,
           a.artifact_format,
           a.sha256_digest,
           a.size_bytes,
           (
               SELECT COALESCE(
                   array_agg(
                       vr.batch_size || '|' || vr.validation_status || '|' || vr.input_signature
                   ),
                   ARRAY[]::text[]
               )
               FROM validation_records vr
               WHERE vr.artifact_id = a.id
                 AND vr.artifact_digest = a.sha256_digest
                 AND vr.backend = d.backend
                 AND vr.backend_version = d.backend_version
                 AND vr.device_type = d.device_type
                 AND (
                     (d.device_type = 'cpu' AND btrim(COALESCE(d.device_identity, '')) = '')
                     OR vr.device_hardware_identity = btrim(d.device_identity)
                 )
                 AND vr.precision = d.precision
                 AND vr.validation_policy_version = d.validation_policy_version
           ) AS validation_entries
    FROM users u
    LEFT JOIN models m ON m.id = $2
    LEFT JOIN model_routing r ON r.model_id = m.id
    LEFT JOIN deployments d ON d.id = r.active_deployment_id
    LEFT JOIN model_versions v ON v.id = d.model_version_id
    LEFT JOIN model_artifacts a ON a.id = d.artifact_id
    WHERE u.id = $1
"""

_SQL_USER_DEPLOYMENT_PG = """
    SELECT u.id AS user_id, u.email, u.display_name, u.role, u.is_active,
           m.id AS model_id,
           m.normalized_name,
           m.architecture,
           m.owner_user_id,
           m.visibility,
           m.archived_at AS model_archived_at,
           d.id AS dep_id,
           d.model_id AS dep_model_id,
           d.model_version_id,
           d.artifact_id,
           d.artifact_sha256,
           d.backend,
           d.backend_version,
           d.device_type,
           d.device_identity,
           d.precision,
           d.validation_policy_version,
           d.deployment_config,
           d.runtime_instance_key,
           d.observed_state,
           v.version,
           v.framework,
           v.status AS version_status,
           v.archived_at AS version_archived_at,
           v.input_schema,
           v.output_schema,
           v.model_metadata,
           a.artifact_format,
           a.sha256_digest,
           a.size_bytes,
           (
               SELECT COALESCE(
                   array_agg(
                       vr.batch_size || '|' || vr.validation_status || '|' || vr.input_signature
                   ),
                   ARRAY[]::text[]
               )
               FROM validation_records vr
               WHERE vr.artifact_id = a.id
                 AND vr.artifact_digest = a.sha256_digest
                 AND vr.backend = d.backend
                 AND vr.backend_version = d.backend_version
                 AND vr.device_type = d.device_type
                 AND (
                     (d.device_type = 'cpu' AND btrim(COALESCE(d.device_identity, '')) = '')
                     OR vr.device_hardware_identity = btrim(d.device_identity)
                 )
                 AND vr.precision = d.precision
                 AND vr.validation_policy_version = d.validation_policy_version
           ) AS validation_entries
    FROM users u
    LEFT JOIN models m ON m.id = $2
    LEFT JOIN deployments d ON d.id = $3 AND d.model_id = m.id
    LEFT JOIN model_versions v ON v.id = d.model_version_id
    LEFT JOIN model_artifacts a ON a.id = d.artifact_id
    WHERE u.id = $1
"""


def _decode_json_field(val: Any, default: Any) -> Any:
    if val is None:
        return default
    if isinstance(val, str):
        return json.loads(val)
    return val


async def _get_asyncpg_driver_conn(conn: AsyncConnection) -> Any | None:
    """Return raw ``asyncpg.Connection`` when pooled under SQLAlchemy asyncpg."""
    try:
        raw = await conn.get_raw_connection()
        drv = getattr(raw, "driver_connection", None)
        if drv is not None and hasattr(drv, "fetchrow") and not conn.in_transaction():
            return drv
    except Exception:
        return None
    return None


async def _raw_fetchrow(drv: Any, sql: str, *args: Any) -> dict[str, Any] | None:
    """Execute one autocommit ``asyncpg.fetchrow`` with zero greenlet/tx overhead."""
    rec = get_active_stage_record()
    t0 = time.perf_counter() if rec is not None else 0.0
    row = await drv.fetchrow(sql, *args)
    if rec is not None:
        rec.record_sql((time.perf_counter() - t0) * 1000.0)
    return dict(row) if row is not None else None


async def _raw_execute_update(drv: Any, sql: str, *args: Any) -> bool:
    rec = get_active_stage_record()
    t0 = time.perf_counter() if rec is not None else 0.0
    status: str = await drv.execute(sql, *args)
    if rec is not None:
        rec.record_sql((time.perf_counter() - t0) * 1000.0)
    return status.endswith(" 1")


_SQL_API_KEY_WITH_OWNER = text(
    """
    SELECT k.id, k.user_id, k.key_digest, k.scopes,
           k.expires_at, k.revoked_at, k.last_used_at,
           u.email, u.display_name, u.role, u.is_active
    FROM api_keys k
    JOIN users u ON u.id = k.user_id
    WHERE k.public_id = :public_id
    """
)

_SQL_UPDATE_API_KEY_LAST_USED = text(
    """
    UPDATE api_keys
    SET last_used_at = :now
    WHERE id = :key_id
      AND (last_used_at IS NULL OR last_used_at < :cutoff)
    """
)

_SQL_USER_BY_ID = text(
    """
    SELECT id, email, display_name, role, is_active
    FROM users
    WHERE id = :user_id
    """
)

_SQL_ACTIVE_ROUTE_CONTEXT = text(
    """
    SELECT m.id AS model_id,
           m.normalized_name,
           m.architecture,
           m.owner_user_id,
           m.visibility,
           m.archived_at AS model_archived_at,
           r.active_deployment_id,
           d.id AS dep_id,
           d.model_version_id,
           d.artifact_id,
           d.artifact_sha256,
           d.backend,
           d.backend_version,
           d.device_type,
           d.device_identity,
           d.precision,
           d.validation_policy_version,
           d.deployment_config,
           d.runtime_instance_key,
           d.observed_state,
           v.version,
           v.framework,
           v.status AS version_status,
           v.archived_at AS version_archived_at,
           v.input_schema,
           v.output_schema,
           v.model_metadata,
           a.artifact_format,
           a.sha256_digest,
           a.size_bytes,
           (
               SELECT COALESCE(
                   array_agg(
                       vr.batch_size || '|' || vr.validation_status || '|' || vr.input_signature
                   ),
                   ARRAY[]::text[]
               )
               FROM validation_records vr
               WHERE vr.artifact_id = a.id
                 AND vr.artifact_digest = a.sha256_digest
                 AND vr.backend = d.backend
                 AND vr.backend_version = d.backend_version
                 AND vr.device_type = d.device_type
                 AND (
                     (d.device_type = 'cpu' AND btrim(COALESCE(d.device_identity, '')) = '')
                     OR vr.device_hardware_identity = btrim(d.device_identity)
                 )
                 AND vr.precision = d.precision
                 AND vr.validation_policy_version = d.validation_policy_version
           ) AS validation_entries
    FROM models m
    LEFT JOIN model_routing r ON r.model_id = m.id
    LEFT JOIN deployments d ON d.id = r.active_deployment_id
    LEFT JOIN model_versions v ON v.id = d.model_version_id
    LEFT JOIN model_artifacts a ON a.id = d.artifact_id
    WHERE m.id = :model_id
    """
)

_SQL_DEPLOYMENT_CONTEXT = text(
    """
    SELECT m.id AS model_id,
           m.normalized_name,
           m.architecture,
           m.owner_user_id,
           m.visibility,
           m.archived_at AS model_archived_at,
           d.id AS dep_id,
           d.model_id AS dep_model_id,
           d.model_version_id,
           d.artifact_id,
           d.artifact_sha256,
           d.backend,
           d.backend_version,
           d.device_type,
           d.device_identity,
           d.precision,
           d.validation_policy_version,
           d.deployment_config,
           d.runtime_instance_key,
           d.observed_state,
           v.version,
           v.framework,
           v.status AS version_status,
           v.archived_at AS version_archived_at,
           v.input_schema,
           v.output_schema,
           v.model_metadata,
           a.artifact_format,
           a.sha256_digest,
           a.size_bytes,
           (
               SELECT COALESCE(
                   array_agg(
                       vr.batch_size || '|' || vr.validation_status || '|' || vr.input_signature
                   ),
                   ARRAY[]::text[]
               )
               FROM validation_records vr
               WHERE vr.artifact_id = a.id
                 AND vr.artifact_digest = a.sha256_digest
                 AND vr.backend = d.backend
                 AND vr.backend_version = d.backend_version
                 AND vr.device_type = d.device_type
                 AND (
                     (d.device_type = 'cpu' AND btrim(COALESCE(d.device_identity, '')) = '')
                     OR vr.device_hardware_identity = btrim(d.device_identity)
                 )
                 AND vr.precision = d.precision
                 AND vr.validation_policy_version = d.validation_policy_version
           ) AS validation_entries
    FROM models m
    LEFT JOIN deployments d ON d.id = :deployment_id AND d.model_id = m.id
    LEFT JOIN model_versions v ON v.id = d.model_version_id
    LEFT JOIN model_artifacts a ON a.id = d.artifact_id
    WHERE m.id = :model_id
    """
)

_SQL_EXACT_VALIDATION_ROWS = text(
    """
    SELECT batch_size, validation_status
    FROM validation_records
    WHERE artifact_id = :artifact_id
      AND artifact_digest = :artifact_digest
      AND backend = :backend
      AND backend_version = :backend_version
      AND device_type = :device_type
      AND device_hardware_identity = :device_hardware_identity
      AND precision = :precision
      AND input_signature = :input_signature
      AND validation_policy_version = :validation_policy_version
    """
)

_SQL_EXACT_VALIDATION_ROWS_ANY_CPU_HW = text(
    """
    SELECT batch_size, validation_status
    FROM validation_records
    WHERE artifact_id = :artifact_id
      AND artifact_digest = :artifact_digest
      AND backend = :backend
      AND backend_version = :backend_version
      AND device_type = :device_type
      AND precision = :precision
      AND input_signature = :input_signature
      AND validation_policy_version = :validation_policy_version
    """
)


@dataclass(frozen=True)
class HotInferenceContext:
    """Authoritative live state + immutable descriptor materialized in 1-2 Core queries."""

    model_id: UUID
    normalized_name: str
    architecture: str
    owner_user_id: UUID | None
    visibility: str
    model_archived_at: datetime | None
    deployment_id: UUID
    runtime_instance_id: str
    observed_state: str
    version_id: UUID
    version: str
    version_status: str
    version_archived_at: datetime | None
    artifact_id: UUID
    artifact_sha256: str
    backend: str
    backend_version: str
    device_type: str
    device_identity: str
    precision: str
    validation_policy_version: str
    expected_exec_sig: str
    validation_snapshot: ArtifactBatchValidationSnapshot
    descriptor: ImmutableArtifactDescriptor


async def authenticate_api_key_core(
    conn: AsyncConnection,
    plaintext_key: str,
    *,
    debounce_s: int = 60,
) -> tuple[AuthenticatedPrincipal, bool]:
    """Authenticate an API key in ONE SQL JOIN; returns ``(principal, did_write)``."""
    public_id = parse_api_key_public_id(plaintext_key)
    if public_id is None:
        raise AuthError("invalid_api_key", "Invalid API key.", 401)

    with time_stage("auth_api_key_lookup_ms"):
        drv = await _get_asyncpg_driver_conn(conn)
        if drv is not None:
            row = await _raw_fetchrow(drv, _SQL_API_KEY_WITH_OWNER_PG, public_id)
        else:
            row_sa = (
                (await conn.execute(_SQL_API_KEY_WITH_OWNER, {"public_id": public_id}))
                .mappings()
                .first()
            )
            row = dict(row_sa) if row_sa is not None else None

    with time_stage("auth_verify_ms"):
        valid = row is not None and verify_api_key_digest(plaintext_key, str(row["key_digest"]))
    if row is None or not valid:
        raise AuthError("invalid_api_key", "Invalid API key.", 401)

    if row["revoked_at"] is not None:
        raise AuthError("api_key_revoked", "API key has been revoked.", 401)

    now = datetime.now(tz=UTC)
    expires_at = row["expires_at"]
    if expires_at is not None and expires_at <= now:
        raise AuthError("api_key_expired", "API key has expired.", 401)

    if not bool(row["is_active"]):
        raise AuthError("unauthorized", "API key owner account is inactive.", 401)

    did_write = False
    last_used_at = row["last_used_at"]
    should_update = debounce_s <= 0 or (
        last_used_at is None or (now - last_used_at) >= timedelta(seconds=debounce_s)
    )
    if should_update:
        cutoff = (
            now - timedelta(seconds=max(0, debounce_s))
            if debounce_s > 0
            else now + timedelta(seconds=1)
        )
        with time_stage("auth_last_used_update_ms"):
            if drv is not None:
                # Autocommit UPDATE commits immediately inside PostgreSQL; leave
                # did_write=False so the caller does not issue a redundant COMMIT.
                await _raw_execute_update(
                    drv, _SQL_UPDATE_API_KEY_LAST_USED_PG, row["id"], now, cutoff
                )
            else:
                res = await conn.execute(
                    _SQL_UPDATE_API_KEY_LAST_USED,
                    {"key_id": row["id"], "now": now, "cutoff": cutoff},
                )
                did_write = bool(res.rowcount)

    raw_scopes = _decode_json_field(row["scopes"], [])
    valid_scopes = frozenset(Permission(s) for s in raw_scopes if s in _VALID_PERMISSION_VALUES)
    principal = AuthenticatedPrincipal(
        user_id=row["user_id"],
        email=str(row["email"]),
        display_name=str(row["display_name"]),
        role=Role(str(row["role"])),
        auth_method="api_key",
        api_key_id=row["id"],
        scopes=valid_scopes,
    )
    return principal, did_write


async def authenticate_jwt_core(
    conn: AsyncConnection,
    token: str,
    cfg: AuthConfig,
) -> AuthenticatedPrincipal:
    """Validate JWT and check live user status/role in ONE SQL PK query."""
    with time_stage("auth_jwt_ms"):
        try:
            claims = decode_access_token(
                token,
                secret=cfg.jwt_secret,
                issuer=cfg.jwt_issuer,
                audience=cfg.jwt_audience,
            )
        except TokenError as exc:
            raise AuthError("invalid_token", str(exc), 401) from exc

    with time_stage("auth_owner_lookup_ms"):
        drv = await _get_asyncpg_driver_conn(conn)
        if drv is not None:
            row = await _raw_fetchrow(drv, _SQL_USER_BY_ID_PG, claims.user_id)
        else:
            row_sa = (
                (await conn.execute(_SQL_USER_BY_ID, {"user_id": claims.user_id}))
                .mappings()
                .first()
            )
            row = dict(row_sa) if row_sa is not None else None
    if row is None or not bool(row["is_active"]):
        raise AuthError("unauthorized", "Authentication required.", 401)

    return AuthenticatedPrincipal(
        user_id=row["id"],
        email=str(row["email"]),
        display_name=str(row["display_name"]),
        role=Role(str(row["role"])),
        auth_method="jwt",
    )


def _build_descriptor_from_row(
    data: dict[str, Any],
    *,
    model_id: UUID,
    metadata_cache: ImmutableMetadataCache | None,
) -> ImmutableArtifactDescriptor | None:
    if data.get("deployment_config") is not None:
        data["deployment_config"] = _decode_json_field(data["deployment_config"], {})
    if (
        data.get("dep_id") is None
        or data.get("model_version_id") is None
        or data.get("artifact_id") is None
    ):
        return None

    ver_id: UUID = data["model_version_id"]
    art_id: UUID = data["artifact_id"]
    art_sha = str(data["sha256_digest"]).lower()
    rec = get_active_stage_record()
    if metadata_cache is not None:
        key = metadata_cache.make_key(ver_id, art_id, art_sha)
        cached = metadata_cache.get(key)
        if cached is not None:
            if rec is not None:
                rec.metadata_cache_hit = True
            return cached
        desc = ImmutableArtifactDescriptor(
            model_id=model_id,
            version_id=ver_id,
            version=str(data["version"]),
            framework=str(data["framework"]),
            input_schema=dict(_decode_json_field(data["input_schema"], {})),
            output_schema=dict(_decode_json_field(data["output_schema"], {})),
            artifact_id=art_id,
            artifact_format=str(data["artifact_format"]),
            sha256_digest=art_sha,
            size_bytes=int(data["size_bytes"]),
            model_metadata=dict(_decode_json_field(data.get("model_metadata"), {})),
        )
        metadata_cache.put(key, desc)
        if rec is not None:
            rec.metadata_cache_hit = False
        return desc
    return ImmutableArtifactDescriptor(
        model_id=model_id,
        version_id=ver_id,
        version=str(data["version"]),
        framework=str(data["framework"]),
        input_schema=dict(_decode_json_field(data["input_schema"], {})),
        output_schema=dict(_decode_json_field(data["output_schema"], {})),
        artifact_id=art_id,
        artifact_format=str(data["artifact_format"]),
        sha256_digest=art_sha,
        size_bytes=int(data["size_bytes"]),
        model_metadata=dict(_decode_json_field(data.get("model_metadata"), {})),
    )


async def authenticate_and_fetch_context_pg(
    conn: AsyncConnection,
    *,
    raw_api_key: str | None,
    bearer_token: str | None,
    auth_cfg: AuthConfig,
    debounce_s: int,
    model_id: UUID,
    deployment_id: UUID | None,
) -> tuple[AuthenticatedPrincipal, dict[str, Any] | None] | None:
    """Single-round-trip asyncpg autocommit auth + live model/validation context.

    Returns ``None`` when the connection is not a non-transactional asyncpg
    driver connection so the caller cleanly falls back to the SQLAlchemy Core path.
    All authentication checks run before any model/deployment columns are exposed.
    """
    drv = await _get_asyncpg_driver_conn(conn)
    if drv is None:
        return None

    if raw_api_key:
        public_id = parse_api_key_public_id(raw_api_key)
        if public_id is None:
            raise AuthError("invalid_api_key", "Invalid API key.", 401)
        with time_stage("auth_api_key_lookup_ms"):
            if deployment_id is not None:
                row = await _raw_fetchrow(
                    drv, _SQL_API_KEY_DEPLOYMENT_PG, public_id, model_id, deployment_id
                )
            else:
                row = await _raw_fetchrow(drv, _SQL_API_KEY_ACTIVE_ROUTE_PG, public_id, model_id)
        with time_stage("auth_verify_ms"):
            valid = row is not None and verify_api_key_digest(raw_api_key, str(row["key_digest"]))
        if row is None or not valid:
            raise AuthError("invalid_api_key", "Invalid API key.", 401)
        if row["revoked_at"] is not None:
            raise AuthError("api_key_revoked", "API key has been revoked.", 401)
        now = datetime.now(tz=UTC)
        expires_at = row["expires_at"]
        if expires_at is not None and expires_at <= now:
            raise AuthError("api_key_expired", "API key has expired.", 401)
        if not bool(row["is_active"]):
            raise AuthError("unauthorized", "API key owner account is inactive.", 401)
        last_used_at = row["last_used_at"]
        should_update = debounce_s <= 0 or (
            last_used_at is None or (now - last_used_at) >= timedelta(seconds=debounce_s)
        )
        if should_update:
            cutoff = (
                now - timedelta(seconds=max(0, debounce_s))
                if debounce_s > 0
                else now + timedelta(seconds=1)
            )
            with time_stage("auth_last_used_update_ms"):
                await _raw_execute_update(
                    drv, _SQL_UPDATE_API_KEY_LAST_USED_PG, row["key_id"], now, cutoff
                )
        raw_scopes = _decode_json_field(row["scopes"], [])
        valid_scopes = frozenset(Permission(s) for s in raw_scopes if s in _VALID_PERMISSION_VALUES)
        principal = AuthenticatedPrincipal(
            user_id=row["user_id"],
            email=str(row["email"]),
            display_name=str(row["display_name"]),
            role=Role(str(row["role"])),
            auth_method="api_key",
            api_key_id=row["key_id"],
            scopes=valid_scopes,
        )
        return principal, (row if row.get("model_id") is not None else None)

    if bearer_token:
        with time_stage("auth_jwt_ms"):
            try:
                claims = decode_access_token(
                    bearer_token,
                    secret=auth_cfg.jwt_secret,
                    issuer=auth_cfg.jwt_issuer,
                    audience=auth_cfg.jwt_audience,
                )
            except TokenError as exc:
                raise AuthError("invalid_token", str(exc), 401) from exc
        with time_stage("auth_owner_lookup_ms"):
            if deployment_id is not None:
                row = await _raw_fetchrow(
                    drv, _SQL_USER_DEPLOYMENT_PG, claims.user_id, model_id, deployment_id
                )
            else:
                row = await _raw_fetchrow(drv, _SQL_USER_ACTIVE_ROUTE_PG, claims.user_id, model_id)
        if row is None or not bool(row["is_active"]):
            raise AuthError("unauthorized", "Authentication required.", 401)
        principal = AuthenticatedPrincipal(
            user_id=row["user_id"],
            email=str(row["email"]),
            display_name=str(row["display_name"]),
            role=Role(str(row["role"])),
            auth_method="jwt",
        )
        return principal, (row if row.get("model_id") is not None else None)

    return None


def materialize_descriptor_from_context_row(
    data: dict[str, Any] | None,
    *,
    model_id: UUID,
    metadata_cache: ImmutableMetadataCache | None = None,
) -> ImmutableArtifactDescriptor | None:
    """Resolve immutable descriptor from an already-fetched context row dict."""
    if data is None:
        return None
    return _build_descriptor_from_row(data, model_id=model_id, metadata_cache=metadata_cache)


async def fetch_active_or_deployed_context_core(
    conn: AsyncConnection,
    *,
    model_id: UUID,
    deployment_id: UUID | None,
    metadata_cache: ImmutableMetadataCache | None = None,
) -> tuple[dict[str, Any] | None, ImmutableArtifactDescriptor | None]:
    """Fetch live model/route/deployment/version/artifact state in ONE SQL JOIN.

    Returns ``(row_dict_or_none, descriptor_or_none)``. Returns ``(None, None)``
    if the model itself does not exist.
    """
    sql = _SQL_DEPLOYMENT_CONTEXT if deployment_id is not None else _SQL_ACTIVE_ROUTE_CONTEXT
    params: dict[str, Any] = {"model_id": model_id}
    if deployment_id is not None:
        params["deployment_id"] = deployment_id
    with time_stage("model_lookup_ms"):
        drv = await _get_asyncpg_driver_conn(conn)
        if drv is not None:
            if deployment_id is not None:
                data_opt = await _raw_fetchrow(
                    drv, _SQL_DEPLOYMENT_CONTEXT_PG, model_id, deployment_id
                )
            else:
                data_opt = await _raw_fetchrow(drv, _SQL_ACTIVE_ROUTE_CONTEXT_PG, model_id)
            if data_opt is None:
                return None, None
            data = data_opt
        else:
            row = (await conn.execute(sql, params)).mappings().first()
            if row is None:
                return None, None
            data = dict(row)
    desc = _build_descriptor_from_row(data, model_id=model_id, metadata_cache=metadata_cache)
    return data, desc


def build_validation_snapshot_from_entries(
    *,
    data: dict[str, Any],
    descriptor: ImmutableArtifactDescriptor,
) -> tuple[str, ArtifactBatchValidationSnapshot]:
    """Build live exact-config validation snapshot from folded SQL ``validation_entries``."""
    in_shape = tuple(int(d) for d in descriptor.input_schema["shape"])
    in_dtype = str(descriptor.input_schema.get("dtype", "float32"))
    base_sig = f"({','.join(str(d) for d in in_shape)}):{in_dtype}"
    dep_cfg = DeploymentConfig.from_dict(data.get("deployment_config") or {})
    backend = str(data["backend"])
    backend_version = str(data["backend_version"])
    device_type = str(data["device_type"])
    hw_id = str(data.get("device_identity") or "").strip()
    precision = str(data["precision"])
    policy_version = str(data["validation_policy_version"])
    norm_in, norm_mean, norm_std = extract_normalization_config(descriptor.model_metadata)
    sig = format_execution_config_signature(
        input_signature=base_sig,
        backend=backend,
        device_type=device_type,
        allow_tf32=dep_cfg.allow_tf32,
        onnx_graph_opt_level=dep_cfg.onnx_graph_opt_level,
        onnx_enable_io_binding=dep_cfg.onnx_enable_io_binding,
        onnx_cudnn_conv_algo_search=dep_cfg.onnx_cudnn_conv_algo_search,
        trt_engine_sha256=descriptor.sha256_digest,
        trt_profile_id=dep_cfg.trt_profile_id,
        trt_builder_opt_level=dep_cfg.trt_builder_opt_level,
        trt_fp16_io=dep_cfg.trt_fp16_io,
        normalize_input=norm_in,
        input_mean=norm_mean,
        input_std=norm_std,
    )

    passed: set[int] = set()
    failed: set[int] = set()
    if not (device_type == "cuda" and not hw_id):
        raw_entries = data.get("validation_entries") or []
        for entry in raw_entries:
            parts = str(entry).split("|", 2)
            if len(parts) != 3:
                continue
            bs_str, val_status, entry_sig = parts
            if entry_sig != sig:
                continue
            bs_int = int(bs_str)
            if val_status == "validated_pass":
                passed.add(bs_int)
            elif val_status == "validated_fail":
                failed.add(bs_int)

    passed -= failed
    snapshot = ArtifactBatchValidationSnapshot(
        model_id=str(data["normalized_name"]),
        model_version=descriptor.version,
        artifact_id=str(descriptor.artifact_id),
        artifact_sha256=descriptor.sha256_digest,
        backend=backend,
        backend_version=backend_version,
        device_type=device_type,
        device_hardware_identity=hw_id,
        precision=precision,
        input_signature=sig,
        policy_version=policy_version,
        passed_batch_sizes=frozenset(passed),
        failed_batch_sizes=frozenset(failed),
    )
    return sig, snapshot


async def fetch_exact_validation_snapshot_core(
    conn: AsyncConnection,
    *,
    data: dict[str, Any],
    descriptor: ImmutableArtifactDescriptor,
) -> tuple[str, ArtifactBatchValidationSnapshot]:
    """Fetch exact-config validation eligibility live from ``validation_records``."""
    if "validation_entries" in data:
        with time_stage("validation_lookup_ms"):
            return build_validation_snapshot_from_entries(data=data, descriptor=descriptor)
    in_shape = tuple(int(d) for d in descriptor.input_schema["shape"])
    in_dtype = str(descriptor.input_schema.get("dtype", "float32"))
    base_sig = f"({','.join(str(d) for d in in_shape)}):{in_dtype}"
    dep_cfg = DeploymentConfig.from_dict(data.get("deployment_config") or {})
    backend = str(data["backend"])
    backend_version = str(data["backend_version"])
    device_type = str(data["device_type"])
    hw_id = str(data.get("device_identity") or "").strip()
    precision = str(data["precision"])
    policy_version = str(data["validation_policy_version"])
    norm_in, norm_mean, norm_std = extract_normalization_config(descriptor.model_metadata)
    sig = format_execution_config_signature(
        input_signature=base_sig,
        backend=backend,
        device_type=device_type,
        allow_tf32=dep_cfg.allow_tf32,
        onnx_graph_opt_level=dep_cfg.onnx_graph_opt_level,
        onnx_enable_io_binding=dep_cfg.onnx_enable_io_binding,
        onnx_cudnn_conv_algo_search=dep_cfg.onnx_cudnn_conv_algo_search,
        trt_engine_sha256=descriptor.sha256_digest,
        trt_profile_id=dep_cfg.trt_profile_id,
        trt_builder_opt_level=dep_cfg.trt_builder_opt_level,
        trt_fp16_io=dep_cfg.trt_fp16_io,
        normalize_input=norm_in,
        input_mean=norm_mean,
        input_std=norm_std,
    )

    passed: set[int] = set()
    failed: set[int] = set()
    if not (device_type == "cuda" and not hw_id):
        params: dict[str, Any] = {
            "artifact_id": descriptor.artifact_id,
            "artifact_digest": descriptor.sha256_digest,
            "backend": backend,
            "backend_version": backend_version,
            "device_type": device_type,
            "precision": precision,
            "input_signature": sig,
            "validation_policy_version": policy_version,
        }
        if hw_id:
            params["device_hardware_identity"] = hw_id
            val_sql = _SQL_EXACT_VALIDATION_ROWS
        else:
            # Matches build_artifact_validation_snapshot when CPU device_identity is omitted.
            val_sql = _SQL_EXACT_VALIDATION_ROWS_ANY_CPU_HW
        with time_stage("validation_lookup_ms"):
            rows = (await conn.execute(val_sql, params)).all()
        for batch_size, val_status in rows:
            bs_int = int(str(batch_size))
            if val_status == "validated_pass":
                passed.add(bs_int)
            elif val_status == "validated_fail":
                failed.add(bs_int)

    # Fail-safe: any recorded failure overrides a passing record for the same batch size.
    passed -= failed
    snapshot = ArtifactBatchValidationSnapshot(
        model_id=str(data["normalized_name"]),
        model_version=descriptor.version,
        artifact_id=str(descriptor.artifact_id),
        artifact_sha256=descriptor.sha256_digest,
        backend=backend,
        backend_version=backend_version,
        device_type=device_type,
        device_hardware_identity=hw_id,
        precision=precision,
        input_signature=sig,
        policy_version=policy_version,
        passed_batch_sizes=frozenset(passed),
        failed_batch_sizes=frozenset(failed),
    )
    return sig, snapshot
