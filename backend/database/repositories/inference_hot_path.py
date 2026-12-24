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

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

from engine.runtime.precision import (
    ArtifactBatchValidationSnapshot,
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
           a.artifact_format,
           a.sha256_digest,
           a.size_bytes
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
           a.artifact_format,
           a.sha256_digest,
           a.size_bytes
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
        row = (
            (await conn.execute(_SQL_API_KEY_WITH_OWNER, {"public_id": public_id}))
            .mappings()
            .first()
        )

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
            res = await conn.execute(
                _SQL_UPDATE_API_KEY_LAST_USED,
                {"key_id": row["id"], "now": now, "cutoff": cutoff},
            )
            did_write = bool(res.rowcount)

    raw_scopes = row["scopes"] or []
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
        row = (await conn.execute(_SQL_USER_BY_ID, {"user_id": claims.user_id})).mappings().first()
    if row is None or not bool(row["is_active"]):
        raise AuthError("unauthorized", "Authentication required.", 401)

    return AuthenticatedPrincipal(
        user_id=row["id"],
        email=str(row["email"]),
        display_name=str(row["display_name"]),
        role=Role(str(row["role"])),
        auth_method="jwt",
    )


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
        row = (await conn.execute(sql, params)).mappings().first()
    if row is None:
        return None, None
    data = dict(row)
    if (
        data.get("dep_id") is None
        or data.get("model_version_id") is None
        or data.get("artifact_id") is None
    ):
        return data, None

    ver_id: UUID = data["model_version_id"]
    art_id: UUID = data["artifact_id"]
    art_sha = str(data["sha256_digest"]).lower()
    desc: ImmutableArtifactDescriptor | None = None
    rec = get_active_stage_record()
    if metadata_cache is not None:
        key = metadata_cache.make_key(ver_id, art_id, art_sha)
        cached = metadata_cache.get(key)
        if cached is not None:
            desc = cached
            if rec is not None:
                rec.metadata_cache_hit = True
        else:
            desc = ImmutableArtifactDescriptor(
                model_id=model_id,
                version_id=ver_id,
                version=str(data["version"]),
                framework=str(data["framework"]),
                input_schema=dict(data["input_schema"]),
                output_schema=dict(data["output_schema"]),
                artifact_id=art_id,
                artifact_format=str(data["artifact_format"]),
                sha256_digest=art_sha,
                size_bytes=int(data["size_bytes"]),
            )
            metadata_cache.put(key, desc)
            if rec is not None:
                rec.metadata_cache_hit = False
    else:
        desc = ImmutableArtifactDescriptor(
            model_id=model_id,
            version_id=ver_id,
            version=str(data["version"]),
            framework=str(data["framework"]),
            input_schema=dict(data["input_schema"]),
            output_schema=dict(data["output_schema"]),
            artifact_id=art_id,
            artifact_format=str(data["artifact_format"]),
            sha256_digest=art_sha,
            size_bytes=int(data["size_bytes"]),
        )
    return data, desc


async def fetch_exact_validation_snapshot_core(
    conn: AsyncConnection,
    *,
    data: dict[str, Any],
    descriptor: ImmutableArtifactDescriptor,
) -> tuple[str, ArtifactBatchValidationSnapshot]:
    """Fetch exact-config validation eligibility live from ``validation_records``."""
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
    sig = format_execution_config_signature(
        input_signature=base_sig,
        backend=backend,
        device_type=device_type,
        allow_tf32=dep_cfg.allow_tf32,
        onnx_graph_opt_level=dep_cfg.onnx_graph_opt_level,
        onnx_enable_io_binding=dep_cfg.onnx_enable_io_binding,
        onnx_cudnn_conv_algo_search=dep_cfg.onnx_cudnn_conv_algo_search,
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
