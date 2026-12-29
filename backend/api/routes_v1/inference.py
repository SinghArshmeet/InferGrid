"""Authenticated HTTP inference endpoints (JSON + binary tensor transport).

Both ``POST /{model_id}`` (JSON) and ``POST /{model_id}/binary`` (contiguous
little-endian octet-stream) share one authoritative admission and execution
pipeline so auth, RBAC, Redis rate limiting, deployment resolution, artifact
provenance, precision eligibility, execution leases, dynamic batching, and
error mapping remain strictly identical.

Phase 9.5 hot path:
- Uses a single pooled connection checkout with a single-SQL ``asyncpg``
  autocommit fast path (and SQLAlchemy Core fallback) for live authentication,
  debounced conditional ``last_used_at`` update, authorization, live
  model/route/deployment/version/artifact state, and folded exact-config
  validation evidence (all security checks run before model fields are used).
- Releases the database connection BEFORE Redis rate limiting, body reading,
  lease acquisition, dynamic batching, and GPU execution.
- Evaluates ``api`` and ``inference`` rate-limit policies in a single atomic
  Redis Lua round-trip.
- Retains a clean ORM fallback when ``db_engine`` is absent (unit mocks) or
  when selecting an explicit version without a deployment ID.
"""

from __future__ import annotations

import asyncio
import math
import struct
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Any
from uuid import UUID, uuid4

from engine.contracts.configuration import DeviceKind, ExecutionMode, PrecisionKind, TensorDType
from engine.contracts.native_exec import (
    DEFAULT_PREPROCESSING_ID,
    MAX_NATIVE_TOP_K,
    NATIVE_EXEC_CONTRACT_VERSION,
    InputLayout,
    NativeAccelerationMode,
    NativeExecutionConfig,
    OutputMode,
)
from engine.contracts.responses import InferenceResponse
from engine.runtime.exceptions import EngineError, EngineErrorCode
from engine.runtime.precision import (
    ArtifactBatchValidationSnapshot,
    enforce_artifact_batch_eligibility,
    extract_normalization_config,
    format_execution_config_signature,
)
from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response, status
from sqlalchemy.ext.asyncio import AsyncEngine

from backend.api.binary_protocol import (
    BINARY_CONTENT_TYPE,
    HDR_ARTIFACT_ID,
    HDR_ARTIFACT_SHA256,
    HDR_DEPLOYMENT_ID,
    HDR_MODEL_VERSION,
    build_binary_response,
    parse_binary_metadata,
    read_exact_binary_body,
    validate_binary_content_type,
    validate_binary_finite,
    wants_binary_response,
)
from backend.api.dependencies import (
    enforce_rate_limits_many,
    extract_auth_credentials,
    get_app_settings,
    get_artifact_store,
    get_auth_config,
    get_current_principal,
    get_inference_gateway,
    raise_for_registry_error,
)
from backend.api.v1_schemas import (
    InferenceCapabilitiesResponse,
    InferenceHttpRequest,
    InferenceHttpResponse,
    InferenceTimingResponse,
)
from backend.auth.permissions import AuthenticatedPrincipal, Permission, Role
from backend.auth.service import AuthError
from backend.core.config import Settings
from backend.core.logging import get_request_id
from backend.core.profiling import get_active_stage_record, time_stage
from backend.database.repositories.deployment_repo import DeploymentRepository
from backend.database.repositories.inference_hot_path import (
    authenticate_and_fetch_context_pg,
    authenticate_api_key_core,
    authenticate_jwt_core,
    build_validation_snapshot_from_entries,
    fetch_active_or_deployed_context_core,
    fetch_exact_validation_snapshot_core,
    materialize_descriptor_from_context_row,
)
from backend.database.repositories.registry_repo import SqlAlchemyRegistryRepository
from backend.database.session import get_pool_diagnostics, session_scope
from backend.deployments.contracts import DeploymentConfig, DeploymentState
from backend.deployments.exceptions import DeploymentError, DeploymentErrorCode
from backend.deployments.routing import DeploymentRouter, ExecutionLease
from backend.registry.contracts import VersionStatus
from backend.registry.exceptions import RegistryError
from backend.registry.service import ModelRegistryService
from backend.services.inference import InferenceGatewayService, LoadedModelProvenance
from backend.services.metadata_cache import (
    ImmutableArtifactDescriptor,
    ImmutableMetadataCache,
)
from backend.services.registry_adapter import (
    build_artifact_validation_snapshot,
    select_deterministic_artifact,
)
from backend.storage.local import LocalArtifactStore

router = APIRouter(prefix="/inference", tags=["inference"])

_ENGINE_ERROR_HTTP_MAP: dict[EngineErrorCode, int] = {
    EngineErrorCode.MODEL_NOT_FOUND: status.HTTP_404_NOT_FOUND,
    EngineErrorCode.MODEL_NOT_READY: status.HTTP_503_SERVICE_UNAVAILABLE,
    EngineErrorCode.INVALID_INPUT: status.HTTP_400_BAD_REQUEST,
    EngineErrorCode.INVALID_SHAPE: status.HTTP_422_UNPROCESSABLE_CONTENT,
    EngineErrorCode.UNSUPPORTED_DTYPE: status.HTTP_422_UNPROCESSABLE_CONTENT,
    EngineErrorCode.UNSUPPORTED_DEVICE: status.HTTP_400_BAD_REQUEST,
    EngineErrorCode.UNSUPPORTED_BACKEND: status.HTTP_400_BAD_REQUEST,
    EngineErrorCode.UNSUPPORTED_PRECISION: status.HTTP_400_BAD_REQUEST,
    EngineErrorCode.PRECISION_NOT_VALIDATED: status.HTTP_409_CONFLICT,
    EngineErrorCode.QUEUE_FULL: status.HTTP_429_TOO_MANY_REQUESTS,
    EngineErrorCode.QUEUE_MEMORY_EXCEEDED: status.HTTP_429_TOO_MANY_REQUESTS,
    EngineErrorCode.INVALID_BATCHING_CONFIG: status.HTTP_400_BAD_REQUEST,
    EngineErrorCode.SCHEDULER_UNAVAILABLE: status.HTTP_503_SERVICE_UNAVAILABLE,
    EngineErrorCode.REQUEST_TIMEOUT: status.HTTP_504_GATEWAY_TIMEOUT,
    EngineErrorCode.WORKER_UNAVAILABLE: status.HTTP_503_SERVICE_UNAVAILABLE,
    EngineErrorCode.OUT_OF_MEMORY: status.HTTP_503_SERVICE_UNAVAILABLE,
    EngineErrorCode.DUPLICATE_REQUEST_ID: status.HTTP_409_CONFLICT,
    EngineErrorCode.BACKEND_ERROR: status.HTTP_500_INTERNAL_SERVER_ERROR,
}


_SAFE_ENGINE_ERROR_MESSAGES: dict[EngineErrorCode, str] = {
    EngineErrorCode.BACKEND_ERROR: "Inference execution failed.",
    EngineErrorCode.OUT_OF_MEMORY: "Insufficient GPU memory to execute inference request.",
    EngineErrorCode.WORKER_UNAVAILABLE: "Inference worker is temporarily unavailable.",
    EngineErrorCode.SCHEDULER_UNAVAILABLE: "Inference scheduler is temporarily unavailable.",
    EngineErrorCode.REQUEST_TIMEOUT: "Inference request timed out.",
    EngineErrorCode.MODEL_NOT_READY: "Model is not currently ready to serve inference.",
}


@dataclass(frozen=True)
class _ResolvedAdmissionContext:
    model_normalized_name: str
    model_architecture: str
    version: str
    artifact_id: UUID
    artifact_sha256: str
    resolved_deployment_id: UUID | None
    resolved_instance_id: str | None
    live_snapshot: ArtifactBatchValidationSnapshot | None
    expected_exec_sig: str | None
    expected_backend: str | None


def _can_read_model_fields(
    principal: AuthenticatedPrincipal,
    owner_user_id: UUID | None,
    visibility: str,
) -> bool:
    if not principal.has_permission(Permission.MODELS_READ):
        return False
    if principal.role is Role.ADMIN:
        return True
    if owner_user_id == principal.user_id:
        return True
    return visibility == "shared"


def _rate_limit_subject(principal: AuthenticatedPrincipal) -> str:
    if principal.api_key_id is not None:
        return f"apikey:{principal.api_key_id}"
    return f"user:{principal.user_id}"


def _parse_optional_uuid_header(request: Request, name: str) -> UUID | None:
    vals = request.headers.getlist(name)
    if len(vals) != 1:
        return None
    raw = vals[0].strip()
    if not raw:
        return None
    try:
        return UUID(raw)
    except ValueError:
        return None


def _parse_optional_str_header(request: Request, name: str) -> str | None:
    vals = request.headers.getlist(name)
    if len(vals) != 1:
        return None
    raw = vals[0].strip()
    return raw or None


def _validate_core_context_row(
    *,
    data: dict[str, object] | None,
    descriptor: ImmutableArtifactDescriptor | None,
    principal: AuthenticatedPrincipal,
    model_id: UUID,
    deployment_id_selector: UUID | None,
    version_selector: str | None,
    artifact_id_selector: UUID | None,
    artifact_sha256_selector: str | None,
) -> tuple[dict[str, object], ImmutableArtifactDescriptor]:
    """Validate live mutable model/deployment/version/artifact eligibility checks."""
    if data is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model '{model_id}' not found.",
        )
    owner_user_id = data.get("owner_user_id")
    visibility = str(data.get("visibility") or "private")
    if not _can_read_model_fields(
        principal,
        owner_user_id if isinstance(owner_user_id, UUID) else None,
        visibility,
    ):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied.")
    if data.get("model_archived_at") is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Model is archived and cannot accept new inference requests.",
        )
    if deployment_id_selector is not None:
        if data.get("dep_id") is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Deployment '{deployment_id_selector}' not found for this model.",
            )
        obs = str(data.get("observed_state") or "")
        if obs not in {DeploymentState.ACTIVE.value, DeploymentState.READY.value}:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Deployment '{data['dep_id']}' is not serving (state={obs}).",
            )
    else:
        if data.get("active_deployment_id") is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"No active deployment configured for model '{model_id}'.",
            )
        if (
            data.get("dep_id") is None
            or str(data.get("observed_state")) != DeploymentState.ACTIVE.value
        ):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Active deployment is unavailable.",
            )

    if descriptor is None or data.get("model_version_id") is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model version '{version_selector}' not found for this model.",
        )
    ver_str = str(descriptor.version)
    if version_selector is not None and ver_str != version_selector:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Requested version does not match selected deployment version.",
        )
    ver_status = str(data.get("version_status") or "")
    if data.get("version_archived_at") is not None or ver_status == VersionStatus.ARCHIVED.value:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Model version is archived and cannot accept new inference requests.",
        )
    if ver_status != VersionStatus.READY.value:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model version '{ver_str}' is not READY (status={ver_status}).",
        )
    art_id = descriptor.artifact_id
    art_sha = str(descriptor.sha256_digest).lower()
    if artifact_id_selector is not None and artifact_id_selector != art_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Artifact '{artifact_id_selector}' not found for deployment.",
        )
    if artifact_sha256_selector is not None and artifact_sha256_selector.strip().lower() != art_sha:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Selected artifact digest does not match expected SHA-256.",
        )
    return data, descriptor


async def _core_authenticate_and_prefetch(
    *,
    request: Request,
    settings: Settings,
    model_id: UUID,
    authorization: str | None,
    x_api_key: str | None,
    deployment_id_selector: UUID | None,
) -> tuple[AuthenticatedPrincipal, dict[str, Any] | None, bool]:
    """Authenticate in a short-lived DB checkout and release before Redis rate limiting.

    On pooled non-transactional ``asyncpg`` connections, executes ONE autocommit
    query that returns ``(principal, prefetched_row, True)``. All authentication
    checks (``401``) run before returning. The caller MUST enforce rate limits
    (with zero DB connections held) before inspecting ``prefetched_row``.
    """
    raw_api_key, bearer_token = extract_auth_credentials(authorization, x_api_key)
    cfg = get_auth_config(settings)
    engine: AsyncEngine | None = getattr(request.app.state, "db_engine", None)
    if engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database is not configured or unavailable.",
        )
    diag = get_pool_diagnostics(engine)
    rec = get_active_stage_record()
    t_hold0 = time.perf_counter() if rec is not None else 0.0
    if diag is not None:
        diag.enter_session()
    try:
        async with engine.connect() as conn:
            prefetched_row: dict[str, Any] | None = None
            used_combined = False
            try:
                if raw_api_key or bearer_token:
                    with time_stage("auth_total_ms", accumulate=False):
                        combined = await authenticate_and_fetch_context_pg(
                            conn,
                            raw_api_key=raw_api_key,
                            bearer_token=bearer_token,
                            auth_cfg=cfg,
                            debounce_s=settings.api_key_last_used_debounce_s,
                            model_id=model_id,
                            deployment_id=deployment_id_selector,
                        )
                    if combined is not None:
                        principal, prefetched_row = combined
                        used_combined = True
                if not used_combined:
                    with time_stage("auth_total_ms", accumulate=False):
                        if raw_api_key:
                            principal, did_write = await authenticate_api_key_core(
                                conn,
                                raw_api_key,
                                debounce_s=settings.api_key_last_used_debounce_s,
                            )
                            if did_write:
                                t_c0 = time.perf_counter() if rec is not None else 0.0
                                await conn.commit()
                                if rec is not None:
                                    rec.record_commit(
                                        (time.perf_counter() - t_c0) * 1000.0, bucket="auth"
                                    )
                        elif bearer_token:
                            principal = await authenticate_jwt_core(conn, bearer_token, cfg)
                        else:
                            raise HTTPException(
                                status_code=status.HTTP_401_UNAUTHORIZED,
                                detail="Authentication required.",
                            )
                if conn.in_transaction():
                    await conn.rollback()
            except AuthError as exc:
                raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    finally:
        if rec is not None:
            rec.record_db_hold((time.perf_counter() - t_hold0) * 1000.0)
        if diag is not None:
            diag.exit_session()

    if rec is not None:
        rec.auth_method = principal.auth_method
    return principal, prefetched_row, used_combined


async def _core_validate_and_finalize_context(
    *,
    request: Request,
    principal: AuthenticatedPrincipal,
    model_id: UUID,
    prefetched_row: dict[str, Any] | None,
    used_combined: bool,
    version_selector: str | None,
    deployment_id_selector: UUID | None,
    artifact_id_selector: UUID | None,
    artifact_sha256_selector: str | None,
) -> _ResolvedAdmissionContext:
    """Validate live model/deployment/artifact/validation state after rate limiting."""
    meta_cache: ImmutableMetadataCache | None = getattr(
        request.app.state, "inference_metadata_cache", None
    )
    if used_combined:
        with time_stage("meta_db_total_ms", accumulate=False):
            raw_desc = materialize_descriptor_from_context_row(
                prefetched_row,
                model_id=model_id,
                metadata_cache=meta_cache,
            )
            data, descriptor = _validate_core_context_row(
                data=prefetched_row,
                descriptor=raw_desc,
                principal=principal,
                model_id=model_id,
                deployment_id_selector=deployment_id_selector,
                version_selector=version_selector,
                artifact_id_selector=artifact_id_selector,
                artifact_sha256_selector=artifact_sha256_selector,
            )
            with time_stage("validation_lookup_ms"):
                expected_exec_sig, live_snapshot = build_validation_snapshot_from_entries(
                    data=data,
                    descriptor=descriptor,
                )
    else:
        engine: AsyncEngine | None = getattr(request.app.state, "db_engine", None)
        if engine is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Database is not configured or unavailable.",
            )
        diag = get_pool_diagnostics(engine)
        rec = get_active_stage_record()
        t_hold0 = time.perf_counter() if rec is not None else 0.0
        if diag is not None:
            diag.enter_session()
        try:
            async with engine.connect() as conn:
                with time_stage("meta_db_total_ms", accumulate=False):
                    raw_data, raw_desc = await fetch_active_or_deployed_context_core(
                        conn,
                        model_id=model_id,
                        deployment_id=deployment_id_selector,
                        metadata_cache=meta_cache,
                    )
                    data, descriptor = _validate_core_context_row(
                        data=raw_data,
                        descriptor=raw_desc,
                        principal=principal,
                        model_id=model_id,
                        deployment_id_selector=deployment_id_selector,
                        version_selector=version_selector,
                        artifact_id_selector=artifact_id_selector,
                        artifact_sha256_selector=artifact_sha256_selector,
                    )
                    expected_exec_sig, live_snapshot = await fetch_exact_validation_snapshot_core(
                        conn,
                        data=data,
                        descriptor=descriptor,
                    )
                    if conn.in_transaction():
                        await conn.rollback()
        finally:
            if rec is not None:
                rec.record_db_hold((time.perf_counter() - t_hold0) * 1000.0)
            if diag is not None:
                diag.exit_session()

    dep_id_val = data["dep_id"]
    assert isinstance(dep_id_val, UUID)  # noqa: S101
    rt_key = str(data.get("runtime_instance_key") or "")
    inst_id = rt_key.split("#", 1)[1] if "#" in rt_key else str(dep_id_val)
    return _ResolvedAdmissionContext(
        model_normalized_name=str(data["normalized_name"]),
        model_architecture=str(data["architecture"]),
        version=descriptor.version,
        artifact_id=descriptor.artifact_id,
        artifact_sha256=descriptor.sha256_digest,
        resolved_deployment_id=dep_id_val,
        resolved_instance_id=inst_id,
        live_snapshot=live_snapshot,
        expected_exec_sig=expected_exec_sig,
        expected_backend=str(data["backend"]),
    )


async def _resolve_orm_context_fallback(
    *,
    request: Request,
    model_id: UUID,
    principal: AuthenticatedPrincipal,
    store: LocalArtifactStore,
    version_selector: str | None,
    deployment_id_selector: UUID | None,
    artifact_id_selector: UUID | None,
    artifact_sha256_selector: str | None,
) -> _ResolvedAdmissionContext:
    """Fallback ORM path for unit mocks and explicit version-only selectors."""
    factory = getattr(request.app.state, "db_session_factory", None)
    if factory is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database is not configured or unavailable.",
        )

    dep_router: DeploymentRouter | None = getattr(request.app.state, "deployment_router", None)
    resolved_deployment_id: UUID | None = None
    resolved_instance_id: str | None = None
    live_snapshot: ArtifactBatchValidationSnapshot | None = None
    expected_exec_sig: str | None = None
    expected_backend: str | None = None

    with time_stage("meta_db_total_ms", accumulate=False):
        async with session_scope(factory, profile_bucket="meta", readonly=True) as session:
            repo = SqlAlchemyRegistryRepository(session)
            registry = ModelRegistryService(repo, store)
            dep_repo = DeploymentRepository(session)
            try:
                with time_stage("model_lookup_ms"):
                    model = await registry.get_model_by_id(model_id)
            except RegistryError as exc:
                raise_for_registry_error(exc)

            if not principal.can_read_model(model):
                raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied.")
            if model.archived_at is not None:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Model is archived and cannot accept new inference requests.",
                )

            selected_dep = None
            with time_stage("deployment_route_ms"):
                if deployment_id_selector is not None:
                    selected_dep = await dep_repo.get_deployment(deployment_id_selector)
                    if selected_dep is None or selected_dep.model_id != model.id:
                        raise HTTPException(
                            status_code=status.HTTP_404_NOT_FOUND,
                            detail=(
                                f"Deployment '{deployment_id_selector}' not found for this model."
                            ),
                        )
                    if selected_dep.observed_state not in {
                        DeploymentState.ACTIVE,
                        DeploymentState.READY,
                    }:
                        raise HTTPException(
                            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail=(
                                f"Deployment '{selected_dep.id}' is not serving "
                                f"(state={selected_dep.observed_state.value})."
                            ),
                        )
                elif version_selector is None:
                    route = await dep_repo.get_route(model.id)
                    if route is None:
                        raise HTTPException(
                            status_code=status.HTTP_404_NOT_FOUND,
                            detail=f"No active deployment configured for model '{model.id}'.",
                        )
                    selected_dep = await dep_repo.get_deployment(route.active_deployment_id)
                    if (
                        selected_dep is None
                        or selected_dep.observed_state is not DeploymentState.ACTIVE
                    ):
                        raise HTTPException(
                            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail="Active deployment is unavailable.",
                        )

            with time_stage("version_lookup_ms"):
                if selected_dep is not None:
                    version = await repo.get_version_by_id(selected_dep.model_version_id)
                    if (
                        version_selector is not None
                        and version is not None
                        and version.version != version_selector
                    ):
                        raise HTTPException(
                            status_code=status.HTTP_409_CONFLICT,
                            detail="Requested version does not match selected deployment version.",
                        )
                    resolved_deployment_id = selected_dep.id
                    resolved_instance_id = (
                        selected_dep.runtime_instance_key.split("#", 1)[1]
                        if "#" in selected_dep.runtime_instance_key
                        else str(selected_dep.id)
                    )
                elif version_selector is not None:
                    version = await repo.get_version(model.id, version_selector)
                else:
                    version = None

            if version is None or version.model_id != model.id:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Model version '{version_selector}' not found for this model.",
                )
            if version.archived_at is not None or version.status is VersionStatus.ARCHIVED:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Model version is archived and cannot accept new inference requests.",
                )
            if version.status is not VersionStatus.READY:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=f"Model version '{version.version}' is not READY "
                    f"(status={version.status.value}).",
                )

            if selected_dep is None and dep_router is not None:
                with time_stage("deployment_route_ms"):
                    route = await dep_repo.get_route(model.id)
                    if route is not None:
                        cand = await dep_repo.get_deployment(route.active_deployment_id)
                        if cand is not None and cand.model_version_id == version.id:
                            selected_dep = cand
                            resolved_deployment_id = cand.id
                            resolved_instance_id = (
                                cand.runtime_instance_key.split("#", 1)[1]
                                if "#" in cand.runtime_instance_key
                                else str(cand.id)
                            )

            with time_stage("artifact_lookup_ms"):
                artifacts = await repo.list_artifacts_for_version(version.id)
            try:
                selected_artifact = select_deterministic_artifact(
                    artifacts,
                    model=model,
                    version=version,
                    artifact_format=None,
                    artifact_id=(
                        artifact_id_selector
                        if artifact_id_selector is not None
                        else (selected_dep.artifact_id if selected_dep is not None else None)
                    ),
                    artifact_sha256=(
                        artifact_sha256_selector
                        if artifact_sha256_selector is not None
                        else (selected_dep.artifact_sha256 if selected_dep is not None else None)
                    ),
                )
            except RegistryError as exc:
                raise_for_registry_error(exc)

            if selected_dep is not None:
                with time_stage("validation_lookup_ms"):
                    ev_list = await repo.list_validation_records(selected_artifact.id)
                    in_shape = tuple(int(d) for d in version.input_schema["shape"])
                    in_dtype = str(version.input_schema.get("dtype", "float32"))
                    base_sig = f"({','.join(str(d) for d in in_shape)}):{in_dtype}"
                    dep_cfg = DeploymentConfig.from_dict(selected_dep.deployment_config)
                    norm_in, norm_mean, norm_std = extract_normalization_config(
                        version.model_metadata
                    )
                    sig = format_execution_config_signature(
                        input_signature=base_sig,
                        backend=selected_dep.backend,
                        device_type=selected_dep.device_type,
                        allow_tf32=dep_cfg.allow_tf32,
                        onnx_graph_opt_level=dep_cfg.onnx_graph_opt_level,
                        onnx_enable_io_binding=dep_cfg.onnx_enable_io_binding,
                        onnx_cudnn_conv_algo_search=dep_cfg.onnx_cudnn_conv_algo_search,
                        trt_engine_sha256=selected_artifact.sha256_digest,
                        trt_profile_id=dep_cfg.trt_profile_id,
                        trt_builder_opt_level=dep_cfg.trt_builder_opt_level,
                        trt_fp16_io=dep_cfg.trt_fp16_io,
                        normalize_input=norm_in,
                        input_mean=norm_mean,
                        input_std=norm_std,
                    )
                    expected_exec_sig = sig
                    expected_backend = selected_dep.backend
                    live_snapshot = build_artifact_validation_snapshot(
                        ev_list,
                        model=model,
                        version=version,
                        artifact=selected_artifact,
                        backend=selected_dep.backend,
                        backend_version=selected_dep.backend_version,
                        device_type=selected_dep.device_type,
                        device_hardware_identity=selected_dep.device_identity or None,
                        precision=selected_dep.precision,
                        input_signature=sig,
                        policy_version=selected_dep.validation_policy_version,
                        require_hardware_identity=(selected_dep.device_type == "cuda"),
                    )

    return _ResolvedAdmissionContext(
        model_normalized_name=model.normalized_name,
        model_architecture=model.architecture,
        version=version.version,
        artifact_id=selected_artifact.id,
        artifact_sha256=selected_artifact.sha256_digest,
        resolved_deployment_id=resolved_deployment_id,
        resolved_instance_id=resolved_instance_id,
        live_snapshot=live_snapshot,
        expected_exec_sig=expected_exec_sig,
        expected_backend=expected_backend,
    )


async def _dispatch_inference(
    *,
    request: Request,
    ctx: _ResolvedAdmissionContext,
    gateway: InferenceGatewayService,
    shape_tuple: tuple[int, ...],
    dtype: TensorDType,
    tensor_name: str,
    raw_bytes: bytes,
    precision_selector: str | None,
    request_id_selector: str | None,
    timeout_ms: int | None,
    native_exec: NativeExecutionConfig | None = None,
) -> tuple[InferenceResponse, LoadedModelProvenance | None, str, UUID | None]:
    """Validate runtime provenance, precision eligibility, lease, and execute."""
    dep_router: DeploymentRouter | None = getattr(request.app.state, "deployment_router", None)
    resolved_deployment_id = ctx.resolved_deployment_id
    resolved_instance_id = ctx.resolved_instance_id

    prov = gateway.get_provenance(
        ctx.model_normalized_name,
        ctx.version,
        instance_id=resolved_instance_id,
    )
    if prov is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model version '{ctx.model_normalized_name}:{ctx.version}' is not loaded.",
        )
    if (
        prov.artifact_id != ctx.artifact_id
        or prov.artifact_sha256.lower() != ctx.artifact_sha256.lower()
    ):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Loaded model artifact does not match the expected registered artifact.",
        )

    requested_precision = (
        PrecisionKind(precision_selector) if precision_selector is not None else None
    )
    effective_precision = (
        requested_precision if requested_precision is not None else PrecisionKind(prov.precision)
    )
    if effective_precision.value != prov.precision:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Requested precision '{effective_precision.value}' does not match "
                f"loaded precision '{prov.precision}'."
            ),
        )

    effective_snapshot = (
        ctx.live_snapshot if ctx.live_snapshot is not None else prov.validation_snapshot
    )
    if ctx.live_snapshot is not None:
        gateway.update_validation_snapshot(
            ctx.model_normalized_name,
            ctx.version,
            ctx.live_snapshot,
            instance_id=resolved_instance_id,
        )

    with time_stage("eligibility_check_ms", accumulate=False):
        try:
            enforce_artifact_batch_eligibility(
                snapshot=effective_snapshot,
                architecture=ctx.model_architecture,
                model_id=ctx.model_normalized_name,
                model_version=ctx.version,
                artifact_sha256=ctx.artifact_sha256,
                device=DeviceKind(prov.device),
                precision=effective_precision,
                batch_size=shape_tuple[0],
                execution_mode=ExecutionMode.STANDARD,
                expected_input_signature=ctx.expected_exec_sig,
                expected_backend=ctx.expected_backend,
            )
        except EngineError as exc:
            http_status = _ENGINE_ERROR_HTTP_MAP.get(exc.code, status.HTTP_409_CONFLICT)
            raise HTTPException(status_code=http_status, detail=exc.message) from exc

    req_id = request_id_selector or get_request_id() or str(uuid4())
    timeout_s = (timeout_ms / 1000.0) if timeout_ms is not None else None

    lease: ExecutionLease | None = None
    on_exec_done = None
    if resolved_deployment_id is not None and dep_router is not None:
        with time_stage("lease_acquire_ms", accumulate=False):
            try:
                lease = await dep_router.acquire_lease(resolved_deployment_id)
                resolved_instance_id = lease.runtime_instance_id
                loop = asyncio.get_running_loop()
                acquired_lease = lease

                def _release_exec_from_worker() -> None:
                    acquired_lease.release_execution_nowait_from_thread(loop)

                on_exec_done = _release_exec_from_worker
            except DeploymentError as exc:
                code_status = (
                    status.HTTP_503_SERVICE_UNAVAILABLE
                    if exc.code
                    in {
                        DeploymentErrorCode.DEPLOYMENT_DRAINING,
                        DeploymentErrorCode.DEPLOYMENT_NOT_ACTIVE,
                    }
                    else status.HTTP_409_CONFLICT
                )
                raise HTTPException(status_code=code_status, detail=exc.message) from exc

    succeeded = False
    submitted_to_runtime = False
    try:
        submitted_to_runtime = True
        t_rt0 = time.perf_counter()
        infer_resp, used_prov = await gateway.execute_inference(
            normalized_name=ctx.model_normalized_name,
            version=ctx.version,
            request_id=req_id,
            tensor_name=tensor_name,
            shape=shape_tuple,
            dtype=dtype,
            raw_bytes=raw_bytes,
            precision=requested_precision,
            timeout_s=timeout_s,
            instance_id=resolved_instance_id,
            on_execution_complete=on_exec_done,
            native_exec=native_exec,
        )
        rt_elapsed_ms = (time.perf_counter() - t_rt0) * 1000.0
        rec = get_active_stage_record()
        if rec is not None:
            t = infer_resp.timing
            q_ms = (
                float(infer_resp.batch_queue_wait_ms)
                if infer_resp.batch_queue_wait_ms is not None
                else float(t.queue_wait_ms)
            )
            w_ms = float(t.worker_total_ms)
            rec.batch_size = infer_resp.batch_size
            rec.is_batched = infer_resp.is_batched
            rec.set_ms("runtime_total_ms", rt_elapsed_ms)
            rec.set_ms("scheduler_queue_ms", q_ms)
            rec.set_ms("worker_total_ms", w_ms)
            rec.set_ms("gpu_exec_ms", float(t.model_exec_ms))
            rec.set_ms("worker_ipc_overhead_ms", max(0.0, rt_elapsed_ms - w_ms - q_ms))
        succeeded = True
    except EngineError as exc:
        if exc.code in {
            EngineErrorCode.WORKER_UNAVAILABLE,
            EngineErrorCode.SCHEDULER_UNAVAILABLE,
            EngineErrorCode.MODEL_NOT_FOUND,
            EngineErrorCode.MODEL_NOT_READY,
            EngineErrorCode.QUEUE_FULL,
            EngineErrorCode.QUEUE_MEMORY_EXCEEDED,
            EngineErrorCode.INVALID_BATCHING_CONFIG,
            EngineErrorCode.DUPLICATE_REQUEST_ID,
            EngineErrorCode.INVALID_INPUT,
            EngineErrorCode.INVALID_SHAPE,
            EngineErrorCode.UNSUPPORTED_DTYPE,
            EngineErrorCode.UNSUPPORTED_DEVICE,
            EngineErrorCode.UNSUPPORTED_BACKEND,
            EngineErrorCode.UNSUPPORTED_PRECISION,
            EngineErrorCode.PRECISION_NOT_VALIDATED,
        }:
            submitted_to_runtime = False
        http_status = _ENGINE_ERROR_HTTP_MAP.get(exc.code, status.HTTP_500_INTERNAL_SERVER_ERROR)
        safe_msg = _SAFE_ENGINE_ERROR_MESSAGES.get(exc.code, exc.message)
        raise HTTPException(
            status_code=http_status,
            detail=safe_msg,
            headers={"X-InferGrid-Error-Code": exc.code.value.lower()},
        ) from exc
    finally:
        if lease is not None:
            await lease.release_caller(succeeded=succeeded)
            if not submitted_to_runtime:
                await lease.release_execution()

    return infer_resp, used_prov, ctx.version, resolved_deployment_id


def _validate_binary_selector_headers(request: Request) -> None:
    """Reject malformed or duplicate selector headers with HTTP 400 after auth."""
    for hdr_name in (HDR_DEPLOYMENT_ID, HDR_ARTIFACT_ID):
        vals = request.headers.getlist(hdr_name)
        if len(vals) > 1:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Duplicate header '{hdr_name}' is not permitted.",
            )
        if len(vals) == 1 and vals[0].strip():
            try:
                UUID(vals[0].strip())
            except ValueError as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Invalid UUID in '{hdr_name}'.",
                ) from exc
    for hdr_name in (HDR_MODEL_VERSION, HDR_ARTIFACT_SHA256):
        if len(request.headers.getlist(hdr_name)) > 1:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Duplicate header '{hdr_name}' is not permitted.",
            )


def _can_use_core_hot_path(
    request: Request,
    *,
    version_selector: str | None,
    deployment_id_selector: UUID | None,
) -> bool:
    engine = getattr(request.app.state, "db_engine", None)
    if engine is None:
        return False
    if get_current_principal in request.app.dependency_overrides:
        return False
    return version_selector is None or deployment_id_selector is not None


async def _admit_with_fallback(
    *,
    request: Request,
    response: Response,
    settings: Settings,
    store: LocalArtifactStore,
    model_id: UUID,
    authorization: str | None,
    x_api_key: str | None,
    version_selector: str | None,
    deployment_id_selector: UUID | None,
    artifact_id_selector: UUID | None,
    artifact_sha256_selector: str | None,
    post_auth_check: Callable[[], None] | None = None,
) -> _ResolvedAdmissionContext:
    """Authenticate, resolve context, and apply rate limits via Core fast path or fallback."""
    if _can_use_core_hot_path(
        request,
        version_selector=version_selector,
        deployment_id_selector=deployment_id_selector,
    ):
        principal, prefetched_row, used_combined = await _core_authenticate_and_prefetch(
            request=request,
            settings=settings,
            model_id=model_id,
            authorization=authorization,
            x_api_key=x_api_key,
            deployment_id_selector=deployment_id_selector,
        )
        # DB connection is already released BEFORE Redis rate limiting.
        # Match fallback path semantics exactly:
        # 1. Missing INFERENCE_EXECUTE consumes `api` only, then raises 403.
        # 2. Authorized callers evaluate `api` + `inference` in ONE Lua round-trip
        #    BEFORE post_auth_check and model/deployment/artifact admission validation.
        if not principal.has_permission(Permission.INFERENCE_EXECUTE):
            with time_stage("rate_limit_api_ms"):
                await enforce_rate_limits_many(
                    request,
                    response,
                    [("api", _rate_limit_subject(principal))],
                )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient permissions for this operation.",
            )
        with time_stage("rate_limit_api_ms"):
            await enforce_rate_limits_many(
                request,
                response,
                [
                    ("api", _rate_limit_subject(principal)),
                    ("inference", principal.actor_label),
                ],
            )
        if post_auth_check is not None:
            post_auth_check()
        return await _core_validate_and_finalize_context(
            request=request,
            principal=principal,
            model_id=model_id,
            prefetched_row=prefetched_row,
            used_combined=used_combined,
            version_selector=version_selector,
            deployment_id_selector=deployment_id_selector,
            artifact_id_selector=artifact_id_selector,
            artifact_sha256_selector=artifact_sha256_selector,
        )

    # Fallback path (e.g. unit test mocks or explicit version without deployment_id)
    override = request.app.dependency_overrides.get(get_current_principal)
    if override is not None:
        principal = await override()
        api_charged = False
    else:
        # get_current_principal() charges the `api` policy once before returning.
        principal = await get_current_principal(
            request=request,
            response=response,
            settings=settings,
            authorization=authorization,
            x_api_key=x_api_key,
        )
        api_charged = True
    if not principal.has_permission(Permission.INFERENCE_EXECUTE):
        if not api_charged:
            with time_stage("rate_limit_api_ms"):
                await enforce_rate_limits_many(
                    request,
                    response,
                    [("api", _rate_limit_subject(principal))],
                )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Insufficient permissions for this operation.",
        )
    if not api_charged:
        with time_stage("rate_limit_api_ms"):
            await enforce_rate_limits_many(
                request,
                response,
                [
                    ("api", _rate_limit_subject(principal)),
                    ("inference", principal.actor_label),
                ],
            )
    else:
        with time_stage("rate_limit_inference_ms"):
            await enforce_rate_limits_many(
                request,
                response,
                [("inference", principal.actor_label)],
            )
    if post_auth_check is not None:
        post_auth_check()
    return await _resolve_orm_context_fallback(
        request=request,
        model_id=model_id,
        principal=principal,
        store=store,
        version_selector=version_selector,
        deployment_id_selector=deployment_id_selector,
        artifact_id_selector=artifact_id_selector,
        artifact_sha256_selector=artifact_sha256_selector,
    )


def _build_json_response(
    *,
    infer_resp: InferenceResponse,
    used_prov: LoadedModelProvenance | None,
    model_id: UUID,
    version: str,
    deployment_id: UUID | None,
) -> InferenceHttpResponse:
    compact = infer_resp.classification_output
    t = infer_resp.timing
    topk_probs_nested: list[list[float]] | None = None
    topk_idx_nested: list[list[int]] | None = None
    if compact is not None:
        flat_probs = list(
            struct.unpack(f"<{compact.batch_size * compact.k}f", compact.probabilities_data)
        )
        flat_idx = list(struct.unpack(f"<{compact.batch_size * compact.k}q", compact.indices_data))
        topk_probs_nested = [
            flat_probs[i * compact.k : (i + 1) * compact.k] for i in range(compact.batch_size)
        ]
        topk_idx_nested = [
            flat_idx[i * compact.k : (i + 1) * compact.k] for i in range(compact.batch_size)
        ]
        out_vals = flat_probs
        output_mode_str = OutputMode.TOPK_PROBS_INDICES.value
        top_k_val: int | None = compact.k
        full_classes_val: int | None = compact.full_classes
    else:
        out_vals = list(
            struct.unpack(
                f"<{infer_resp.output.element_count}{infer_resp.output.dtype.struct_format}",
                infer_resp.output.data,
            )
        )
        output_mode_str = OutputMode.FULL_LOGITS.value
        top_k_val = None
        full_classes_val = None
    return InferenceHttpResponse(
        request_id=infer_resp.request_id,
        deployment_id=str(deployment_id) if deployment_id is not None else None,
        model_id=str(model_id),
        version=version,
        artifact_id=str(used_prov.artifact_id) if used_prov is not None else None,
        artifact_sha256=used_prov.artifact_sha256 if used_prov is not None else None,
        backend=infer_resp.backend,
        device=infer_resp.device,
        precision=infer_resp.precision.value,
        output_shape=list(infer_resp.output.shape),
        output_dtype=infer_resp.output.dtype.value,
        output_data=out_vals,
        native_mode=t.native_mode,
        output_mode=output_mode_str,
        top_k=top_k_val,
        full_classes=full_classes_val,
        topk_probabilities=topk_probs_nested,
        topk_indices=topk_idx_nested,
        timing=InferenceTimingResponse(
            queue_wait_ms=t.queue_wait_ms,
            h2d_transfer_ms=t.h2d_transfer_ms,
            model_exec_ms=t.model_exec_ms,
            d2h_transfer_ms=t.d2h_transfer_ms,
            worker_total_ms=t.worker_total_ms,
            runtime_total_ms=t.total_ms,
            batch_id=infer_resp.batch_id,
            batch_size=infer_resp.batch_size,
            batch_queue_wait_ms=infer_resp.batch_queue_wait_ms,
            batch_exec_ms=infer_resp.batch_exec_ms,
            is_batched=infer_resp.is_batched,
            native_mode=t.native_mode,
            native_preprocess_ms=t.preprocess_ms,
            native_postprocess_ms=t.postprocess_ms,
        ),
    )


@router.get(
    "/capabilities",
    response_model=InferenceCapabilitiesResponse,
    summary="Discover supported standard and opt-in native CUDA inference capabilities",
)
async def get_inference_capabilities(
    _principal: Annotated[AuthenticatedPrincipal, Depends(get_current_principal)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> InferenceCapabilitiesResponse:
    """Return sanitized inference transport and opt-in native execution capabilities."""
    return InferenceCapabilitiesResponse(
        native_contract_version=NATIVE_EXEC_CONTRACT_VERSION,
        default_mode=NativeAccelerationMode.STANDARD.value,
        supported_native_modes=[m.value for m in NativeAccelerationMode],
        supported_input_layouts=[lay.value for lay in InputLayout],
        supported_output_modes=[om.value for om in OutputMode],
        supported_input_dtypes=[d.value for d in TensorDType],
        supported_preprocessing_ids=[DEFAULT_PREPROCESSING_ID],
        eligible_backends=["pytorch", "onnxruntime", "tensorrt"],
        requires_device="cuda",
        requires_precision="fp32",
        requires_allow_tf32=False,
        top_k_min=1,
        top_k_max=MAX_NATIVE_TOP_K,
        max_inference_bytes=settings.max_inference_bytes,
        compact_binary_format="probs_f32_le_then_indices_i64_le",
    )


@router.post(
    "/{model_id}",
    response_model=InferenceHttpResponse,
    summary="Execute inference using JSON float-array input (backward compatible)",
)
async def run_inference(
    model_id: UUID,
    payload: InferenceHttpRequest,
    request: Request,
    response: Response,
    store: Annotated[LocalArtifactStore, Depends(get_artifact_store)],
    gateway: Annotated[InferenceGatewayService, Depends(get_inference_gateway)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    authorization: Annotated[str | None, Header()] = None,
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
) -> InferenceHttpResponse:
    shape_tuple = tuple(int(d) for d in payload.shape)
    dtype = TensorDType(payload.dtype)

    def _validate_json_tensor() -> None:
        if any(d <= 0 for d in shape_tuple):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="All input shape dimensions must be positive integers.",
            )
        elem_count = math.prod(shape_tuple)
        if elem_count != len(payload.data):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=(
                    f"Input data length ({len(payload.data)}) does not match "
                    f"shape product ({elem_count})."
                ),
            )
        if elem_count * dtype.itemsize > settings.max_inference_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail="Inference tensor payload exceeds maximum allowed size.",
            )

    ctx = await _admit_with_fallback(
        request=request,
        response=response,
        settings=settings,
        store=store,
        model_id=model_id,
        authorization=authorization,
        x_api_key=x_api_key,
        version_selector=payload.version,
        deployment_id_selector=payload.deployment_id,
        artifact_id_selector=payload.artifact_id,
        artifact_sha256_selector=payload.artifact_sha256,
        post_auth_check=_validate_json_tensor,
    )
    elem_count = math.prod(shape_tuple)
    try:
        raw_bytes = struct.pack(f"<{elem_count}{dtype.struct_format}", *payload.data)
    except (OverflowError, struct.error) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Input tensor values cannot be encoded into requested dtype.",
        ) from exc

    infer_resp, used_prov, version_str, resolved_dep_id = await _dispatch_inference(
        request=request,
        ctx=ctx,
        gateway=gateway,
        shape_tuple=shape_tuple,
        dtype=dtype,
        tensor_name=payload.tensor_name,
        raw_bytes=raw_bytes,
        precision_selector=payload.precision,
        request_id_selector=payload.request_id,
        timeout_ms=payload.timeout_ms,
    )
    return _build_json_response(
        infer_resp=infer_resp,
        used_prov=used_prov,
        model_id=model_id,
        version=version_str,
        deployment_id=resolved_dep_id,
    )


@router.post(
    "/{model_id}/binary",
    response_model=None,
    summary="Execute inference using contiguous little-endian binary tensor transport",
    responses={
        200: {
            "description": "JSON InferenceHttpResponse or raw octet-stream when Accept matches.",
            "content": {
                BINARY_CONTENT_TYPE: {"schema": {"type": "string", "format": "binary"}},
                "application/json": {},
            },
        }
    },
)
async def run_inference_binary(
    model_id: UUID,
    request: Request,
    response: Response,
    store: Annotated[LocalArtifactStore, Depends(get_artifact_store)],
    gateway: Annotated[InferenceGatewayService, Depends(get_inference_gateway)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    authorization: Annotated[str | None, Header()] = None,
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
) -> Response | InferenceHttpResponse:
    ctx = await _admit_with_fallback(
        request=request,
        response=response,
        settings=settings,
        store=store,
        model_id=model_id,
        authorization=authorization,
        x_api_key=x_api_key,
        version_selector=_parse_optional_str_header(request, HDR_MODEL_VERSION),
        deployment_id_selector=_parse_optional_uuid_header(request, HDR_DEPLOYMENT_ID),
        artifact_id_selector=_parse_optional_uuid_header(request, HDR_ARTIFACT_ID),
        artifact_sha256_selector=_parse_optional_str_header(request, HDR_ARTIFACT_SHA256),
        post_auth_check=lambda: _validate_binary_selector_headers(request),
    )

    with time_stage("binary_decode_ms", accumulate=False):
        validate_binary_content_type(request)
        meta = parse_binary_metadata(request, max_inference_bytes=settings.max_inference_bytes)
    with time_stage("body_read_ms", accumulate=False):
        raw_bytes = await read_exact_binary_body(
            request,
            expected_bytes=meta.expected_bytes,
            max_inference_bytes=settings.max_inference_bytes,
        )
    with time_stage("input_validate_ms", accumulate=False):
        validate_binary_finite(raw_bytes, meta.dtype)

    infer_resp, used_prov, version_str, resolved_dep_id = await _dispatch_inference(
        request=request,
        ctx=ctx,
        gateway=gateway,
        shape_tuple=meta.shape,
        dtype=meta.dtype,
        tensor_name=meta.tensor_name,
        raw_bytes=raw_bytes,
        precision_selector=meta.precision,
        request_id_selector=meta.request_id,
        timeout_ms=meta.timeout_ms,
        native_exec=meta.native_exec,
    )
    with time_stage("response_serialize_ms", accumulate=False):
        if wants_binary_response(request):
            return build_binary_response(
                infer_resp=infer_resp,
                model_id=model_id,
                version=version_str,
                deployment_id=resolved_dep_id,
                used_prov=used_prov,
            )
        return _build_json_response(
            infer_resp=infer_resp,
            used_prov=used_prov,
            model_id=model_id,
            version=version_str,
            deployment_id=resolved_dep_id,
        )
