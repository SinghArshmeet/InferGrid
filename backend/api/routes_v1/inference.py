"""Authenticated HTTP inference endpoints (JSON + binary tensor transport).

Both ``POST /{model_id}`` (JSON) and ``POST /{model_id}/binary`` (contiguous
little-endian octet-stream) share one authoritative admission and execution
pipeline so auth, RBAC, Redis rate limiting, deployment resolution, artifact
provenance, precision eligibility, execution leases, dynamic batching, and
error mapping remain strictly identical.
"""

from __future__ import annotations

import asyncio
import math
import struct
from typing import Annotated
from uuid import UUID, uuid4

from engine.contracts.configuration import DeviceKind, ExecutionMode, PrecisionKind, TensorDType
from engine.contracts.responses import InferenceResponse
from engine.runtime.exceptions import EngineError, EngineErrorCode
from engine.runtime.precision import (
    enforce_artifact_batch_eligibility,
    format_execution_config_signature,
)
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status

from backend.api.binary_protocol import (
    BINARY_CONTENT_TYPE,
    build_binary_response,
    parse_binary_metadata,
    read_exact_binary_body,
    validate_binary_content_type,
    validate_binary_finite,
    wants_binary_response,
)
from backend.api.dependencies import (
    enforce_rate_limit,
    get_app_settings,
    get_artifact_store,
    get_inference_gateway,
    raise_for_registry_error,
    require_permission,
)
from backend.api.v1_schemas import (
    InferenceHttpRequest,
    InferenceHttpResponse,
    InferenceTimingResponse,
)
from backend.auth.permissions import AuthenticatedPrincipal, Permission
from backend.core.config import Settings
from backend.core.logging import get_request_id
from backend.database.repositories.deployment_repo import DeploymentRepository
from backend.database.repositories.registry_repo import SqlAlchemyRegistryRepository
from backend.database.session import session_scope
from backend.deployments.contracts import DeploymentConfig, DeploymentState
from backend.deployments.exceptions import DeploymentError, DeploymentErrorCode
from backend.deployments.routing import DeploymentRouter, ExecutionLease
from backend.registry.contracts import VersionStatus
from backend.registry.exceptions import RegistryError
from backend.registry.service import ModelRegistryService
from backend.services.inference import InferenceGatewayService, LoadedModelProvenance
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


async def _execute_admitted_inference(
    *,
    request: Request,
    model_id: UUID,
    principal: AuthenticatedPrincipal,
    store: LocalArtifactStore,
    gateway: InferenceGatewayService,
    shape_tuple: tuple[int, ...],
    dtype: TensorDType,
    tensor_name: str,
    raw_bytes: bytes,
    version_selector: str | None,
    deployment_id_selector: UUID | None,
    artifact_id_selector: UUID | None,
    artifact_sha256_selector: str | None,
    precision_selector: str | None,
    request_id_selector: str | None,
    timeout_ms: int | None,
) -> tuple[InferenceResponse, LoadedModelProvenance | None, str, UUID | None]:
    """Shared admission, DB eligibility, lease acquisition & worker dispatch path."""
    factory = getattr(request.app.state, "db_session_factory", None)
    if factory is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database is not configured or unavailable.",
        )

    dep_router: DeploymentRouter | None = getattr(request.app.state, "deployment_router", None)
    resolved_deployment_id: UUID | None = None
    resolved_instance_id: str | None = None
    live_snapshot = None
    expected_exec_sig: str | None = None
    expected_backend: str | None = None

    # Short-lived read-only DB check: closed BEFORE GPU/worker inference executes.
    async with session_scope(factory) as session:
        registry = ModelRegistryService(SqlAlchemyRegistryRepository(session), store)
        dep_repo = DeploymentRepository(session)
        try:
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
        if deployment_id_selector is not None:
            selected_dep = await dep_repo.get_deployment(deployment_id_selector)
            if selected_dep is None or selected_dep.model_id != model.id:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Deployment '{deployment_id_selector}' not found for this model.",
                )
            if selected_dep.observed_state not in {DeploymentState.ACTIVE, DeploymentState.READY}:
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
            if selected_dep is None or selected_dep.observed_state is not DeploymentState.ACTIVE:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Active deployment is unavailable.",
                )

        versions = await registry.list_versions(model.id, include_archived=True, limit=1000)
        if selected_dep is not None:
            version = next((v for v in versions if v.id == selected_dep.model_version_id), None)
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
        else:
            version = next((v for v in versions if v.version == version_selector), None)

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

        artifacts = await registry.list_artifacts_for_version(version.id)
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
            ev_list = await registry.list_validation_records_for_version(version.id)
            in_shape = tuple(int(d) for d in version.input_schema["shape"])
            in_dtype = str(version.input_schema.get("dtype", "float32"))
            base_sig = f"({','.join(str(d) for d in in_shape)}):{in_dtype}"
            dep_cfg = DeploymentConfig.from_dict(selected_dep.deployment_config)
            sig = format_execution_config_signature(
                input_signature=base_sig,
                backend=selected_dep.backend,
                device_type=selected_dep.device_type,
                allow_tf32=dep_cfg.allow_tf32,
                onnx_graph_opt_level=dep_cfg.onnx_graph_opt_level,
                onnx_enable_io_binding=dep_cfg.onnx_enable_io_binding,
                onnx_cudnn_conv_algo_search=dep_cfg.onnx_cudnn_conv_algo_search,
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

    # DB session is now closed; validate loaded runtime provenance & precision eligibility.
    prov = gateway.get_provenance(
        model.normalized_name,
        version.version,
        instance_id=resolved_instance_id,
    )
    if prov is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model version '{model.normalized_name}:{version.version}' is not loaded.",
        )
    if (
        prov.artifact_id != selected_artifact.id
        or prov.artifact_sha256.lower() != selected_artifact.sha256_digest.lower()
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

    effective_snapshot = live_snapshot if live_snapshot is not None else prov.validation_snapshot
    if live_snapshot is not None:
        gateway.update_validation_snapshot(
            model.normalized_name,
            version.version,
            live_snapshot,
            instance_id=resolved_instance_id,
        )

    try:
        enforce_artifact_batch_eligibility(
            snapshot=effective_snapshot,
            architecture=model.architecture,
            model_id=model.normalized_name,
            model_version=version.version,
            artifact_sha256=selected_artifact.sha256_digest,
            device=DeviceKind(prov.device),
            precision=effective_precision,
            batch_size=shape_tuple[0],
            execution_mode=ExecutionMode.STANDARD,
            expected_input_signature=expected_exec_sig,
            expected_backend=expected_backend,
        )
    except EngineError as exc:
        http_status = _ENGINE_ERROR_HTTP_MAP.get(exc.code, status.HTTP_409_CONFLICT)
        raise HTTPException(status_code=http_status, detail=exc.message) from exc

    req_id = request_id_selector or get_request_id() or str(uuid4())
    timeout_s = (timeout_ms / 1000.0) if timeout_ms is not None else None

    lease: ExecutionLease | None = None
    on_exec_done = None
    if resolved_deployment_id is not None and dep_router is not None:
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
        infer_resp, used_prov = await gateway.execute_inference(
            normalized_name=model.normalized_name,
            version=version.version,
            request_id=req_id,
            tensor_name=tensor_name,
            shape=shape_tuple,
            dtype=dtype,
            raw_bytes=raw_bytes,
            precision=requested_precision,
            timeout_s=timeout_s,
            instance_id=resolved_instance_id,
            on_execution_complete=on_exec_done,
        )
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
            EngineErrorCode.UNSUPPORTED_PRECISION,
            EngineErrorCode.PRECISION_NOT_VALIDATED,
        }:
            submitted_to_runtime = False
        http_status = _ENGINE_ERROR_HTTP_MAP.get(exc.code, status.HTTP_500_INTERNAL_SERVER_ERROR)
        safe_msg = (
            "Inference execution failed."
            if exc.code is EngineErrorCode.BACKEND_ERROR
            else exc.message
        )
        raise HTTPException(status_code=http_status, detail=safe_msg) from exc
    finally:
        if lease is not None:
            await lease.release_caller(succeeded=succeeded)
            if not submitted_to_runtime:
                await lease.release_execution()

    return infer_resp, used_prov, version.version, resolved_deployment_id


def _build_json_response(
    *,
    infer_resp: InferenceResponse,
    used_prov: LoadedModelProvenance | None,
    model_id: UUID,
    version: str,
    deployment_id: UUID | None,
) -> InferenceHttpResponse:
    out_vals = list(
        struct.unpack(
            f"<{infer_resp.output.element_count}{infer_resp.output.dtype.struct_format}",
            infer_resp.output.data,
        )
    )
    t = infer_resp.timing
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
        ),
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
    principal: Annotated[
        AuthenticatedPrincipal, Depends(require_permission(Permission.INFERENCE_EXECUTE))
    ],
    store: Annotated[LocalArtifactStore, Depends(get_artifact_store)],
    gateway: Annotated[InferenceGatewayService, Depends(get_inference_gateway)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> InferenceHttpResponse:
    await enforce_rate_limit(request, response, "inference", principal.actor_label)

    shape_tuple = tuple(int(d) for d in payload.shape)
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
    dtype = TensorDType(payload.dtype)
    if elem_count * dtype.itemsize > settings.max_inference_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="Inference tensor payload exceeds maximum allowed size.",
        )
    try:
        raw_bytes = struct.pack(f"<{elem_count}{dtype.struct_format}", *payload.data)
    except (OverflowError, struct.error) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Input tensor values cannot be encoded into requested dtype.",
        ) from exc

    infer_resp, used_prov, version_str, resolved_dep_id = await _execute_admitted_inference(
        request=request,
        model_id=model_id,
        principal=principal,
        store=store,
        gateway=gateway,
        shape_tuple=shape_tuple,
        dtype=dtype,
        tensor_name=payload.tensor_name,
        raw_bytes=raw_bytes,
        version_selector=payload.version,
        deployment_id_selector=payload.deployment_id,
        artifact_id_selector=payload.artifact_id,
        artifact_sha256_selector=payload.artifact_sha256,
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
    principal: Annotated[
        AuthenticatedPrincipal, Depends(require_permission(Permission.INFERENCE_EXECUTE))
    ],
    store: Annotated[LocalArtifactStore, Depends(get_artifact_store)],
    gateway: Annotated[InferenceGatewayService, Depends(get_inference_gateway)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> Response | InferenceHttpResponse:
    await enforce_rate_limit(request, response, "inference", principal.actor_label)
    validate_binary_content_type(request)
    meta = parse_binary_metadata(request, max_inference_bytes=settings.max_inference_bytes)
    raw_bytes = await read_exact_binary_body(
        request,
        expected_bytes=meta.expected_bytes,
        max_inference_bytes=settings.max_inference_bytes,
    )
    validate_binary_finite(raw_bytes, meta.dtype)

    infer_resp, used_prov, version_str, resolved_dep_id = await _execute_admitted_inference(
        request=request,
        model_id=model_id,
        principal=principal,
        store=store,
        gateway=gateway,
        shape_tuple=meta.shape,
        dtype=meta.dtype,
        tensor_name=meta.tensor_name,
        raw_bytes=raw_bytes,
        version_selector=meta.version,
        deployment_id_selector=meta.deployment_id,
        artifact_id_selector=meta.artifact_id,
        artifact_sha256_selector=meta.artifact_sha256,
        precision_selector=meta.precision,
        request_id_selector=meta.request_id,
        timeout_ms=meta.timeout_ms,
    )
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
