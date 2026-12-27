"""Authenticated REST API routes for persistent model deployment management."""

from __future__ import annotations

from typing import Annotated, NoReturn
from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response, status

from backend.api.dependencies import enforce_rate_limit, require_permission
from backend.api.v1_schemas import (
    ActiveDeploymentResponse,
    DeploymentAcceptedResponse,
    DeploymentActivateRequest,
    DeploymentCreateRequest,
    DeploymentEventResponse,
    DeploymentHealthResponse,
    DeploymentListResponse,
    DeploymentOperationResponse,
    DeploymentResponse,
    DeploymentRollbackRequest,
    DeploymentStopRequest,
)
from backend.auth.permissions import AuthenticatedPrincipal, Permission
from backend.core.logging import get_request_id
from backend.deployments.contracts import (
    DeploymentConfig,
    DeploymentOperationRecord,
    DeploymentRecord,
)
from backend.deployments.exceptions import DeploymentError, DeploymentErrorCode
from backend.deployments.service import DeploymentService

router = APIRouter(prefix="/deployments", tags=["deployments"])
model_active_router = APIRouter(prefix="/models", tags=["deployments"])

_DEPLOYMENT_ERROR_HTTP: dict[DeploymentErrorCode, int] = {
    DeploymentErrorCode.NOT_FOUND: status.HTTP_404_NOT_FOUND,
    DeploymentErrorCode.OPERATION_NOT_FOUND: status.HTTP_404_NOT_FOUND,
    DeploymentErrorCode.INVALID_STATE_TRANSITION: status.HTTP_409_CONFLICT,
    DeploymentErrorCode.INVALID_CONFIGURATION: status.HTTP_400_BAD_REQUEST,
    DeploymentErrorCode.IDEMPOTENCY_CONFLICT: status.HTTP_409_CONFLICT,
    DeploymentErrorCode.OPERATION_IN_PROGRESS: status.HTTP_409_CONFLICT,
    DeploymentErrorCode.ACTIVATION_CONFLICT: status.HTTP_409_CONFLICT,
    DeploymentErrorCode.INSUFFICIENT_RESOURCES: status.HTTP_503_SERVICE_UNAVAILABLE,
    DeploymentErrorCode.TELEMETRY_UNAVAILABLE: status.HTTP_503_SERVICE_UNAVAILABLE,
    DeploymentErrorCode.DEVICE_UNAVAILABLE: status.HTTP_503_SERVICE_UNAVAILABLE,
    DeploymentErrorCode.HARDWARE_MISMATCH: status.HTTP_409_CONFLICT,
    DeploymentErrorCode.PRECISION_NOT_VALIDATED: status.HTTP_409_CONFLICT,
    DeploymentErrorCode.ARTIFACT_INVALID: status.HTTP_409_CONFLICT,
    DeploymentErrorCode.MODEL_NOT_ELIGIBLE: status.HTTP_409_CONFLICT,
    DeploymentErrorCode.DRAIN_TIMEOUT: status.HTTP_504_GATEWAY_TIMEOUT,
    DeploymentErrorCode.DEPLOYMENT_NOT_ACTIVE: status.HTTP_503_SERVICE_UNAVAILABLE,
    DeploymentErrorCode.DEPLOYMENT_DRAINING: status.HTTP_503_SERVICE_UNAVAILABLE,
    DeploymentErrorCode.ROLLBACK_INVALID: status.HTTP_400_BAD_REQUEST,
    DeploymentErrorCode.WORKER_UNAVAILABLE: status.HTTP_503_SERVICE_UNAVAILABLE,
    DeploymentErrorCode.LOAD_FAILED: status.HTTP_500_INTERNAL_SERVER_ERROR,
    DeploymentErrorCode.PERMISSION_DENIED: status.HTTP_403_FORBIDDEN,
    DeploymentErrorCode.OPERATION_TIMEOUT: status.HTTP_504_GATEWAY_TIMEOUT,
}


def get_deployment_service(request: Request) -> DeploymentService:
    svc: DeploymentService | None = getattr(request.app.state, "deployment_service", None)
    if svc is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Deployment manager is not enabled or initialized.",
        )
    return svc


def _raise_for_deployment_error(exc: DeploymentError) -> NoReturn:
    http_status = _DEPLOYMENT_ERROR_HTTP.get(exc.code, status.HTTP_500_INTERNAL_SERVER_ERROR)
    raise HTTPException(status_code=http_status, detail=exc.message) from exc


def _to_deployment_resp(dep: DeploymentRecord) -> DeploymentResponse:
    return DeploymentResponse(
        id=dep.id,
        model_id=dep.model_id,
        model_version_id=dep.model_version_id,
        artifact_id=dep.artifact_id,
        artifact_sha256=dep.artifact_sha256,
        backend=dep.backend,
        backend_version=dep.backend_version,
        device_type=dep.device_type,
        device_identity=dep.device_identity,
        precision=dep.precision,
        validated_batch_sizes=list(dep.validated_batch_sizes),
        validation_policy_version=dep.validation_policy_version,
        max_batch_size=dep.max_batch_size,
        deployment_config=dep.deployment_config,
        runtime_instance_key=dep.runtime_instance_key,
        desired_state=dep.desired_state.value,
        observed_state=dep.observed_state.value,
        generation=dep.generation,
        created_by_user_id=dep.created_by_user_id,
        created_by_actor=dep.created_by_actor,
        previous_deployment_id=dep.previous_deployment_id,
        created_at=dep.created_at,
        updated_at=dep.updated_at,
        activated_at=dep.activated_at,
        last_health_check_at=dep.last_health_check_at,
        failure_code=dep.failure_code,
        failure_reason=dep.failure_reason,
        retry_count=dep.retry_count,
    )


def _to_operation_resp(op: DeploymentOperationRecord) -> DeploymentOperationResponse:
    return DeploymentOperationResponse(
        id=op.id,
        operation_type=op.operation_type.value,
        idempotency_key=op.idempotency_key,
        deployment_id=op.deployment_id,
        actor=op.actor,
        status=op.status.value,
        correlation_id=op.correlation_id,
        result_summary=op.result_summary,
        failure_code=op.failure_code,
        failure_detail=op.failure_detail,
        deadline_at=op.deadline_at,
        created_at=op.created_at,
        started_at=op.started_at,
        completed_at=op.completed_at,
    )


@router.post(
    "",
    response_model=DeploymentAcceptedResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Create and schedule a persistent model deployment",
)
async def create_deployment(
    payload: DeploymentCreateRequest,
    request: Request,
    response: Response,
    principal: Annotated[
        AuthenticatedPrincipal, Depends(require_permission(Permission.DEPLOYMENTS_WRITE))
    ],
    svc: Annotated[DeploymentService, Depends(get_deployment_service)],
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
) -> DeploymentAcceptedResponse:
    await enforce_rate_limit(request, response, "api", principal.actor_label)
    cfg = DeploymentConfig(
        warmup_iterations=payload.warmup_iterations,
        drain_timeout_s=payload.drain_timeout_s,
        operation_timeout_s=payload.operation_timeout_s,
        auto_activate=payload.auto_activate,
        estimated_vram_mib=payload.estimated_vram_mib,
        validation_batch_size=payload.validation_batch_size,
        require_memory_telemetry=payload.require_memory_telemetry,
        unload_previous_on_activate=payload.unload_previous_on_activate,
        max_retries=payload.max_retries,
        allow_tf32=payload.allow_tf32,
        onnx_graph_opt_level=payload.onnx_graph_opt_level,
        onnx_enable_io_binding=payload.onnx_enable_io_binding,
        onnx_cudnn_conv_algo_search=payload.onnx_cudnn_conv_algo_search,
        trt_source_onnx_sha256=payload.trt_source_onnx_sha256,
        trt_profile_id=payload.trt_profile_id,
        trt_builder_opt_level=payload.trt_builder_opt_level,
        trt_workspace_limit_bytes=payload.trt_workspace_limit_bytes,
        trt_fp16_io=payload.trt_fp16_io,
    )
    try:
        dep, op, created = await svc.create_and_schedule_deployment(
            principal=principal,
            model_id=payload.model_id,
            version=payload.version,
            artifact_id=payload.artifact_id,
            artifact_sha256=payload.artifact_sha256,
            device_type=payload.device_type,
            precision=payload.precision,
            max_batch_size=payload.max_batch_size,
            config=cfg,
            idempotency_key=idempotency_key.strip() if idempotency_key else None,
            correlation_id=get_request_id(),
        )
    except DeploymentError as exc:
        _raise_for_deployment_error(exc)
    return DeploymentAcceptedResponse(
        deployment_id=dep.id,
        operation_id=op.id,
        operation_status=op.status.value,
        replayed=not created,
    )


@router.get(
    "",
    response_model=DeploymentListResponse,
    summary="List authorized deployments",
)
async def list_deployments(
    request: Request,
    response: Response,
    principal: Annotated[
        AuthenticatedPrincipal, Depends(require_permission(Permission.DEPLOYMENTS_READ))
    ],
    svc: Annotated[DeploymentService, Depends(get_deployment_service)],
    model_id: Annotated[UUID | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> DeploymentListResponse:
    await enforce_rate_limit(request, response, "api", principal.actor_label)
    try:
        deps = await svc.list_deployments(principal, model_id=model_id, limit=limit, offset=offset)
    except DeploymentError as exc:
        _raise_for_deployment_error(exc)
    return DeploymentListResponse(
        items=[_to_deployment_resp(d) for d in deps],
        limit=limit,
        offset=offset,
    )


@router.get(
    "/operations/{operation_id}",
    response_model=DeploymentOperationResponse,
    summary="Inspect status and outcome of an async deployment operation",
)
async def get_operation(
    operation_id: UUID,
    request: Request,
    response: Response,
    principal: Annotated[
        AuthenticatedPrincipal, Depends(require_permission(Permission.DEPLOYMENTS_READ))
    ],
    svc: Annotated[DeploymentService, Depends(get_deployment_service)],
) -> DeploymentOperationResponse:
    await enforce_rate_limit(request, response, "api", principal.actor_label)
    try:
        op = await svc.get_operation(operation_id, principal)
    except DeploymentError as exc:
        _raise_for_deployment_error(exc)
    return _to_operation_resp(op)


@router.get(
    "/{deployment_id}",
    response_model=DeploymentResponse,
    summary="Get details of a deployment",
)
async def get_deployment(
    deployment_id: UUID,
    request: Request,
    response: Response,
    principal: Annotated[
        AuthenticatedPrincipal, Depends(require_permission(Permission.DEPLOYMENTS_READ))
    ],
    svc: Annotated[DeploymentService, Depends(get_deployment_service)],
) -> DeploymentResponse:
    await enforce_rate_limit(request, response, "api", principal.actor_label)
    try:
        dep = await svc.get_deployment(deployment_id, principal)
    except DeploymentError as exc:
        _raise_for_deployment_error(exc)
    return _to_deployment_resp(dep)


@router.post(
    "/{deployment_id}/activate",
    response_model=DeploymentAcceptedResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Atomically activate a READY deployment",
)
async def activate_deployment(
    deployment_id: UUID,
    request: Request,
    response: Response,
    principal: Annotated[
        AuthenticatedPrincipal, Depends(require_permission(Permission.DEPLOYMENTS_WRITE))
    ],
    svc: Annotated[DeploymentService, Depends(get_deployment_service)],
    payload: DeploymentActivateRequest | None = None,
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
) -> DeploymentAcceptedResponse:
    await enforce_rate_limit(request, response, "api", principal.actor_label)
    try:
        op, created = await svc.schedule_activate(
            deployment_id=deployment_id,
            principal=principal,
            expected_generation=payload.expected_generation if payload else None,
            idempotency_key=idempotency_key.strip() if idempotency_key else None,
            correlation_id=get_request_id(),
        )
    except DeploymentError as exc:
        _raise_for_deployment_error(exc)
    return DeploymentAcceptedResponse(
        deployment_id=deployment_id,
        operation_id=op.id,
        operation_status=op.status.value,
        replayed=not created,
    )


@router.post(
    "/{deployment_id}/stop",
    response_model=DeploymentAcceptedResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Gracefully drain and stop a deployment",
)
async def stop_deployment(
    deployment_id: UUID,
    request: Request,
    response: Response,
    principal: Annotated[
        AuthenticatedPrincipal, Depends(require_permission(Permission.DEPLOYMENTS_WRITE))
    ],
    svc: Annotated[DeploymentService, Depends(get_deployment_service)],
    payload: DeploymentStopRequest | None = None,
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
) -> DeploymentAcceptedResponse:
    await enforce_rate_limit(request, response, "api", principal.actor_label)
    try:
        op, created = await svc.schedule_stop(
            deployment_id=deployment_id,
            principal=principal,
            drain_timeout_s=payload.drain_timeout_s if payload else None,
            idempotency_key=idempotency_key.strip() if idempotency_key else None,
            correlation_id=get_request_id(),
        )
    except DeploymentError as exc:
        _raise_for_deployment_error(exc)
    return DeploymentAcceptedResponse(
        deployment_id=deployment_id,
        operation_id=op.id,
        operation_status=op.status.value,
        replayed=not created,
    )


@router.post(
    "/{deployment_id}/restart",
    response_model=DeploymentAcceptedResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Stop, re-validate, and restart a deployment",
)
async def restart_deployment(
    deployment_id: UUID,
    request: Request,
    response: Response,
    principal: Annotated[
        AuthenticatedPrincipal, Depends(require_permission(Permission.DEPLOYMENTS_WRITE))
    ],
    svc: Annotated[DeploymentService, Depends(get_deployment_service)],
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
) -> DeploymentAcceptedResponse:
    await enforce_rate_limit(request, response, "api", principal.actor_label)
    try:
        op, created = await svc.schedule_restart(
            deployment_id=deployment_id,
            principal=principal,
            idempotency_key=idempotency_key.strip() if idempotency_key else None,
            correlation_id=get_request_id(),
        )
    except DeploymentError as exc:
        _raise_for_deployment_error(exc)
    return DeploymentAcceptedResponse(
        deployment_id=deployment_id,
        operation_id=op.id,
        operation_status=op.status.value,
        replayed=not created,
    )


@router.post(
    "/{deployment_id}/rollback",
    response_model=DeploymentAcceptedResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Rollback active traffic to a previously healthy authorized deployment",
)
async def rollback_deployment(
    deployment_id: UUID,
    payload: DeploymentRollbackRequest,
    request: Request,
    response: Response,
    principal: Annotated[
        AuthenticatedPrincipal, Depends(require_permission(Permission.DEPLOYMENTS_WRITE))
    ],
    svc: Annotated[DeploymentService, Depends(get_deployment_service)],
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
) -> DeploymentAcceptedResponse:
    await enforce_rate_limit(request, response, "api", principal.actor_label)
    try:
        op, created = await svc.schedule_rollback(
            source_deployment_id=deployment_id,
            target_deployment_id=payload.target_deployment_id,
            principal=principal,
            reason=payload.reason,
            idempotency_key=idempotency_key.strip() if idempotency_key else None,
            correlation_id=get_request_id(),
        )
    except DeploymentError as exc:
        _raise_for_deployment_error(exc)
    return DeploymentAcceptedResponse(
        deployment_id=payload.target_deployment_id,
        operation_id=op.id,
        operation_status=op.status.value,
        replayed=not created,
    )


@router.get(
    "/{deployment_id}/health",
    response_model=DeploymentHealthResponse,
    summary="Lightweight deployment health and drain telemetry",
)
async def deployment_health(
    deployment_id: UUID,
    request: Request,
    response: Response,
    principal: Annotated[
        AuthenticatedPrincipal, Depends(require_permission(Permission.DEPLOYMENTS_READ))
    ],
    svc: Annotated[DeploymentService, Depends(get_deployment_service)],
) -> DeploymentHealthResponse:
    await enforce_rate_limit(request, response, "api", principal.actor_label)
    try:
        h = await svc.get_health(deployment_id, principal)
    except DeploymentError as exc:
        _raise_for_deployment_error(exc)
    return DeploymentHealthResponse(
        deployment_id=h.deployment_id,
        model_id=h.model_id,
        observed_state=h.observed_state.value,
        desired_state=h.desired_state.value,
        worker_available=h.worker_available,
        model_ready=h.model_ready,
        warmup_completed=h.warmup_completed,
        is_routed_active=h.is_routed_active,
        is_draining=h.is_draining,
        in_flight_requests=h.in_flight_requests,
        activation_generation=h.activation_generation,
        last_successful_inference_at=h.last_successful_inference_at,
        last_health_check_at=h.last_health_check_at,
        recent_failure_code=h.recent_failure_code,
        recent_failure_reason=h.recent_failure_reason,
        memory=h.memory,
    )


@router.get(
    "/{deployment_id}/events",
    response_model=list[DeploymentEventResponse],
    summary="List append-only audit events for a deployment",
)
async def deployment_events(
    deployment_id: UUID,
    request: Request,
    response: Response,
    principal: Annotated[
        AuthenticatedPrincipal, Depends(require_permission(Permission.DEPLOYMENTS_READ))
    ],
    svc: Annotated[DeploymentService, Depends(get_deployment_service)],
    limit: Annotated[int, Query(ge=1, le=200)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[DeploymentEventResponse]:
    await enforce_rate_limit(request, response, "api", principal.actor_label)
    try:
        events = await svc.list_events(deployment_id, principal, limit=limit, offset=offset)
    except DeploymentError as exc:
        _raise_for_deployment_error(exc)
    return [
        DeploymentEventResponse(
            id=e.id,
            deployment_id=e.deployment_id,
            event_type=e.event_type,
            previous_state=e.previous_state,
            new_state=e.new_state,
            actor=e.actor,
            correlation_id=e.correlation_id,
            metadata=e.metadata,
            failure_info=e.failure_info,
            created_at=e.created_at,
        )
        for e in events
    ]


@model_active_router.get(
    "/{model_id}/active-deployment",
    response_model=ActiveDeploymentResponse,
    summary="Get the authoritative default active deployment for a model",
)
async def get_model_active_deployment(
    model_id: UUID,
    request: Request,
    response: Response,
    principal: Annotated[
        AuthenticatedPrincipal, Depends(require_permission(Permission.DEPLOYMENTS_READ))
    ],
    svc: Annotated[DeploymentService, Depends(get_deployment_service)],
) -> ActiveDeploymentResponse:
    await enforce_rate_limit(request, response, "api", principal.actor_label)
    try:
        res = await svc.get_active_deployment(model_id, principal)
    except DeploymentError as exc:
        _raise_for_deployment_error(exc)
    if res is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No active deployment configured for model '{model_id}'.",
        )
    route, dep = res
    return ActiveDeploymentResponse(
        model_id=route.model_id,
        active_deployment_id=route.active_deployment_id,
        activation_generation=route.activation_generation,
        activated_by=route.activated_by,
        activated_at=route.activated_at,
        deployment=_to_deployment_resp(dep),
    )
