"""Protected operational runtime status and GPU memory telemetry endpoints."""

from __future__ import annotations

from dataclasses import asdict
from typing import Annotated

from engine.runtime.exceptions import EngineError
from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy import text

from backend.api.dependencies import (
    get_app_settings,
    get_inference_gateway,
    require_permission,
)
from backend.api.v1_schemas import RuntimeMemoryResponse, RuntimeStatusResponse
from backend.auth.permissions import AuthenticatedPrincipal, Permission
from backend.core.config import Settings
from backend.deployments.controller import DeploymentController
from backend.rate_limiting.redis_client import RedisManager
from backend.services.inference import InferenceGatewayService

router = APIRouter(prefix="/runtime", tags=["runtime"])


@router.get(
    "/status",
    response_model=RuntimeStatusResponse,
    summary="Detailed infrastructure & worker readiness (protected)",
)
async def runtime_status(
    request: Request,
    _principal: Annotated[
        AuthenticatedPrincipal, Depends(require_permission(Permission.RUNTIME_READ))
    ],
    settings: Annotated[Settings, Depends(get_app_settings)],
    gateway: Annotated[InferenceGatewayService, Depends(get_inference_gateway)],
) -> RuntimeStatusResponse:
    db_ready = False
    factory = getattr(request.app.state, "db_session_factory", None)
    if factory is not None:
        try:
            async with factory() as session:
                await session.execute(text("SELECT 1"))
            db_ready = True
        except Exception:
            db_ready = False

    redis_ready = False
    redis_mgr: RedisManager | None = getattr(request.app.state, "redis_manager", None)
    if redis_mgr is not None:
        ok, _ = await redis_mgr.ping()
        redis_ready = ok

    if gateway.runtime is not None:
        rh = gateway.runtime.health_check()
        bs_metrics = gateway.runtime.get_batch_scheduler_metrics()
        mm = gateway.runtime.get_memory_management_metrics()
        return RuntimeStatusResponse(
            application_status="ok",
            database_ready=db_ready,
            redis_ready=redis_ready,
            inference_enabled=settings.inference_enabled,
            worker_status=rh.status,
            worker_alive=rh.worker_alive,
            worker_pid=rh.worker_pid,
            loaded_models=rh.loaded_models,
            ready_models=rh.ready_models,
            queue_depth=rh.queue_depth,
            queue_capacity=rh.queue_capacity,
            counters=asdict(rh.counters),
            memory=asdict(rh.memory) if rh.memory is not None else None,
            batch_scheduler=asdict(bs_metrics) if bs_metrics is not None else None,
            memory_management=asdict(mm),
        )

    return RuntimeStatusResponse(
        application_status="ok",
        database_ready=db_ready,
        redis_ready=redis_ready,
        inference_enabled=settings.inference_enabled,
        worker_status="disabled",
        worker_alive=False,
        worker_pid=None,
        loaded_models=0,
        ready_models=0,
        queue_depth=0,
        queue_capacity=0,
        counters={},
        memory=None,
        memory_management=None,
    )


@router.get(
    "/memory",
    response_model=RuntimeMemoryResponse,
    summary="Protected GPU memory telemetry, reservations, OOM, eviction, and profiles",
)
async def runtime_memory(
    request: Request,
    _principal: Annotated[
        AuthenticatedPrincipal, Depends(require_permission(Permission.RUNTIME_READ))
    ],
    settings: Annotated[Settings, Depends(get_app_settings)],
    gateway: Annotated[InferenceGatewayService, Depends(get_inference_gateway)],
    refresh: Annotated[bool, Query(description="Refresh snapshot inside isolated worker.")] = False,
) -> RuntimeMemoryResponse:
    dep_ctrl: DeploymentController | None = getattr(
        request.app.state, "deployment_controller", None
    )
    adm_metrics = asdict(dep_ctrl.admission.metrics()) if dep_ctrl is not None else None

    if gateway.runtime is None:
        return RuntimeMemoryResponse(
            worker_alive=False,
            worker_generation=0,
            memory_management_enabled=settings.memory_management_enabled,
            eviction_enabled=settings.memory_eviction_enabled,
            snapshot=None,
            admission_metrics=adm_metrics,
            runtime_metrics=None,
            profiles=[],
        )

    snap_dict = None
    try:
        snap = gateway.runtime.get_gpu_memory_snapshot(refresh=refresh)
        snap_dict = snap.to_display_dict()
    except EngineError:
        snap_dict = None

    rt_metrics = asdict(gateway.runtime.get_memory_management_metrics())
    profiles = gateway.runtime.memory_profile_store.list_public_profiles(limit=64)
    rh = gateway.runtime.health_check()
    return RuntimeMemoryResponse(
        worker_alive=rh.worker_alive,
        worker_generation=gateway.runtime.worker_generation,
        memory_management_enabled=settings.memory_management_enabled,
        eviction_enabled=settings.memory_eviction_enabled,
        snapshot=snap_dict,
        admission_metrics=adm_metrics,
        runtime_metrics=rt_metrics,
        profiles=profiles,
    )
