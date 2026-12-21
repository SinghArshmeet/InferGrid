"""HTTP route definitions for Phase 1 operational and metadata endpoints."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse

from backend.api.schemas import (
    AppInfoResponse,
    ComponentStatus,
    HealthResponse,
    ReadinessResponse,
)
from backend.core.config import Settings

system_router = APIRouter(tags=["system"])
api_router = APIRouter(tags=["info"])


def _get_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


@system_router.get(
    "/health",
    response_model=HealthResponse,
    summary="Liveness check",
    description="Confirms the HTTP process is alive and able to respond.",
)
async def health(request: Request) -> HealthResponse:
    """Return service liveness metadata."""
    settings = _get_settings(request)
    return HealthResponse(
        status="ok",
        service=settings.app_name,
        version=settings.app_version,
        timestamp=datetime.now(tz=UTC),
    )


@system_router.get(
    "/ready",
    response_model=ReadinessResponse,
    summary="Readiness check",
    description=(
        "Reports readiness strictly for initialized application components. "
        "Does not assert GPU, database, cache, or inference worker readiness."
    ),
    responses={
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "model": ReadinessResponse,
            "description": "One or more initialized components are not ready.",
        },
    },
)
async def ready(request: Request) -> JSONResponse:
    """Return aggregated readiness state for initialized components."""
    raw_components: dict[str, ComponentStatus] = getattr(request.app.state, "readiness", {})
    all_ready = bool(raw_components) and all(
        comp.status == "ready" for comp in raw_components.values()
    )
    overall: Literal["ready", "not_ready"] = "ready" if all_ready else "not_ready"
    payload = ReadinessResponse(
        status=overall,
        components=raw_components,
        timestamp=datetime.now(tz=UTC),
    )
    http_status = status.HTTP_200_OK if all_ready else status.HTTP_503_SERVICE_UNAVAILABLE
    return JSONResponse(status_code=http_status, content=payload.model_dump(mode="json"))


@api_router.get(
    "/info",
    response_model=AppInfoResponse,
    summary="Application metadata",
    description="Returns non-sensitive runtime configuration metadata.",
)
async def app_info(request: Request) -> AppInfoResponse:
    """Return non-sensitive metadata describing the running application."""
    settings = _get_settings(request)
    return AppInfoResponse(
        name=settings.app_name,
        version=settings.app_version,
        environment=settings.environment.value,
        debug=settings.debug,
        api_prefix=settings.api_prefix,
        log_level=settings.log_level.value,
        log_format=settings.resolved_log_format.value,
    )
