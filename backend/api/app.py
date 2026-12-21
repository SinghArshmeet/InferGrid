"""FastAPI application factory for InferGrid."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager

from fastapi import FastAPI

from backend.api.errors import register_exception_handlers
from backend.api.middleware import RequestCorrelationMiddleware
from backend.api.routes import api_router, system_router
from backend.api.schemas import ComponentStatus
from backend.core.config import Settings, get_settings
from backend.core.logging import configure_logging, get_logger

logger = get_logger(__name__)


def _build_lifespan(
    settings: Settings,
) -> Callable[[FastAPI], AbstractAsyncContextManager[None]]:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(
            level=settings.log_level,
            log_format=settings.resolved_log_format,
        )
        app.state.readiness = {
            "config": ComponentStatus(status="ready", detail="Settings validated."),
            "logging": ComponentStatus(
                status="ready",
                detail=f"Structured logging configured ({settings.resolved_log_format.value}).",
            ),
            "application_lifecycle": ComponentStatus(
                status="ready",
                detail="Application startup complete.",
            ),
        }
        logger.info(
            "application_startup",
            app_name=settings.app_name,
            version=settings.app_version,
            environment=settings.environment.value,
            log_format=settings.resolved_log_format.value,
        )
        try:
            yield
        finally:
            app.state.readiness["application_lifecycle"] = ComponentStatus(
                status="not_ready",
                detail="Application shutting down.",
            )
            logger.info(
                "application_shutdown",
                app_name=settings.app_name,
                version=settings.app_version,
            )

    return lifespan


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure a FastAPI application instance.

    Using an explicit factory keeps configuration injection straightforward
    for automated tests, local development, and production deployments.
    """
    resolved_settings = settings if settings is not None else get_settings()

    app = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        description=(
            "InferGrid control-plane API foundation. Inference backends, database "
            "persistence, authentication, and GPU workers are introduced in later phases."
        ),
        debug=resolved_settings.debug,
        openapi_url=f"{resolved_settings.api_prefix}/openapi.json",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=_build_lifespan(resolved_settings),
    )

    app.state.settings = resolved_settings
    app.state.readiness = {
        "config": ComponentStatus(status="ready", detail="Settings validated."),
        "logging": ComponentStatus(status="not_ready", detail="Awaiting startup lifespan."),
        "application_lifecycle": ComponentStatus(
            status="not_ready",
            detail="Awaiting startup lifespan.",
        ),
    }

    register_exception_handlers(app)
    app.add_middleware(RequestCorrelationMiddleware)

    app.include_router(system_router)
    app.include_router(api_router, prefix=resolved_settings.api_prefix)

    return app
