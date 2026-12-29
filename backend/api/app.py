"""FastAPI application factory for InferGrid."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.errors import register_exception_handlers
from backend.api.middleware import RequestCorrelationMiddleware, RequestSizeLimitMiddleware
from backend.api.routes import api_router, system_router
from backend.api.routes_v1 import (
    api_keys,
    auth,
    deployments,
    inference,
    models,
    runtime,
    versions,
)
from backend.api.schemas import ComponentStatus
from backend.core.config import AppEnvironment, Settings, get_settings
from backend.core.logging import configure_logging, get_logger
from backend.core.profiling import EventLoopLagMonitor, RequestProfiler
from backend.database.configuration import DatabaseSettings
from backend.database.session import (
    create_engine_from_settings,
    create_session_factory,
    get_pool_diagnostics,
)
from backend.deployments.admission import ResourceAdmissionController
from backend.deployments.controller import DeploymentController
from backend.deployments.reconciliation import DeploymentReconciler
from backend.deployments.routing import DeploymentRouter
from backend.deployments.service import DeploymentService
from backend.rate_limiting.limiter import RedisRateLimiter
from backend.rate_limiting.policies import build_default_policies
from backend.rate_limiting.redis_client import RedisManager
from backend.services.inference import InferenceGatewayService
from backend.services.metadata_cache import ImmutableMetadataCache
from backend.services.startup import load_startup_models
from backend.storage.local import LocalArtifactStore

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
        readiness: dict[str, ComponentStatus] = {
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

        # Initialize optional PostgreSQL, Redis, storage, worker, and startup models
        # with guaranteed cleanup of any partial resources on failure.
        db_engine = None
        redis_mgr: RedisManager | None = None
        owned_runtime = None
        dep_controller: DeploymentController | None = None
        lag_monitor: EventLoopLagMonitor | None = getattr(app.state, "event_loop_lag_monitor", None)
        if lag_monitor is not None:
            lag_monitor.start()
        try:
            if settings.database_url is not None:
                db_kwargs: dict[str, object] = {
                    "database_url": settings.database_url,
                    "db_pool_pre_ping": settings.db_pool_pre_ping,
                    "db_pool_recycle_s": settings.db_pool_recycle_s,
                }
                if settings.db_pool_size is not None:
                    db_kwargs["db_pool_size"] = settings.db_pool_size
                if settings.db_max_overflow is not None:
                    db_kwargs["db_max_overflow"] = settings.db_max_overflow
                if settings.db_pool_timeout_s is not None:
                    db_kwargs["db_pool_timeout_s"] = settings.db_pool_timeout_s
                db_settings = DatabaseSettings(**db_kwargs)  # type: ignore[arg-type]
                db_engine = create_engine_from_settings(
                    db_settings,
                    enable_sql_profiling=settings.request_profiling_enabled,
                )
                app.state.db_engine = db_engine
                app.state.db_session_factory = create_session_factory(db_engine)
                app.state.db_pool_diagnostics = get_pool_diagnostics(db_engine)
                readiness["database"] = ComponentStatus(
                    status="ready",
                    detail="PostgreSQL async pool initialized.",
                )

            if settings.redis_url is not None:
                redis_mgr = RedisManager(settings.redis_url)
                redis_mgr.start()
                app.state.redis_manager = redis_mgr
                app.state.rate_limiter = RedisRateLimiter(redis_mgr)
                ok, msg = await redis_mgr.ping()
                readiness["redis"] = ComponentStatus(
                    status="ready" if ok else "not_ready",
                    detail=msg,
                )

            app.state.artifact_store = LocalArtifactStore(
                settings.artifact_store_root,
                max_artifact_bytes=settings.max_upload_bytes,
            )

            if settings.startup_models and not settings.inference_enabled:
                raise RuntimeError(
                    "startup_models configured while inference_enabled is False. "
                    "Set INFERGRID_INFERENCE_ENABLED=true explicitly."
                )

            if settings.inference_enabled and app.state.inference_gateway.runtime is None:
                from engine.batching.contracts import BatchingConfig
                from engine.memory.contracts import MemoryManagementConfig, mib_to_bytes
                from engine.runtime.manager import RuntimeManager

                batch_cfg = BatchingConfig(
                    enabled=settings.batching_enabled,
                    max_batch_size=settings.batching_max_batch_size,
                    preferred_batch_sizes=tuple(settings.batching_preferred_batch_sizes),
                    max_queue_delay_ms=settings.batching_max_queue_delay_ms,
                    max_queue_requests=settings.batching_max_queue_requests,
                    max_queue_tensor_bytes=settings.batching_max_queue_tensor_bytes,
                    max_in_flight_batches=settings.batching_max_in_flight_batches,
                )
                mem_cfg = MemoryManagementConfig(
                    enabled=settings.memory_management_enabled,
                    gpu_headroom_bytes=mib_to_bytes(settings.deployment_gpu_headroom_mib),
                    cpu_headroom_bytes=mib_to_bytes(settings.deployment_cpu_headroom_mib),
                    elevated_threshold=settings.memory_elevated_threshold,
                    high_threshold=settings.memory_high_threshold,
                    critical_threshold=settings.memory_critical_threshold,
                    snapshot_max_age_ms=settings.memory_snapshot_max_age_ms,
                    max_pending_reservations=settings.memory_max_pending_reservations,
                    eviction_enabled=settings.memory_eviction_enabled,
                    profile_store_max_entries=settings.memory_profile_store_max_entries,
                    max_oom_retries=settings.memory_max_oom_retries,
                )
                rt = RuntimeManager(
                    batching_config=batch_cfg,
                    memory_config=mem_cfg,
                    trt_manifest_signing_key=settings.trt_manifest_signing_key,
                )
                rt.start()
                owned_runtime = rt
                app.state.inference_gateway = InferenceGatewayService(rt)
                readiness["inference_worker"] = ComponentStatus(
                    status="ready",
                    detail="Isolated inference worker started.",
                )

            if settings.startup_models:
                if app.state.db_session_factory is None:
                    raise RuntimeError("startup_models requires database_url to be configured.")
                gw: InferenceGatewayService = app.state.inference_gateway
                if gw.runtime is None:
                    raise RuntimeError("startup_models requires an active inference runtime.")
                loaded = await load_startup_models(
                    configs=settings.startup_models,
                    session_factory=app.state.db_session_factory,
                    store=app.state.artifact_store,
                    runtime=gw.runtime,
                    gateway=gw,
                )
                readiness["models"] = ComponentStatus(
                    status="ready",
                    detail=f"Loaded and warmed {len(loaded)} configured model version(s).",
                )

            if settings.deployment_manager_enabled:
                if app.state.db_session_factory is None:
                    raise RuntimeError(
                        "deployment_manager_enabled requires database_url to be configured."
                    )
                from engine.memory.contracts import MemoryManagementConfig, mib_to_bytes

                dep_router = DeploymentRouter()
                adm_mem_cfg = MemoryManagementConfig(
                    enabled=settings.memory_management_enabled,
                    gpu_headroom_bytes=mib_to_bytes(settings.deployment_gpu_headroom_mib),
                    cpu_headroom_bytes=mib_to_bytes(settings.deployment_cpu_headroom_mib),
                    elevated_threshold=settings.memory_elevated_threshold,
                    high_threshold=settings.memory_high_threshold,
                    critical_threshold=settings.memory_critical_threshold,
                    snapshot_max_age_ms=settings.memory_snapshot_max_age_ms,
                    max_pending_reservations=settings.memory_max_pending_reservations,
                    eviction_enabled=settings.memory_eviction_enabled,
                    profile_store_max_entries=settings.memory_profile_store_max_entries,
                    max_oom_retries=settings.memory_max_oom_retries,
                )
                runtime_obj = app.state.inference_gateway.runtime
                shared_store = getattr(runtime_obj, "memory_profile_store", None)
                ws_provider = (
                    (lambda: int(runtime_obj.active_workspace_bytes))
                    if runtime_obj is not None and hasattr(runtime_obj, "active_workspace_bytes")
                    else None
                )
                admission = ResourceAdmissionController(
                    gpu_headroom_mib=settings.deployment_gpu_headroom_mib,
                    cpu_headroom_mib=settings.deployment_cpu_headroom_mib,
                    memory_config=adm_mem_cfg,
                    profile_store=shared_store,
                    workspace_bytes_provider=ws_provider,
                )
                if runtime_obj is not None and hasattr(
                    runtime_obj, "set_load_reserved_bytes_provider"
                ):
                    runtime_obj.set_load_reserved_bytes_provider(
                        lambda: int(admission.reserved_gpu_bytes)
                    )
                dep_controller = DeploymentController(
                    session_factory=app.state.db_session_factory,
                    store=app.state.artifact_store,
                    gateway=app.state.inference_gateway,
                    router=dep_router,
                    admission=admission,
                )
                dep_service = DeploymentService(
                    session_factory=app.state.db_session_factory,
                    store=app.state.artifact_store,
                    controller=dep_controller,
                )
                dep_reconciler = DeploymentReconciler(
                    session_factory=app.state.db_session_factory,
                    controller=dep_controller,
                )
                app.state.deployment_router = dep_router
                app.state.deployment_controller = dep_controller
                app.state.deployment_service = dep_service
                app.state.deployment_reconciler = dep_reconciler
                readiness["deployment_manager"] = ComponentStatus(
                    status="ready",
                    detail="Persistent deployment manager initialized.",
                )
                if settings.deployment_reconcile_on_startup and (
                    app.state.inference_gateway.runtime is not None
                ):
                    rec = await dep_reconciler.reconcile(
                        actor="startup_reconciler",
                        startup=True,
                    )
                    logger.info("deployment_startup_reconciled", **rec)
        except Exception:
            if dep_controller is not None:
                await dep_controller.shutdown()
            app.state.deployment_router = None
            app.state.deployment_controller = None
            app.state.deployment_service = None
            app.state.deployment_reconciler = None
            if owned_runtime is not None:
                owned_runtime.shutdown()
            app.state.inference_gateway.clear_provenance()
            if redis_mgr is not None:
                await redis_mgr.close()
                app.state.redis_manager = None
                app.state.rate_limiter = None
            if db_engine is not None:
                await db_engine.dispose()
                app.state.db_engine = None
                app.state.db_session_factory = None
            if lag_monitor is not None:
                await lag_monitor.stop()
            raise

        app.state.readiness = readiness
        logger.info(
            "application_startup",
            app_name=settings.app_name,
            version=settings.app_version,
            environment=settings.environment.value,
            log_format=settings.resolved_log_format.value,
            database_configured=settings.database_url is not None,
            redis_configured=settings.redis_url is not None,
            inference_enabled=settings.inference_enabled,
        )
        try:
            yield
        finally:
            app.state.readiness["application_lifecycle"] = ComponentStatus(
                status="not_ready",
                detail="Application shutting down.",
            )
            if dep_controller is not None:
                await dep_controller.shutdown()
            gateway: InferenceGatewayService = app.state.inference_gateway
            if gateway.runtime is not None and settings.inference_enabled:
                if gateway.runtime.batch_scheduler is not None:
                    await gateway.runtime.batch_scheduler.shutdown()
                gateway.runtime.shutdown()
                gateway.clear_provenance()
            if redis_mgr is not None:
                await redis_mgr.close()
            if db_engine is not None:
                await db_engine.dispose()
            if lag_monitor is not None:
                await lag_monitor.stop()
            logger.info(
                "application_shutdown",
                app_name=settings.app_name,
                version=settings.app_version,
            )

    return lifespan


def create_app(
    settings: Settings | None = None,
    *,
    inference_gateway: InferenceGatewayService | None = None,
) -> FastAPI:
    """Create and configure a FastAPI application instance.

    Using an explicit factory keeps configuration injection straightforward
    for automated tests, local development, and production deployments.
    """
    resolved_settings = settings if settings is not None else get_settings()

    is_production = resolved_settings.environment is AppEnvironment.PRODUCTION
    app = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        description=(
            "InferGrid self-hosted GPU AI inference & model deployment control-plane API."
        ),
        debug=resolved_settings.debug,
        openapi_url=None if is_production else f"{resolved_settings.api_prefix}/openapi.json",
        docs_url=None if is_production else "/docs",
        redoc_url=None if is_production else "/redoc",
        lifespan=_build_lifespan(resolved_settings),
    )

    app.state.settings = resolved_settings
    app.state.db_engine = None
    app.state.db_session_factory = None
    app.state.redis_manager = None
    app.state.rate_limiter = None
    app.state.artifact_store = LocalArtifactStore(
        resolved_settings.artifact_store_root,
        max_artifact_bytes=resolved_settings.max_upload_bytes,
    )
    app.state.inference_gateway = (
        inference_gateway if inference_gateway is not None else InferenceGatewayService(None)
    )
    app.state.deployment_router = None
    app.state.deployment_controller = None
    app.state.deployment_service = None
    app.state.deployment_reconciler = None
    app.state.rate_policies = build_default_policies(
        login_per_min=resolved_settings.rate_limit_login_per_min,
        api_per_min=resolved_settings.rate_limit_api_per_min,
        inference_per_min=resolved_settings.rate_limit_inference_per_min,
        upload_per_min=resolved_settings.rate_limit_upload_per_min,
    )
    app.state.readiness = {
        "config": ComponentStatus(status="ready", detail="Settings validated."),
        "logging": ComponentStatus(status="not_ready", detail="Awaiting startup lifespan."),
        "application_lifecycle": ComponentStatus(
            status="not_ready",
            detail="Awaiting startup lifespan.",
        ),
    }

    register_exception_handlers(app)
    app.add_middleware(
        RequestSizeLimitMiddleware,
        default_max_bytes=resolved_settings.max_http_request_bytes,
        inference_max_bytes=resolved_settings.max_http_inference_bytes,
        upload_max_bytes=resolved_settings.max_upload_bytes,
        api_prefix=resolved_settings.api_prefix,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=[
            "Authorization",
            "Content-Type",
            "X-API-Key",
            "X-Request-ID",
            "Idempotency-Key",
        ],
        expose_headers=[
            "X-Request-ID",
            "Retry-After",
            "X-RateLimit-Limit",
            "X-RateLimit-Remaining",
            "X-RateLimit-Policy",
        ],
    )
    profiler: RequestProfiler | None = (
        RequestProfiler(max_samples=resolved_settings.request_profiling_max_samples)
        if resolved_settings.request_profiling_enabled
        else None
    )
    app.state.inference_metadata_cache = (
        ImmutableMetadataCache(
            max_entries=resolved_settings.metadata_cache_max_entries,
            ttl_s=resolved_settings.metadata_cache_ttl_s,
        )
        if resolved_settings.metadata_cache_enabled
        else None
    )
    app.state.request_profiler = profiler
    app.state.event_loop_lag_monitor = (
        EventLoopLagMonitor(max_samples=resolved_settings.request_profiling_max_samples)
        if resolved_settings.request_profiling_enabled
        else None
    )
    app.add_middleware(RequestCorrelationMiddleware, profiler=profiler)

    prefix = resolved_settings.api_prefix
    app.include_router(system_router)
    app.include_router(api_router, prefix=prefix)
    app.include_router(auth.router, prefix=prefix)
    app.include_router(api_keys.router, prefix=prefix)
    app.include_router(models.router, prefix=prefix)
    app.include_router(versions.router, prefix=prefix)
    app.include_router(inference.router, prefix=prefix)
    app.include_router(runtime.router, prefix=prefix)
    app.include_router(deployments.router, prefix=prefix)
    app.include_router(deployments.model_active_router, prefix=prefix)

    return app
