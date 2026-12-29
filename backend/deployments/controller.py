"""Tracked async deployment controller orchestrating load, activation, drain, and rollback."""

from __future__ import annotations

import asyncio
import contextlib
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

from engine.contracts.configuration import DeviceKind, ModelIdentity, PrecisionKind
from engine.contracts.metadata import HardwareCapabilities, ModelLifecycleState
from engine.runtime.exceptions import EngineError, EngineErrorCode
from engine.runtime.precision import (
    extract_normalization_config,
    format_execution_config_signature,
)
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from backend.core.logging import get_logger
from backend.database.repositories.deployment_repo import DeploymentRepository
from backend.database.repositories.registry_repo import SqlAlchemyRegistryRepository
from backend.database.session import session_scope
from backend.deployments.admission import ResourceAdmissionController, estimate_required_memory_mib
from backend.deployments.contracts import (
    DeploymentConfig,
    DeploymentOperationRecord,
    DeploymentState,
    OperationStatus,
    OperationType,
)
from backend.deployments.exceptions import DeploymentError, DeploymentErrorCode
from backend.deployments.routing import DeploymentRouter
from backend.registry.contracts import (
    ArtifactRecord,
    ModelRecord,
    ModelVersionRecord,
    VersionStatus,
)
from backend.registry.exceptions import RegistryError, RegistryErrorCode
from backend.registry.service import ModelRegistryService
from backend.services.inference import InferenceGatewayService, LoadedModelProvenance
from backend.services.registry_adapter import (
    build_artifact_validation_snapshot,
    resolve_verified_model_spec,
)
from backend.storage.base import ArtifactStore

logger = get_logger(__name__)


def _map_registry_error(exc: RegistryError) -> DeploymentError:
    if exc.code is RegistryErrorCode.PRECISION_NOT_VALIDATED:
        return DeploymentError(DeploymentErrorCode.PRECISION_NOT_VALIDATED, exc.message)
    if exc.code in {
        RegistryErrorCode.ARTIFACT_MISSING,
        RegistryErrorCode.ARTIFACT_CORRUPT,
        RegistryErrorCode.CHECKSUM_MISMATCH,
    }:
        return DeploymentError(DeploymentErrorCode.ARTIFACT_INVALID, exc.message)
    return DeploymentError(DeploymentErrorCode.MODEL_NOT_ELIGIBLE, exc.message)


def _runtime_identity_from_key(runtime_key: str) -> ModelIdentity:
    if "#" in runtime_key:
        base, inst_id = runtime_key.split("#", 1)
        model_name, version = base.rsplit(":", 1)
        return ModelIdentity(model_id=model_name, version=version, instance_id=inst_id)
    model_name, version = runtime_key.rsplit(":", 1)
    return ModelIdentity(model_id=model_name, version=version)


async def verify_unload_model(
    rt: Any,
    ident: ModelIdentity,
) -> tuple[str, tuple[str, str] | None]:
    """Unload ``ident`` and verify absence without silently suppressing failures.

    Returns ``(outcome, error_info)`` where ``outcome`` is one of:
    - ``"unloaded"``: worker returned ``True`` and instance is no longer resident.
    - ``"already_absent"``: instance was already absent from runtime/worker.
    - ``"failed"``: unload raised, timed out, or returned ``False`` while still resident;
      ``error_info`` holds ``(sanitized_code, sanitized_message)``.
    """
    try:
        was_loaded = bool(rt.is_loaded(ident))
    except Exception as exc:
        return (
            "failed",
            ("unload_failed", f"Unable to inspect runtime state: {type(exc).__name__}"),
        )

    if not was_loaded:
        return ("already_absent", None)

    try:
        unloaded = await asyncio.to_thread(rt.unload_model, ident)
    except EngineError as exc:
        if exc.code is EngineErrorCode.WORKER_UNAVAILABLE:
            return ("failed", ("worker_unavailable", "Inference worker unavailable during unload."))
        if exc.code is EngineErrorCode.REQUEST_TIMEOUT:
            return ("failed", ("unload_timeout", "Model unload timed out."))
        return ("failed", (exc.code.value, exc.message))
    except Exception as exc:
        return ("failed", ("unload_failed", f"Unexpected unload error: {type(exc).__name__}."))

    try:
        still_loaded = bool(rt.is_loaded(ident))
    except Exception as exc:
        return (
            "failed",
            ("unload_failed", f"Could not verify unload completion: {type(exc).__name__}."),
        )

    if unloaded is True and not still_loaded:
        return ("unloaded", None)
    if unloaded is False and not still_loaded:
        return ("already_absent", None)
    return (
        "failed",
        (
            "unload_failed",
            f"Worker did not confirm unload completion (returned={unloaded!r}, "
            f"still_loaded={still_loaded}).",
        ),
    )


class DeploymentController:
    """Single-runtime deployment orchestrator with tracked async operations.

    Architectural guarantees:
    - No DB transaction is ever held open across model loading, warm-up, draining,
      or GPU inference.
    - All load/activate/rollback operations serialize through ``_op_lock`` (or
      bounded per-model / single-worker semantics) so two concurrent loads cannot
      both spend the same free VRAM or race activation routing updates.
    - Every background operation is tracked in ``_tasks`` with explicit deadlines
      and graceful cancellation during application shutdown.
    """

    def __init__(
        self,
        *,
        session_factory: async_sessionmaker[AsyncSession],
        store: ArtifactStore,
        gateway: InferenceGatewayService,
        router: DeploymentRouter,
        admission: ResourceAdmissionController | None = None,
        max_concurrent_operations: int = 4,
    ) -> None:
        self._session_factory = session_factory
        self._store = store
        self._gateway = gateway
        self._router = router
        self._admission = admission if admission is not None else ResourceAdmissionController()
        self._op_semaphore = asyncio.Semaphore(max_concurrent_operations)
        self._activation_lock = asyncio.Lock()
        # Strict acyclic lock order: reconciler._lock -> _activation_lock -> _runtime_ownership_lock
        # No database transaction is ever held while executing GPU loads under this lock.
        self._runtime_ownership_lock = asyncio.Lock()
        self._tasks: dict[UUID, asyncio.Task[None]] = {}
        self._task_deployments: dict[UUID, UUID] = {}
        self._active_dep_counts: dict[UUID, int] = {}
        self._shutting_down = False

    @property
    def runtime_ownership_lock(self) -> asyncio.Lock:
        """Shared ownership lock coordinating load, activate, unload, and stale cleanup."""
        return self._runtime_ownership_lock

    @property
    def active_operation_ids(self) -> frozenset[UUID]:
        """Snapshot of currently tracked in-flight operation IDs."""
        return frozenset(self._tasks.keys())

    @property
    def active_deployment_ids(self) -> frozenset[UUID]:
        """Snapshot of deployment IDs with live scheduled or direct controller operations."""
        return frozenset(self._task_deployments.values()) | frozenset(
            self._active_dep_counts.keys()
        )

    def _begin_direct_ownership(self, deployment_id: UUID) -> None:
        self._active_dep_counts[deployment_id] = self._active_dep_counts.get(deployment_id, 0) + 1

    def _end_direct_ownership(self, deployment_id: UUID) -> None:
        rem = self._active_dep_counts.get(deployment_id, 0) - 1
        if rem <= 0:
            self._active_dep_counts.pop(deployment_id, None)
        else:
            self._active_dep_counts[deployment_id] = rem

    @property
    def admission(self) -> ResourceAdmissionController:
        return self._admission

    @property
    def router(self) -> DeploymentRouter:
        return self._router

    def _require_runtime(self) -> Any:
        rt = self._gateway.runtime
        if rt is None:
            raise DeploymentError(
                DeploymentErrorCode.WORKER_UNAVAILABLE,
                "Inference runtime is not enabled or initialized.",
                retryable=True,
            )
        return rt

    async def probe_capabilities(
        self, *, device_type: str, device_index: int = 0, backend: str = "pytorch"
    ) -> HardwareCapabilities:
        rt = self._require_runtime()
        try:
            caps: HardwareCapabilities = await asyncio.to_thread(
                rt.get_hardware_capabilities,
                device_index=device_index,
                probe_cuda=(device_type == "cuda"),
                backend=backend,
            )
            return caps
        except EngineError as exc:
            raise DeploymentError(
                DeploymentErrorCode.WORKER_UNAVAILABLE,
                str(exc),
                retryable=True,
            ) from exc

    async def schedule_operation(
        self,
        *,
        operation_type: OperationType,
        deployment_id: UUID,
        actor: str,
        coro_factory: Any,
        idempotency_key: str | None = None,
        request_fingerprint: str | None = None,
        correlation_id: str | None = None,
        timeout_s: float = 120.0,
    ) -> tuple[DeploymentOperationRecord, bool]:
        """Persist and schedule a tracked async operation. Returns ``(op, created)``."""
        if self._shutting_down:
            raise DeploymentError(
                DeploymentErrorCode.WORKER_UNAVAILABLE,
                "Deployment controller is shutting down.",
            )
        op_id = uuid4()
        deadline_at = datetime.now(tz=UTC) + timedelta(seconds=timeout_s)
        async with session_scope(self._session_factory) as session:
            repo = DeploymentRepository(session)
            if idempotency_key is not None:
                existing = await repo.get_operation_by_idempotency_key(idempotency_key)
                if existing is not None:
                    if existing.request_fingerprint != request_fingerprint:
                        raise DeploymentError(
                            DeploymentErrorCode.IDEMPOTENCY_CONFLICT,
                            f"Idempotency key '{idempotency_key}' was already used with a "
                            "different request payload.",
                        )
                    return existing, False

            op = await repo.create_operation(
                operation_id=op_id,
                operation_type=operation_type,
                deployment_id=deployment_id,
                actor=actor,
                idempotency_key=idempotency_key,
                request_fingerprint=request_fingerprint,
                correlation_id=correlation_id,
                deadline_at=deadline_at,
            )

        task = asyncio.create_task(
            self._run_tracked_operation(op.id, timeout_s, coro_factory),
            name=f"infergrid-op-{operation_type.value}-{op.id}",
        )
        self._tasks[op.id] = task
        self._task_deployments[op.id] = deployment_id

        def _on_done(_t: asyncio.Task[None], oid: UUID = op.id) -> None:
            self._tasks.pop(oid, None)
            self._task_deployments.pop(oid, None)

        task.add_done_callback(_on_done)
        return op, True

    async def wait_for_operation(self, operation_id: UUID, timeout_s: float = 60.0) -> None:
        task = self._tasks.get(operation_id)
        if task is not None:
            await asyncio.wait_for(asyncio.shield(task), timeout=timeout_s)

    async def _run_tracked_operation(
        self,
        operation_id: UUID,
        timeout_s: float,
        coro_factory: Any,
    ) -> None:
        async with self._op_semaphore:
            async with session_scope(self._session_factory) as session:
                await DeploymentRepository(session).update_operation_status(
                    operation_id, status=OperationStatus.RUNNING
                )
            try:
                summary = await asyncio.wait_for(coro_factory(operation_id), timeout=timeout_s)
                async with session_scope(self._session_factory) as session:
                    await DeploymentRepository(session).update_operation_status(
                        operation_id,
                        status=OperationStatus.SUCCEEDED,
                        result_summary=summary if isinstance(summary, dict) else {},
                    )
            except TimeoutError:
                async with session_scope(self._session_factory) as session:
                    await DeploymentRepository(session).update_operation_status(
                        operation_id,
                        status=OperationStatus.FAILED,
                        failure_code=DeploymentErrorCode.OPERATION_TIMEOUT.value,
                        failure_detail=f"Operation timed out after {timeout_s:.1f}s.",
                    )
            except asyncio.CancelledError:
                async with session_scope(self._session_factory) as session:
                    await DeploymentRepository(session).update_operation_status(
                        operation_id,
                        status=OperationStatus.CANCELLED,
                        failure_code="cancelled",
                        failure_detail="Operation cancelled during shutdown or request.",
                    )
                raise
            except DeploymentError as exc:
                async with session_scope(self._session_factory) as session:
                    await DeploymentRepository(session).update_operation_status(
                        operation_id,
                        status=OperationStatus.FAILED,
                        failure_code=exc.code.value,
                        failure_detail=exc.message,
                    )
            except Exception as exc:
                logger.exception("deployment_operation_unhandled_error", op_id=str(operation_id))
                async with session_scope(self._session_factory) as session:
                    await DeploymentRepository(session).update_operation_status(
                        operation_id,
                        status=OperationStatus.FAILED,
                        failure_code=DeploymentErrorCode.LOAD_FAILED.value,
                        failure_detail=f"Unexpected error: {type(exc).__name__}",
                    )

    async def shutdown(self, timeout_s: float = 10.0) -> None:
        """Cancel and await all tracked background deployment operations."""
        self._shutting_down = True
        pending = list(self._tasks.values())
        for task in pending:
            task.cancel()
        if pending:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(
                    asyncio.gather(*pending, return_exceptions=True),
                    timeout=timeout_s,
                )
        self._tasks.clear()

    async def execute_deploy(
        self,
        *,
        deployment_id: UUID,
        actor: str,
        correlation_id: str | None = None,
        auto_activate: bool = True,
        expected_generation: int | None = None,
        expected_desired_states: frozenset[DeploymentState] | None = None,
        expected_deployment_generation: int | None = None,
        reason: str = "deploy",
    ) -> dict[str, Any]:
        """Full deploy pipeline: validate -> admit -> load -> warm -> health -> activate."""
        reservation_id: str | None = None
        loaded_identity: ModelIdentity | None = None
        loaded_into_worker = False
        prov_registered = False
        dep_cfg = DeploymentConfig()
        model_name = ""
        version_str = ""
        instance_id = str(deployment_id)

        self._begin_direct_ownership(deployment_id)
        try:
            # 1. Mark VALIDATING & load persisted deployment metadata (short DB tx).
            async with session_scope(self._session_factory) as session:
                dep_repo = DeploymentRepository(session)
                current = await dep_repo.lock_deployment_for_update(deployment_id)
                if current is None:
                    raise DeploymentError(
                        DeploymentErrorCode.NOT_FOUND,
                        f"Deployment '{deployment_id}' not found.",
                    )
                if (
                    expected_desired_states is not None
                    and current.desired_state not in expected_desired_states
                ):
                    raise DeploymentError(
                        DeploymentErrorCode.ACTIVATION_CONFLICT,
                        f"Deployment '{deployment_id}' desired_state changed to "
                        f"'{current.desired_state.value}' before recovery started.",
                    )
                if (
                    expected_deployment_generation is not None
                    and current.generation != expected_deployment_generation
                ):
                    raise DeploymentError(
                        DeploymentErrorCode.ACTIVATION_CONFLICT,
                        f"Deployment '{deployment_id}' generation changed from "
                        f"{expected_deployment_generation} to {current.generation}.",
                    )
                dep = await dep_repo.transition_state(
                    deployment_id,
                    new_observed_state=DeploymentState.VALIDATING,
                    event_type="deployment.validating",
                    actor=actor,
                    correlation_id=correlation_id,
                    scope_locked=True,
                )
                dep_cfg = DeploymentConfig.from_dict(dep.deployment_config)
                registry = ModelRegistryService(SqlAlchemyRegistryRepository(session), self._store)
                model = await self._load_eligible_model(registry, dep.model_id)
                version = await self._load_eligible_version(registry, model, dep.model_version_id)
                artifacts = await registry.list_artifacts_for_version(version.id)
                artifact = next((a for a in artifacts if a.id == dep.artifact_id), None)
                if (
                    artifact is None
                    or artifact.sha256_digest.lower() != dep.artifact_sha256.lower()
                ):
                    raise DeploymentError(
                        DeploymentErrorCode.ARTIFACT_INVALID,
                        "Registered artifact missing or digest mismatch during validation.",
                    )
                model_name = model.normalized_name
                version_str = version.version

            # 2. Query verified hardware capabilities strictly inside the isolated worker.
            caps = await self.probe_capabilities(device_type=dep.device_type, backend=dep.backend)
            if dep.device_type == "cuda":
                if not caps.cuda_available or not caps.device_hardware_identity:
                    raise DeploymentError(
                        DeploymentErrorCode.DEVICE_UNAVAILABLE,
                        "CUDA device is unavailable or hardware identity could not be verified.",
                    )
                verified_hw_id = caps.device_hardware_identity
                if dep.device_identity and dep.device_identity != verified_hw_id:
                    raise DeploymentError(
                        DeploymentErrorCode.HARDWARE_MISMATCH,
                        f"Deployment bound to '{dep.device_identity}', "
                        f"but worker GPU is '{verified_hw_id}'.",
                    )
            else:
                verified_hw_id = "cpu"

            # 3. Re-resolve artifact-specific validation & build engine ModelSpec (short DB tx).
            async with session_scope(self._session_factory) as session:
                registry = ModelRegistryService(SqlAlchemyRegistryRepository(session), self._store)
                model = await self._load_eligible_model(registry, dep.model_id)
                version = await self._load_eligible_version(registry, model, dep.model_version_id)
                try:
                    spec, artifact = await resolve_verified_model_spec(
                        registry=registry,
                        store=self._store,
                        model=model,
                        version=version,
                        backend_version=caps.backend_version,
                        device=DeviceKind(dep.device_type),
                        precision=PrecisionKind(dep.precision),
                        device_hardware_identity=verified_hw_id,
                        batch_size=dep_cfg.validation_batch_size,
                        require_validation_evidence=True,
                        max_batch_size=dep.max_batch_size,
                        warmup_iterations=dep_cfg.warmup_iterations,
                        artifact_id=dep.artifact_id,
                        artifact_sha256=dep.artifact_sha256,
                        instance_id=instance_id,
                        require_hardware_identity=(dep.device_type == "cuda"),
                        allow_tf32=dep_cfg.allow_tf32,
                        onnx_graph_opt_level=dep_cfg.onnx_graph_opt_level,
                        onnx_enable_io_binding=dep_cfg.onnx_enable_io_binding,
                        onnx_cudnn_conv_algo_search=dep_cfg.onnx_cudnn_conv_algo_search,
                        trt_source_onnx_sha256=dep_cfg.trt_source_onnx_sha256,
                        trt_profile_id=dep_cfg.trt_profile_id,
                        trt_builder_opt_level=dep_cfg.trt_builder_opt_level,
                        trt_workspace_limit_bytes=dep_cfg.trt_workspace_limit_bytes,
                        trt_fp16_io=dep_cfg.trt_fp16_io,
                    )
                except RegistryError as exc:
                    raise _map_registry_error(exc) from exc

            # 4. Serialized resource admission with provenance profile (or conservative floor).
            from engine.memory.contracts import ModelMemoryProfileKey

            in_shape = tuple(
                dep.max_batch_size if int(d) == -1 else int(d)
                for d in version.input_schema["shape"]
            )
            in_dtype = str(version.input_schema.get("dtype", "float32"))
            prof_key = ModelMemoryProfileKey(
                architecture=model.architecture,
                artifact_sha256=dep.artifact_sha256,
                backend=dep.backend,
                backend_version=caps.backend_version,
                device_type=dep.device_type,
                device_hardware_identity=verified_hw_id,
                gpu_architecture=verified_hw_id,
                precision=dep.precision,
                input_shape=in_shape,
                input_dtype=in_dtype,
                batch_size=dep.max_batch_size,
                allow_tf32=False,
            )
            est_mib = estimate_required_memory_mib(
                architecture=model.architecture,
                device_type=dep.device_type,
                precision=dep.precision,
                artifact_size_bytes=artifact.size_bytes,
                max_batch_size=dep.max_batch_size,
                override_mib=dep_cfg.estimated_vram_mib,
                profile_store=self._admission.profile_store,
                profile_key=prof_key,
                safety_multiplier=self._admission.config.workspace_safety_multiplier,
            )
            admission = await self._admission.admit_and_reserve(
                device_type=dep.device_type,
                capabilities=caps,
                estimated_required_mib=est_mib,
                require_telemetry=dep_cfg.require_memory_telemetry,
                worker_generation=int(getattr(self._gateway.runtime, "worker_generation", 0)),
                owner_id=str(deployment_id),
            )
            reservation_id = admission.reservation_id

            validated_batches = (
                sorted(spec.validation_snapshot.passed_batch_sizes)
                if spec.validation_snapshot is not None
                else []
            )
            async with session_scope(self._session_factory) as session:
                await DeploymentRepository(session).transition_state(
                    deployment_id,
                    new_observed_state=DeploymentState.LOADING,
                    event_type="deployment.loading",
                    actor=actor,
                    correlation_id=correlation_id,
                    device_identity=verified_hw_id,
                    backend_version=caps.backend_version,
                    validated_batch_sizes=validated_batches,
                    metadata={
                        "estimated_required_mib": est_mib,
                        "effective_available_mib": admission.effective_available_mib,
                        "hardware_identity": verified_hw_id,
                        "backend_version": caps.backend_version,
                    },
                )

            # 5. Load & warm inside isolated worker under runtime_ownership_lock
            #    (NO DB transaction open during GPU load/warm-up!).
            rt = self._require_runtime()
            loaded_identity = spec.identity
            async with self._runtime_ownership_lock:
                try:
                    status = await asyncio.to_thread(rt.load_model, spec)
                except EngineError as exc:
                    raise DeploymentError(
                        DeploymentErrorCode.LOAD_FAILED,
                        f"Worker failed to load deployment: {exc.message}",
                        retryable=exc.retryable,
                    ) from exc

                loaded_into_worker = True
                await self._admission.mark_reflected_in_device_free(reservation_id)
                if status.state is not ModelLifecycleState.READY:
                    raise DeploymentError(
                        DeploymentErrorCode.LOAD_FAILED,
                        f"Deployment failed to reach READY state (got '{status.state.value}').",
                    )

                prov = LoadedModelProvenance(
                    model_id=model.id,
                    normalized_name=model.normalized_name,
                    version_id=version.id,
                    version=version.version,
                    artifact_id=artifact.id,
                    artifact_sha256=artifact.sha256_digest,
                    device=dep.device_type,
                    precision=dep.precision,
                    validation_snapshot=spec.validation_snapshot,
                    deployment_id=deployment_id,
                    instance_id=instance_id,
                    backend=dep.backend,
                    device_hardware_identity=verified_hw_id,
                )
                self._gateway.register_loaded_provenance(prov)
                prov_registered = True

                await self._router.register_ready(
                    deployment_id=deployment_id,
                    model_id=model.id,
                    version=version.version,
                    runtime_instance_id=instance_id,
                    accepting=True,
                    activation_generation=dep.generation,
                )

            # Transition LOADING -> WARMING -> READY under global lock order:
            # models -> model_routing -> deployments.
            async with session_scope(self._session_factory) as session:
                repo = DeploymentRepository(session)
                current_pre_ready = await repo.lock_deployment_for_update(deployment_id)
                if current_pre_ready is None:
                    raise DeploymentError(
                        DeploymentErrorCode.NOT_FOUND,
                        f"Deployment '{deployment_id}' not found.",
                    )
                if expected_desired_states is not None:
                    if current_pre_ready.desired_state not in expected_desired_states:
                        raise DeploymentError(
                            DeploymentErrorCode.ACTIVATION_CONFLICT,
                            f"Deployment '{deployment_id}' desired_state changed to "
                            f"'{current_pre_ready.desired_state.value}' during recovery load.",
                        )
                    if (
                        expected_deployment_generation is not None
                        and current_pre_ready.generation != expected_deployment_generation
                    ):
                        raise DeploymentError(
                            DeploymentErrorCode.ACTIVATION_CONFLICT,
                            f"Deployment '{deployment_id}' generation changed from "
                            f"{expected_deployment_generation} to "
                            f"{current_pre_ready.generation} during recovery load.",
                        )
                await repo.transition_state(
                    deployment_id,
                    new_observed_state=DeploymentState.WARMING,
                    event_type="deployment.warming",
                    actor=actor,
                    correlation_id=correlation_id,
                    metadata={"warmup_duration_ms": status.warmup_duration_ms},
                    scope_locked=True,
                )
                await repo.transition_state(
                    deployment_id,
                    new_observed_state=DeploymentState.READY,
                    event_type="deployment.ready",
                    actor=actor,
                    correlation_id=correlation_id,
                    clear_failure=True,
                    reset_retry=True,
                    mark_health_check=True,
                    metadata={
                        "load_duration_ms": status.load_duration_ms,
                        "warmup_duration_ms": status.warmup_duration_ms,
                    },
                    scope_locked=True,
                )

            # 6. Activate atomically if requested.
            if auto_activate:
                act_res = await self.activate_deployment(
                    deployment_id=deployment_id,
                    actor=actor,
                    correlation_id=correlation_id,
                    expected_generation=expected_generation,
                    expected_deployment_generation=expected_deployment_generation,
                    require_desired_state=(
                        DeploymentState.ACTIVE if expected_desired_states is not None else None
                    ),
                    reason=reason,
                    unload_previous=dep_cfg.unload_previous_on_activate,
                )
                return act_res

            return {
                "deployment_id": str(deployment_id),
                "state": DeploymentState.READY.value,
                "load_duration_ms": status.load_duration_ms,
                "warmup_duration_ms": status.warmup_duration_ms,
            }
        except Exception as exc:
            # Release partial worker resources on failure before activation (verified).
            partial_cleanup_failed = False
            async with self._runtime_ownership_lock:
                if loaded_into_worker and loaded_identity is not None:
                    rt_opt = self._gateway.runtime
                    if rt_opt is not None:
                        outcome, err_info = await verify_unload_model(rt_opt, loaded_identity)
                        if outcome == "failed":
                            partial_cleanup_failed = True
                            logger.warning(
                                "deployment_partial_cleanup_failed",
                                deployment_id=str(deployment_id),
                                error_info=err_info,
                            )
                if not partial_cleanup_failed:
                    if prov_registered and model_name and version_str:
                        self._gateway.remove_provenance(
                            model_name, version_str, instance_id=instance_id
                        )
                    await self._router.unregister(deployment_id)

            code = (
                exc.code.value
                if isinstance(exc, DeploymentError)
                else DeploymentErrorCode.LOAD_FAILED.value
            )
            reason_msg = exc.message if isinstance(exc, DeploymentError) else str(exc)
            if partial_cleanup_failed:
                reason_msg = (
                    f"{reason_msg} (partial worker unload also failed; retained for recovery)"
                )
            # Do not overwrite an operator stop/replace when a guarded recovery loses CAS.
            if not (
                isinstance(exc, DeploymentError)
                and exc.code is DeploymentErrorCode.ACTIVATION_CONFLICT
                and expected_desired_states is not None
            ):
                with contextlib.suppress(Exception):
                    async with session_scope(self._session_factory) as session:
                        await DeploymentRepository(session).transition_state(
                            deployment_id,
                            new_observed_state=DeploymentState.FAILED,
                            event_type="deployment.failed",
                            actor=actor,
                            correlation_id=correlation_id,
                            failure_code=code,
                            failure_reason=reason_msg,
                            increment_retry=True,
                        )
            raise
        finally:
            self._end_direct_ownership(deployment_id)
            await self._admission.release(reservation_id)

    async def activate_deployment(
        self,
        *,
        deployment_id: UUID,
        actor: str,
        correlation_id: str | None = None,
        expected_generation: int | None = None,
        expected_deployment_generation: int | None = None,
        require_desired_state: DeploymentState | None = None,
        reason: str = "manual_activation",
        unload_previous: bool = True,
    ) -> dict[str, Any]:
        """Atomically activate a READY deployment and safely drain/unload the previous one."""
        async with self._activation_lock:
            async with session_scope(self._session_factory) as session:
                repo = DeploymentRepository(session)
                dep = await repo.get_deployment(deployment_id)
                if dep is None:
                    raise DeploymentError(
                        DeploymentErrorCode.NOT_FOUND,
                        f"Deployment '{deployment_id}' not found.",
                    )
                if dep.observed_state not in {DeploymentState.READY, DeploymentState.ACTIVE}:
                    raise DeploymentError(
                        DeploymentErrorCode.INVALID_STATE_TRANSITION,
                        f"Cannot activate deployment in state '{dep.observed_state.value}'.",
                    )

            rt = self._require_runtime()
            ident = _runtime_identity_from_key(dep.runtime_instance_key)
            if not rt.is_loaded(ident):
                raise DeploymentError(
                    DeploymentErrorCode.MODEL_NOT_ELIGIBLE,
                    f"Deployment '{deployment_id}' is not loaded in the runtime worker.",
                )

            # Linearization point 1: commit authoritative PostgreSQL routing update.
            async with session_scope(self._session_factory) as session:
                route, updated, old_dep_id = await DeploymentRepository(
                    session
                ).atomic_activate_route(
                    model_id=dep.model_id,
                    new_deployment_id=deployment_id,
                    actor=actor,
                    correlation_id=correlation_id,
                    expected_generation=expected_generation,
                    expected_deployment_generation=expected_deployment_generation,
                    require_desired_state=require_desired_state,
                    reason=reason,
                )

            # Linearization point 2: swap coherent in-memory route immediately after commit.
            try:
                async with self._runtime_ownership_lock:
                    await self._router.swap_active_route(
                        model_id=dep.model_id,
                        new_deployment_id=deployment_id,
                        activation_generation=route.activation_generation,
                    )
            except Exception as exc:
                # Compensation: mark newly committed route's deployment DEGRADED so reconciler
                # or operator clearly observes DB/memory divergence.
                with contextlib.suppress(Exception):
                    async with session_scope(self._session_factory) as session:
                        await DeploymentRepository(session).transition_state(
                            deployment_id,
                            new_observed_state=DeploymentState.DEGRADED,
                            event_type="deployment.routing_sync_failed",
                            actor="system",
                            correlation_id=correlation_id,
                            failure_code="routing_sync_failed",
                            failure_reason=str(exc),
                        )
                raise

            old_drained = True
            if old_dep_id is not None and unload_previous:
                old_drained = await self._drain_and_unload(
                    old_dep_id,
                    actor=actor,
                    correlation_id=correlation_id,
                    mark_stopped_desired=True,
                )

            return {
                "deployment_id": str(updated.id),
                "state": updated.observed_state.value,
                "activation_generation": route.activation_generation,
                "previous_deployment_id": str(old_dep_id) if old_dep_id is not None else None,
                "previous_drained": old_drained,
            }

    async def stop_deployment(
        self,
        *,
        deployment_id: UUID,
        actor: str,
        correlation_id: str | None = None,
        drain_timeout_s: float | None = None,
    ) -> dict[str, Any]:
        """Drain active requests and unload one deployment without affecting other models."""
        async with self._runtime_ownership_lock:
            async with session_scope(self._session_factory) as session:
                repo = DeploymentRepository(session)
                # Non-locking read for immutable model_id, then lock in global order:
                # models -> model_routing -> deployments.
                dep_probe = await repo.get_deployment(deployment_id)
                if dep_probe is None:
                    raise DeploymentError(
                        DeploymentErrorCode.NOT_FOUND,
                        f"Deployment '{deployment_id}' not found.",
                    )
                await repo.lock_model_routing_scope(dep_probe.model_id)
                dep = await repo.get_deployment(deployment_id, for_update=True)
                if dep is None:
                    raise DeploymentError(
                        DeploymentErrorCode.NOT_FOUND,
                        f"Deployment '{deployment_id}' not found.",
                    )
                await repo.clear_route_if_matches(dep.model_id, dep.id)
                dep_cfg = DeploymentConfig.from_dict(dep.deployment_config)
                if dep.observed_state in {
                    DeploymentState.READY,
                    DeploymentState.ACTIVE,
                    DeploymentState.DEGRADED,
                }:
                    await repo.transition_state(
                        deployment_id,
                        new_observed_state=DeploymentState.DRAINING,
                        desired_state=DeploymentState.STOPPED,
                        event_type="deployment.draining",
                        actor=actor,
                        correlation_id=correlation_id,
                        scope_locked=True,
                    )
                elif dep.observed_state not in {DeploymentState.STOPPED, DeploymentState.DRAINING}:
                    await repo.transition_state(
                        deployment_id,
                        new_observed_state=DeploymentState.STOPPED,
                        desired_state=DeploymentState.STOPPED,
                        event_type="deployment.stopped",
                        actor=actor,
                        correlation_id=correlation_id,
                        clear_failure=True,
                        scope_locked=True,
                    )
                elif dep.desired_state is not DeploymentState.STOPPED:
                    await repo.transition_state(
                        deployment_id,
                        new_observed_state=dep.observed_state,
                        desired_state=DeploymentState.STOPPED,
                        event_type="deployment.stop_requested",
                        actor=actor,
                        correlation_id=correlation_id,
                        scope_locked=True,
                    )
            await self._router.begin_drain(deployment_id)

        drained = await self._drain_and_unload(
            deployment_id,
            actor=actor,
            correlation_id=correlation_id,
            drain_timeout_s=drain_timeout_s or dep_cfg.drain_timeout_s,
            mark_stopped_desired=True,
        )
        return {
            "deployment_id": str(deployment_id),
            "state": DeploymentState.STOPPED.value if drained else DeploymentState.DRAINING.value,
            "drained": drained,
        }

    async def _drain_and_unload(
        self,
        deployment_id: UUID,
        *,
        actor: str,
        correlation_id: str | None = None,
        drain_timeout_s: float = 30.0,
        mark_stopped_desired: bool = True,
    ) -> bool:
        await self._router.begin_drain(deployment_id)
        drained = await self._router.wait_for_drain(deployment_id, timeout_s=drain_timeout_s)
        if not drained:
            logger.warning(
                "deployment_drain_timeout",
                deployment_id=str(deployment_id),
                timeout_s=drain_timeout_s,
            )
            async with session_scope(self._session_factory) as session:
                await DeploymentRepository(session).transition_state(
                    deployment_id,
                    new_observed_state=DeploymentState.DEGRADED,
                    desired_state=DeploymentState.STOPPED if mark_stopped_desired else None,
                    event_type="deployment.drain_timeout",
                    actor=actor,
                    correlation_id=correlation_id,
                    failure_code=DeploymentErrorCode.DRAIN_TIMEOUT.value,
                    failure_reason=(
                        f"Active requests did not complete within {drain_timeout_s:.1f}s; "
                        "resources retained safely until worker work finishes."
                    ),
                )
            return False

        async with session_scope(self._session_factory) as session:
            dep = await DeploymentRepository(session).get_deployment(deployment_id)
        unload_failed: tuple[str, str] | None = None
        if dep is not None:
            ident = _runtime_identity_from_key(dep.runtime_instance_key)
            rt = self._gateway.runtime
            async with self._runtime_ownership_lock:
                outcome: str
                err_info: tuple[str, str] | None
                if rt is None:
                    outcome, err_info = (
                        "failed",
                        ("worker_unavailable", "Inference runtime is unavailable during unload."),
                    )
                else:
                    outcome, err_info = await verify_unload_model(rt, ident)

                if outcome == "failed":
                    unload_failed = err_info or ("unload_failed", "Verified model unload failed.")
                else:
                    self._gateway.remove_provenance(
                        ident.model_id,
                        ident.version,
                        instance_id=ident.instance_id,
                    )
                    if outcome == "already_absent":
                        logger.info(
                            "deployment_unload_already_absent",
                            deployment_id=str(deployment_id),
                            runtime_key=dep.runtime_instance_key,
                        )
                    await self._router.unregister(deployment_id)
        else:
            async with self._runtime_ownership_lock:
                await self._router.unregister(deployment_id)

        if unload_failed is not None:
            err_code, err_msg = unload_failed
            logger.warning(
                "deployment_unload_failed",
                deployment_id=str(deployment_id),
                error_code=err_code,
                error_reason=err_msg,
            )
            # Preserve provenance & router slot (draining=True, accepting=False)
            # so no new requests are admitted and reconciliation can safely retry.
            async with session_scope(self._session_factory) as session:
                await DeploymentRepository(session).transition_state(
                    deployment_id,
                    new_observed_state=DeploymentState.DEGRADED,
                    desired_state=DeploymentState.STOPPED if mark_stopped_desired else None,
                    event_type="deployment.unload_failed",
                    actor=actor,
                    correlation_id=correlation_id,
                    failure_code=err_code,
                    failure_reason=err_msg,
                )
            return False

        async with session_scope(self._session_factory) as session:
            await DeploymentRepository(session).transition_state(
                deployment_id,
                new_observed_state=DeploymentState.STOPPED,
                desired_state=DeploymentState.STOPPED if mark_stopped_desired else None,
                event_type="deployment.stopped",
                actor=actor,
                correlation_id=correlation_id,
                clear_failure=True,
            )
        return True

    async def rollback_deployment(
        self,
        *,
        source_deployment_id: UUID,
        target_deployment_id: UUID,
        actor: str,
        reason: str,
        correlation_id: str | None = None,
    ) -> dict[str, Any]:
        """Re-validate an authorized previous deployment and switch traffic back safely."""
        async with session_scope(self._session_factory) as session:
            repo = DeploymentRepository(session)
            src = await repo.get_deployment(source_deployment_id)
            tgt = await repo.get_deployment(target_deployment_id)
            if src is None or tgt is None:
                raise DeploymentError(
                    DeploymentErrorCode.ROLLBACK_INVALID,
                    "Rollback source or target deployment not found.",
                )
            if src.model_id != tgt.model_id:
                raise DeploymentError(
                    DeploymentErrorCode.ROLLBACK_INVALID,
                    "Rollback target must belong to the same logical model.",
                )
            if src.id == tgt.id:
                raise DeploymentError(
                    DeploymentErrorCode.ROLLBACK_INVALID,
                    "Rollback target must differ from the source deployment.",
                )
            route = await repo.get_route(src.model_id)
            expected_gen = route.activation_generation if route is not None else None
            await repo.append_event(
                deployment_id=tgt.id,
                event_type="deployment.rollback_requested",
                previous_state=tgt.observed_state.value,
                new_state=tgt.observed_state.value,
                actor=actor,
                correlation_id=correlation_id,
                metadata={"source_deployment_id": str(src.id), "reason": reason},
            )

        # Target already loaded & READY -> re-validate snapshot/checksum and activate directly.
        if tgt.observed_state is DeploymentState.READY:
            async with session_scope(self._session_factory) as session:
                registry = ModelRegistryService(SqlAlchemyRegistryRepository(session), self._store)
                model = await self._load_eligible_model(registry, tgt.model_id)
                version = await self._load_eligible_version(registry, model, tgt.model_version_id)
                try:
                    tgt_cfg = DeploymentConfig.from_dict(tgt.deployment_config)
                    await resolve_verified_model_spec(
                        registry=registry,
                        store=self._store,
                        model=model,
                        version=version,
                        backend_version=tgt.backend_version,
                        device=DeviceKind(tgt.device_type),
                        precision=PrecisionKind(tgt.precision),
                        device_hardware_identity=tgt.device_identity or None,
                        batch_size=tgt_cfg.validation_batch_size,
                        require_validation_evidence=True,
                        max_batch_size=tgt.max_batch_size,
                        artifact_id=tgt.artifact_id,
                        artifact_sha256=tgt.artifact_sha256,
                        require_hardware_identity=(tgt.device_type == "cuda"),
                        allow_tf32=tgt_cfg.allow_tf32,
                        onnx_graph_opt_level=tgt_cfg.onnx_graph_opt_level,
                        onnx_enable_io_binding=tgt_cfg.onnx_enable_io_binding,
                        onnx_cudnn_conv_algo_search=tgt_cfg.onnx_cudnn_conv_algo_search,
                        trt_source_onnx_sha256=tgt_cfg.trt_source_onnx_sha256,
                        trt_profile_id=tgt_cfg.trt_profile_id,
                        trt_builder_opt_level=tgt_cfg.trt_builder_opt_level,
                        trt_workspace_limit_bytes=tgt_cfg.trt_workspace_limit_bytes,
                        trt_fp16_io=tgt_cfg.trt_fp16_io,
                    )
                except RegistryError as exc:
                    raise _map_registry_error(exc) from exc
            await self.refresh_validation_snapshot(deployment_id=target_deployment_id)
            return await self.activate_deployment(
                deployment_id=target_deployment_id,
                actor=actor,
                correlation_id=correlation_id,
                expected_generation=expected_gen,
                reason=f"rollback_from:{source_deployment_id}:{reason}",
            )

        # Target may already be stopped/failed -> re-validate & re-load cleanly through deploy!
        return await self.execute_deploy(
            deployment_id=target_deployment_id,
            actor=actor,
            correlation_id=correlation_id,
            auto_activate=True,
            expected_generation=expected_gen,
            reason=f"rollback_from:{source_deployment_id}:{reason}",
        )

    async def refresh_validation_snapshot(
        self,
        *,
        deployment_id: UUID,
    ) -> bool:
        """Reload live DB validation evidence into the gateway snapshot for a deployment."""
        async with session_scope(self._session_factory) as session:
            dep = await DeploymentRepository(session).get_deployment(deployment_id)
            if dep is None:
                return False
            registry = ModelRegistryService(SqlAlchemyRegistryRepository(session), self._store)
            model = await registry.get_model_by_id(dep.model_id)
            versions = await registry.list_versions(model.id, include_archived=True, limit=1000)
            version = next((v for v in versions if v.id == dep.model_version_id), None)
            if version is None:
                return False
            artifacts = await registry.list_artifacts_for_version(version.id)
            artifact = next((a for a in artifacts if a.id == dep.artifact_id), None)
            if artifact is None:
                return False
            ev_list = await registry.list_validation_records_for_version(version.id)
            in_shape = tuple(int(d) for d in version.input_schema["shape"])
            in_dtype = str(version.input_schema.get("dtype", "float32"))
            base_sig = f"({','.join(str(d) for d in in_shape)}):{in_dtype}"
            dep_cfg_ref = DeploymentConfig.from_dict(dep.deployment_config)
            norm_in, norm_mean, norm_std = extract_normalization_config(version.model_metadata)
            sig = format_execution_config_signature(
                input_signature=base_sig,
                backend=dep.backend,
                device_type=dep.device_type,
                allow_tf32=dep_cfg_ref.allow_tf32,
                onnx_graph_opt_level=dep_cfg_ref.onnx_graph_opt_level,
                onnx_enable_io_binding=dep_cfg_ref.onnx_enable_io_binding,
                onnx_cudnn_conv_algo_search=dep_cfg_ref.onnx_cudnn_conv_algo_search,
                trt_engine_sha256=artifact.sha256_digest,
                trt_profile_id=dep_cfg_ref.trt_profile_id,
                trt_builder_opt_level=dep_cfg_ref.trt_builder_opt_level,
                trt_fp16_io=dep_cfg_ref.trt_fp16_io,
                normalize_input=norm_in,
                input_mean=norm_mean,
                input_std=norm_std,
            )
            snapshot = build_artifact_validation_snapshot(
                ev_list,
                model=model,
                version=version,
                artifact=artifact,
                backend=dep.backend,
                backend_version=dep.backend_version,
                device_type=dep.device_type,
                device_hardware_identity=dep.device_identity or None,
                precision=dep.precision,
                input_signature=sig,
                policy_version=dep.validation_policy_version,
                require_hardware_identity=(dep.device_type == "cuda"),
            )
        ident = _runtime_identity_from_key(dep.runtime_instance_key)
        self._gateway.update_validation_snapshot(
            ident.model_id,
            ident.version,
            snapshot,
            instance_id=ident.instance_id,
        )
        return True

    async def _load_eligible_model(
        self, registry: ModelRegistryService, model_id: UUID
    ) -> ModelRecord:
        try:
            model = await registry.get_model_by_id(model_id)
        except RegistryError as exc:
            raise _map_registry_error(exc) from exc
        if model.archived_at is not None:
            raise DeploymentError(
                DeploymentErrorCode.MODEL_NOT_ELIGIBLE,
                f"Model '{model.normalized_name}' is archived and cannot be deployed.",
            )
        return model

    async def _load_eligible_version(
        self,
        registry: ModelRegistryService,
        model: ModelRecord,
        version_id: UUID,
    ) -> ModelVersionRecord:
        versions = await registry.list_versions(model.id, include_archived=True, limit=1000)
        version = next((v for v in versions if v.id == version_id), None)
        if version is None or version.model_id != model.id:
            raise DeploymentError(
                DeploymentErrorCode.MODEL_NOT_ELIGIBLE,
                f"Version '{version_id}' not found for model '{model.normalized_name}'.",
            )
        if version.archived_at is not None or version.status is not VersionStatus.READY:
            raise DeploymentError(
                DeploymentErrorCode.MODEL_NOT_ELIGIBLE,
                f"Version '{model.normalized_name}:{version.version}' is not READY "
                f"(status={version.status.value}).",
            )
        return version

    async def resolve_create_artifact(
        self,
        *,
        registry: ModelRegistryService,
        model: ModelRecord,
        version: ModelVersionRecord,
        artifact_id: UUID | None,
        artifact_sha256: str | None,
    ) -> ArtifactRecord:
        from backend.services.registry_adapter import select_deterministic_artifact

        artifacts = await registry.list_artifacts_for_version(version.id)
        try:
            return select_deterministic_artifact(
                artifacts,
                model=model,
                version=version,
                artifact_format=None,
                artifact_id=artifact_id,
                artifact_sha256=artifact_sha256,
            )
        except RegistryError as exc:
            raise _map_registry_error(exc) from exc
