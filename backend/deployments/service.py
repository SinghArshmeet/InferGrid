"""High-level deployment service coordinating auth, DB creation, and controller actions."""

from __future__ import annotations

from uuid import UUID, uuid4

from engine.contracts.configuration import DeviceKind, PrecisionKind
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from backend.auth.permissions import AuthenticatedPrincipal, Permission
from backend.database.repositories.deployment_repo import DeploymentRepository
from backend.database.repositories.registry_repo import SqlAlchemyRegistryRepository
from backend.database.session import session_scope
from backend.deployments.contracts import (
    DeploymentConfig,
    DeploymentEventRecord,
    DeploymentHealthSnapshot,
    DeploymentOperationRecord,
    DeploymentRecord,
    DeploymentState,
    ModelRouteRecord,
    OperationType,
    compute_request_fingerprint,
)
from backend.deployments.controller import DeploymentController
from backend.deployments.exceptions import DeploymentError, DeploymentErrorCode
from backend.deployments.health import build_deployment_health
from backend.registry.contracts import ModelRecord, VersionStatus
from backend.registry.exceptions import RegistryError
from backend.registry.service import ModelRegistryService
from backend.storage.base import ArtifactStore


class DeploymentService:
    """Authorization-aware façade over ``DeploymentRepository`` and ``DeploymentController``."""

    def __init__(
        self,
        *,
        session_factory: async_sessionmaker[AsyncSession],
        store: ArtifactStore,
        controller: DeploymentController,
    ) -> None:
        self._session_factory = session_factory
        self._store = store
        self._controller = controller

    @property
    def controller(self) -> DeploymentController:
        return self._controller

    async def _get_model_checked(
        self,
        session: AsyncSession,
        model_id: UUID,
        principal: AuthenticatedPrincipal,
        *,
        mutate: bool,
    ) -> ModelRecord:
        registry = ModelRegistryService(SqlAlchemyRegistryRepository(session), self._store)
        try:
            model = await registry.get_model_by_id(model_id)
        except RegistryError as exc:
            raise DeploymentError(DeploymentErrorCode.MODEL_NOT_ELIGIBLE, exc.message) from exc
        allowed = principal.can_mutate_model(model) if mutate else principal.can_read_model(model)
        if not allowed:
            raise DeploymentError(
                DeploymentErrorCode.PERMISSION_DENIED,
                "Caller is not authorized to access this model's deployments.",
            )
        return model

    async def create_and_schedule_deployment(
        self,
        *,
        principal: AuthenticatedPrincipal,
        model_id: UUID,
        version: str,
        artifact_id: UUID | None = None,
        artifact_sha256: str | None = None,
        device_type: str = "cpu",
        precision: str = "fp32",
        max_batch_size: int = 1,
        config: DeploymentConfig | None = None,
        idempotency_key: str | None = None,
        correlation_id: str | None = None,
    ) -> tuple[DeploymentRecord, DeploymentOperationRecord, bool]:
        """Validate ownership/metadata, persist PENDING deployment, and schedule async deploy."""
        if not principal.has_permission(Permission.DEPLOYMENTS_WRITE):
            raise DeploymentError(
                DeploymentErrorCode.PERMISSION_DENIED,
                "Missing required permission 'deployments:write'.",
            )
        dep_cfg = config if config is not None else DeploymentConfig()
        dev = DeviceKind(device_type)
        prec = PrecisionKind(precision)
        if dev is DeviceKind.CPU and prec is PrecisionKind.FP16:
            raise DeploymentError(
                DeploymentErrorCode.INVALID_CONFIGURATION,
                "FP16 precision is unsupported on CPU.",
            )

        fingerprint = compute_request_fingerprint(
            OperationType.DEPLOY,
            {
                "model_id": str(model_id),
                "version": version,
                "artifact_id": str(artifact_id) if artifact_id is not None else None,
                "artifact_sha256": artifact_sha256,
                "device_type": dev.value,
                "precision": prec.value,
                "max_batch_size": max_batch_size,
                "config": dep_cfg.to_dict(),
            },
        )

        # Idempotency short-circuit before creating duplicate deployment rows.
        if idempotency_key is not None:
            async with session_scope(self._session_factory) as session:
                repo = DeploymentRepository(session)
                existing_op = await repo.get_operation_by_idempotency_key(idempotency_key)
                if existing_op is not None:
                    if existing_op.request_fingerprint != fingerprint:
                        raise DeploymentError(
                            DeploymentErrorCode.IDEMPOTENCY_CONFLICT,
                            f"Idempotency key '{idempotency_key}' was reused with a "
                            "different request payload.",
                        )
                    existing_dep = await repo.get_deployment(existing_op.deployment_id)
                    if existing_dep is None:
                        raise DeploymentError(
                            DeploymentErrorCode.NOT_FOUND,
                            "Associated deployment not found.",
                        )
                    return existing_dep, existing_op, False

        dep_id = uuid4()
        async with session_scope(self._session_factory) as session:
            model = await self._get_model_checked(session, model_id, principal, mutate=True)
            if model.archived_at is not None:
                raise DeploymentError(
                    DeploymentErrorCode.MODEL_NOT_ELIGIBLE,
                    f"Model '{model.normalized_name}' is archived.",
                )
            registry = ModelRegistryService(SqlAlchemyRegistryRepository(session), self._store)
            versions = await registry.list_versions(model.id, include_archived=True, limit=1000)
            ver_rec = next((v for v in versions if v.version == version), None)
            if ver_rec is None:
                raise DeploymentError(
                    DeploymentErrorCode.MODEL_NOT_ELIGIBLE,
                    f"Version '{version}' not found for model '{model.normalized_name}'.",
                )
            if ver_rec.archived_at is not None or ver_rec.status is not VersionStatus.READY:
                raise DeploymentError(
                    DeploymentErrorCode.MODEL_NOT_ELIGIBLE,
                    f"Version '{version}' is not READY (status={ver_rec.status.value}).",
                )
            artifact = await self._controller.resolve_create_artifact(
                registry=registry,
                model=model,
                version=ver_rec,
                artifact_id=artifact_id,
                artifact_sha256=artifact_sha256,
            )
            from backend.services.registry_adapter import backend_for_artifact_format

            backend_type = backend_for_artifact_format(artifact.artifact_format)
            runtime_key = f"{model.normalized_name}:{ver_rec.version}#{dep_id}"
            dep_repo = DeploymentRepository(session)
            dep = await dep_repo.create_deployment(
                deployment_id=dep_id,
                model_id=model.id,
                model_version_id=ver_rec.id,
                artifact_id=artifact.id,
                artifact_sha256=artifact.sha256_digest,
                backend=backend_type.value,
                backend_version="pending",
                device_type=dev.value,
                device_identity="",
                precision=prec.value,
                validated_batch_sizes=[],
                validation_policy_version=dep_cfg.policy_version,
                max_batch_size=max_batch_size,
                deployment_config=dep_cfg.to_dict(),
                runtime_instance_key=runtime_key,
                desired_state=(
                    DeploymentState.ACTIVE if dep_cfg.auto_activate else DeploymentState.READY
                ),
                created_by_user_id=principal.user_id,
                created_by_actor=principal.actor_label,
                correlation_id=correlation_id,
            )

        async def _runner(_op_id: UUID) -> dict[str, object]:
            return await self._controller.execute_deploy(
                deployment_id=dep.id,
                actor=principal.actor_label,
                correlation_id=correlation_id,
                auto_activate=dep_cfg.auto_activate,
                reason="api_create_deploy",
            )

        op, created = await self._controller.schedule_operation(
            operation_type=OperationType.DEPLOY,
            deployment_id=dep.id,
            actor=principal.actor_label,
            coro_factory=_runner,
            idempotency_key=idempotency_key,
            request_fingerprint=fingerprint,
            correlation_id=correlation_id,
            timeout_s=dep_cfg.operation_timeout_s,
        )
        return dep, op, created

    async def get_deployment(
        self, deployment_id: UUID, principal: AuthenticatedPrincipal
    ) -> DeploymentRecord:
        async with session_scope(self._session_factory) as session:
            dep = await DeploymentRepository(session).get_deployment(deployment_id)
            if dep is None:
                raise DeploymentError(
                    DeploymentErrorCode.NOT_FOUND,
                    f"Deployment '{deployment_id}' not found.",
                )
            await self._get_model_checked(session, dep.model_id, principal, mutate=False)
            return dep

    async def list_deployments(
        self,
        principal: AuthenticatedPrincipal,
        *,
        model_id: UUID | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[DeploymentRecord]:
        async with session_scope(self._session_factory) as session:
            if model_id is not None:
                await self._get_model_checked(session, model_id, principal, mutate=False)
                return await DeploymentRepository(session).list_deployments(
                    model_id=model_id, limit=limit, offset=offset
                )
            deps = await DeploymentRepository(session).list_deployments(limit=limit, offset=offset)
            registry = ModelRegistryService(SqlAlchemyRegistryRepository(session), self._store)
            visible: list[DeploymentRecord] = []
            for d in deps:
                try:
                    m = await registry.get_model_by_id(d.model_id)
                except RegistryError:
                    continue
                if principal.can_read_model(m):
                    visible.append(d)
            return visible

    async def get_active_deployment(
        self, model_id: UUID, principal: AuthenticatedPrincipal
    ) -> tuple[ModelRouteRecord, DeploymentRecord] | None:
        async with session_scope(self._session_factory) as session:
            await self._get_model_checked(session, model_id, principal, mutate=False)
            repo = DeploymentRepository(session)
            route = await repo.get_route(model_id)
            if route is None:
                return None
            dep = await repo.get_deployment(route.active_deployment_id)
            if dep is None:
                return None
            return route, dep

    async def get_health(
        self, deployment_id: UUID, principal: AuthenticatedPrincipal
    ) -> DeploymentHealthSnapshot:
        async with session_scope(self._session_factory) as session:
            repo = DeploymentRepository(session)
            dep = await repo.get_deployment(deployment_id)
            if dep is None:
                raise DeploymentError(
                    DeploymentErrorCode.NOT_FOUND,
                    f"Deployment '{deployment_id}' not found.",
                )
            await self._get_model_checked(session, dep.model_id, principal, mutate=False)
            route = await repo.get_route(dep.model_id)
            is_routed = route is not None and route.active_deployment_id == dep.id
        return await build_deployment_health(
            deployment=dep,
            router=self._controller.router,
            runtime=self._controller._gateway.runtime,
            is_routed_active=is_routed,
        )

    async def list_events(
        self,
        deployment_id: UUID,
        principal: AuthenticatedPrincipal,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> list[DeploymentEventRecord]:
        async with session_scope(self._session_factory) as session:
            repo = DeploymentRepository(session)
            dep = await repo.get_deployment(deployment_id)
            if dep is None:
                raise DeploymentError(
                    DeploymentErrorCode.NOT_FOUND,
                    f"Deployment '{deployment_id}' not found.",
                )
            await self._get_model_checked(session, dep.model_id, principal, mutate=False)
            return await repo.list_events(deployment_id, limit=limit, offset=offset)

    async def get_operation(
        self, operation_id: UUID, principal: AuthenticatedPrincipal
    ) -> DeploymentOperationRecord:
        async with session_scope(self._session_factory) as session:
            repo = DeploymentRepository(session)
            op = await repo.get_operation(operation_id)
            if op is None:
                raise DeploymentError(
                    DeploymentErrorCode.OPERATION_NOT_FOUND,
                    f"Operation '{operation_id}' not found.",
                )
            dep = await repo.get_deployment(op.deployment_id)
            if dep is not None:
                await self._get_model_checked(session, dep.model_id, principal, mutate=False)
            return op

    async def schedule_activate(
        self,
        *,
        deployment_id: UUID,
        principal: AuthenticatedPrincipal,
        expected_generation: int | None = None,
        idempotency_key: str | None = None,
        correlation_id: str | None = None,
    ) -> tuple[DeploymentOperationRecord, bool]:
        async with session_scope(self._session_factory) as session:
            dep = await DeploymentRepository(session).get_deployment(deployment_id)
            if dep is None:
                raise DeploymentError(
                    DeploymentErrorCode.NOT_FOUND, f"Deployment '{deployment_id}' not found."
                )
            await self._get_model_checked(session, dep.model_id, principal, mutate=True)
        fp = compute_request_fingerprint(
            OperationType.ACTIVATE,
            {"deployment_id": str(deployment_id), "expected_generation": expected_generation},
        )

        async def _runner(_op_id: UUID) -> dict[str, object]:
            return await self._controller.activate_deployment(
                deployment_id=deployment_id,
                actor=principal.actor_label,
                correlation_id=correlation_id,
                expected_generation=expected_generation,
            )

        return await self._controller.schedule_operation(
            operation_type=OperationType.ACTIVATE,
            deployment_id=deployment_id,
            actor=principal.actor_label,
            coro_factory=_runner,
            idempotency_key=idempotency_key,
            request_fingerprint=fp,
            correlation_id=correlation_id,
        )

    async def schedule_stop(
        self,
        *,
        deployment_id: UUID,
        principal: AuthenticatedPrincipal,
        drain_timeout_s: float | None = None,
        idempotency_key: str | None = None,
        correlation_id: str | None = None,
    ) -> tuple[DeploymentOperationRecord, bool]:
        async with session_scope(self._session_factory) as session:
            dep = await DeploymentRepository(session).get_deployment(deployment_id)
            if dep is None:
                raise DeploymentError(
                    DeploymentErrorCode.NOT_FOUND, f"Deployment '{deployment_id}' not found."
                )
            await self._get_model_checked(session, dep.model_id, principal, mutate=True)
        fp = compute_request_fingerprint(
            OperationType.STOP,
            {"deployment_id": str(deployment_id), "drain_timeout_s": drain_timeout_s},
        )

        async def _runner(_op_id: UUID) -> dict[str, object]:
            return await self._controller.stop_deployment(
                deployment_id=deployment_id,
                actor=principal.actor_label,
                correlation_id=correlation_id,
                drain_timeout_s=drain_timeout_s,
            )

        return await self._controller.schedule_operation(
            operation_type=OperationType.STOP,
            deployment_id=deployment_id,
            actor=principal.actor_label,
            coro_factory=_runner,
            idempotency_key=idempotency_key,
            request_fingerprint=fp,
            correlation_id=correlation_id,
        )

    async def schedule_restart(
        self,
        *,
        deployment_id: UUID,
        principal: AuthenticatedPrincipal,
        idempotency_key: str | None = None,
        correlation_id: str | None = None,
    ) -> tuple[DeploymentOperationRecord, bool]:
        async with session_scope(self._session_factory) as session:
            dep = await DeploymentRepository(session).get_deployment(deployment_id)
            if dep is None:
                raise DeploymentError(
                    DeploymentErrorCode.NOT_FOUND, f"Deployment '{deployment_id}' not found."
                )
            await self._get_model_checked(session, dep.model_id, principal, mutate=True)
            auto_act = dep.desired_state is DeploymentState.ACTIVE
        fp = compute_request_fingerprint(
            OperationType.RESTART, {"deployment_id": str(deployment_id)}
        )

        async def _runner(_op_id: UUID) -> dict[str, object]:
            await self._controller.stop_deployment(
                deployment_id=deployment_id,
                actor=principal.actor_label,
                correlation_id=correlation_id,
            )
            return await self._controller.execute_deploy(
                deployment_id=deployment_id,
                actor=principal.actor_label,
                correlation_id=correlation_id,
                auto_activate=auto_act,
                reason="restart",
            )

        return await self._controller.schedule_operation(
            operation_type=OperationType.RESTART,
            deployment_id=deployment_id,
            actor=principal.actor_label,
            coro_factory=_runner,
            idempotency_key=idempotency_key,
            request_fingerprint=fp,
            correlation_id=correlation_id,
        )

    async def schedule_rollback(
        self,
        *,
        source_deployment_id: UUID,
        target_deployment_id: UUID,
        principal: AuthenticatedPrincipal,
        reason: str,
        idempotency_key: str | None = None,
        correlation_id: str | None = None,
    ) -> tuple[DeploymentOperationRecord, bool]:
        async with session_scope(self._session_factory) as session:
            repo = DeploymentRepository(session)
            src = await repo.get_deployment(source_deployment_id)
            tgt = await repo.get_deployment(target_deployment_id)
            if src is None or tgt is None:
                raise DeploymentError(
                    DeploymentErrorCode.ROLLBACK_INVALID,
                    "Rollback source or target deployment not found.",
                )
            await self._get_model_checked(session, src.model_id, principal, mutate=True)
            if src.model_id != tgt.model_id:
                raise DeploymentError(
                    DeploymentErrorCode.ROLLBACK_INVALID,
                    "Rollback target must belong to the same logical model.",
                )
        fp = compute_request_fingerprint(
            OperationType.ROLLBACK,
            {
                "source_deployment_id": str(source_deployment_id),
                "target_deployment_id": str(target_deployment_id),
                "reason": reason,
            },
        )

        async def _runner(_op_id: UUID) -> dict[str, object]:
            return await self._controller.rollback_deployment(
                source_deployment_id=source_deployment_id,
                target_deployment_id=target_deployment_id,
                actor=principal.actor_label,
                reason=reason,
                correlation_id=correlation_id,
            )

        return await self._controller.schedule_operation(
            operation_type=OperationType.ROLLBACK,
            deployment_id=target_deployment_id,
            actor=principal.actor_label,
            coro_factory=_runner,
            idempotency_key=idempotency_key,
            request_fingerprint=fp,
            correlation_id=correlation_id,
        )
