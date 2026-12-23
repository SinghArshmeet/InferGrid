"""Async SQLAlchemy repository for persistent deployments, routing, and operations."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from sqlalchemy import and_, desc, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from backend.database.models.deployments import (
    DeploymentEventORM,
    DeploymentOperationORM,
    DeploymentORM,
    ModelRoutingORM,
)
from backend.database.models.registry import ModelORM
from backend.deployments.contracts import (
    DeploymentEventRecord,
    DeploymentOperationRecord,
    DeploymentRecord,
    DeploymentState,
    ModelRouteRecord,
    OperationStatus,
    OperationType,
)
from backend.deployments.exceptions import DeploymentError, DeploymentErrorCode
from backend.deployments.lifecycle import validate_transition


def _utcnow() -> datetime:
    return datetime.now(tz=UTC)


def _to_deployment_record(row: DeploymentORM) -> DeploymentRecord:
    return DeploymentRecord(
        id=row.id,
        model_id=row.model_id,
        model_version_id=row.model_version_id,
        artifact_id=row.artifact_id,
        artifact_sha256=row.artifact_sha256,
        backend=row.backend,
        backend_version=row.backend_version,
        device_type=row.device_type,
        device_identity=row.device_identity,
        precision=row.precision,
        validated_batch_sizes=tuple(int(b) for b in (row.validated_batch_sizes or [])),
        validation_policy_version=row.validation_policy_version,
        max_batch_size=row.max_batch_size,
        deployment_config=dict(row.deployment_config or {}),
        runtime_instance_key=row.runtime_instance_key,
        desired_state=DeploymentState(row.desired_state),
        observed_state=DeploymentState(row.observed_state),
        generation=row.generation,
        created_by_user_id=row.created_by_user_id,
        created_by_actor=row.created_by_actor,
        previous_deployment_id=row.previous_deployment_id,
        created_at=row.created_at,
        updated_at=row.updated_at,
        activated_at=row.activated_at,
        last_health_check_at=row.last_health_check_at,
        failure_code=row.failure_code,
        failure_reason=row.failure_reason,
        retry_count=row.retry_count,
    )


def _to_event_record(row: DeploymentEventORM) -> DeploymentEventRecord:
    return DeploymentEventRecord(
        id=row.id,
        deployment_id=row.deployment_id,
        event_type=row.event_type,
        previous_state=row.previous_state,
        new_state=row.new_state,
        actor=row.actor,
        correlation_id=row.correlation_id,
        metadata=dict(row.event_metadata or {}),
        failure_info=dict(row.failure_info) if row.failure_info is not None else None,
        created_at=row.created_at,
    )


def _to_route_record(row: ModelRoutingORM) -> ModelRouteRecord:
    return ModelRouteRecord(
        model_id=row.model_id,
        active_deployment_id=row.active_deployment_id,
        activation_generation=row.activation_generation,
        activated_by=row.activated_by,
        activated_at=row.activated_at,
        updated_at=row.updated_at,
    )


def _to_operation_record(row: DeploymentOperationORM) -> DeploymentOperationRecord:
    return DeploymentOperationRecord(
        id=row.id,
        operation_type=OperationType(row.operation_type),
        idempotency_key=row.idempotency_key,
        request_fingerprint=row.request_fingerprint,
        deployment_id=row.deployment_id,
        actor=row.actor,
        status=OperationStatus(row.status),
        correlation_id=row.correlation_id,
        result_summary=dict(row.result_summary) if row.result_summary is not None else None,
        failure_code=row.failure_code,
        failure_detail=row.failure_detail,
        deadline_at=row.deadline_at,
        created_at=row.created_at,
        started_at=row.started_at,
        completed_at=row.completed_at,
    )


class DeploymentRepository:
    """Short-lived persistence operations inside an externally owned ``AsyncSession``."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create_deployment(
        self,
        *,
        deployment_id: UUID,
        model_id: UUID,
        model_version_id: UUID,
        artifact_id: UUID,
        artifact_sha256: str,
        backend: str,
        backend_version: str,
        device_type: str,
        device_identity: str,
        precision: str,
        validated_batch_sizes: list[int],
        validation_policy_version: str,
        max_batch_size: int,
        deployment_config: dict[str, Any],
        runtime_instance_key: str,
        desired_state: DeploymentState,
        created_by_user_id: UUID | None,
        created_by_actor: str,
        previous_deployment_id: UUID | None = None,
        correlation_id: str | None = None,
    ) -> DeploymentRecord:
        now = _utcnow()
        row = DeploymentORM(
            id=deployment_id,
            model_id=model_id,
            model_version_id=model_version_id,
            artifact_id=artifact_id,
            artifact_sha256=artifact_sha256.lower(),
            backend=backend,
            backend_version=backend_version,
            device_type=device_type,
            device_identity=device_identity,
            precision=precision,
            validated_batch_sizes=sorted(set(validated_batch_sizes)),
            validation_policy_version=validation_policy_version,
            max_batch_size=max_batch_size,
            deployment_config=deployment_config,
            runtime_instance_key=runtime_instance_key,
            desired_state=desired_state.value,
            observed_state=DeploymentState.PENDING.value,
            generation=1,
            created_by_user_id=created_by_user_id,
            created_by_actor=created_by_actor,
            previous_deployment_id=previous_deployment_id,
            created_at=now,
            updated_at=now,
            retry_count=0,
        )
        try:
            async with self._session.begin_nested():
                self._session.add(row)
                await self._session.flush()
        except IntegrityError as exc:
            raise DeploymentError(
                DeploymentErrorCode.INVALID_CONFIGURATION,
                "Deployment conflicts with an existing runtime instance key or invalid reference.",
            ) from exc

        await self.append_event(
            deployment_id=row.id,
            event_type="deployment.created",
            previous_state=None,
            new_state=DeploymentState.PENDING.value,
            actor=created_by_actor,
            correlation_id=correlation_id,
            metadata={
                "model_id": str(model_id),
                "model_version_id": str(model_version_id),
                "artifact_id": str(artifact_id),
                "device_type": device_type,
                "precision": precision,
            },
        )
        return _to_deployment_record(row)

    async def get_deployment(
        self, deployment_id: UUID, *, for_update: bool = False
    ) -> DeploymentRecord | None:
        stmt = select(DeploymentORM).where(DeploymentORM.id == deployment_id)
        if for_update:
            stmt = stmt.with_for_update()
        row = (await self._session.execute(stmt)).scalar_one_or_none()
        return _to_deployment_record(row) if row is not None else None

    async def list_deployments(
        self,
        *,
        model_id: UUID | None = None,
        model_ids: set[UUID] | None = None,
        observed_state: DeploymentState | None = None,
        desired_states: list[DeploymentState] | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[DeploymentRecord]:
        stmt = (
            select(DeploymentORM).where(
                DeploymentORM.desired_state.in_([s.value for s in desired_states])
            )
            if desired_states is not None
            else select(DeploymentORM)
        )
        if model_id is not None:
            stmt = stmt.where(DeploymentORM.model_id == model_id)
        if model_ids is not None:
            if not model_ids:
                return []
            stmt = stmt.where(DeploymentORM.model_id.in_(model_ids))
        if observed_state is not None:
            stmt = stmt.where(DeploymentORM.observed_state == observed_state.value)
        stmt = (
            stmt.order_by(DeploymentORM.created_at.asc(), DeploymentORM.id.asc())
            .limit(limit)
            .offset(offset)
        )
        rows = (await self._session.execute(stmt)).scalars().all()
        return [_to_deployment_record(r) for r in rows]

    async def list_all_desired_deployments(
        self,
        *,
        desired_states: list[DeploymentState],
        page_size: int = 100,
    ) -> list[DeploymentRecord]:
        """Retrieve complete desired-state inventory via deterministic keyset pagination.

        Uses cursor ``(created_at, id)`` so no deployment beyond a fixed page
        limit (e.g., 200) is ever omitted or misclassified as stale. Raises
        immediately on database errors so callers never act on partial results.
        """
        if page_size <= 0:
            raise ValueError("page_size must be positive")
        results: list[DeploymentRecord] = []
        state_vals = [s.value for s in desired_states]
        cursor_created: datetime | None = None
        cursor_id: UUID | None = None

        while True:
            stmt = select(DeploymentORM).where(DeploymentORM.desired_state.in_(state_vals))
            if cursor_created is not None and cursor_id is not None:
                stmt = stmt.where(
                    or_(
                        DeploymentORM.created_at > cursor_created,
                        and_(
                            DeploymentORM.created_at == cursor_created,
                            DeploymentORM.id > cursor_id,
                        ),
                    )
                )
            stmt = stmt.order_by(DeploymentORM.created_at.asc(), DeploymentORM.id.asc()).limit(
                page_size
            )
            rows = (await self._session.execute(stmt)).scalars().all()
            if not rows:
                break
            results.extend(_to_deployment_record(r) for r in rows)
            if len(rows) < page_size:
                break
            last = rows[-1]
            cursor_created = last.created_at
            cursor_id = last.id

        return results

    async def _lock_deployment_row_for_update(self, deployment_id: UUID) -> DeploymentORM | None:
        """Lock one deployment row using the universal global order.

        Order: ``models`` -> ``model_routing`` -> ``deployments``.
        Prevents AB-BA deadlocks between explicit ``FOR UPDATE`` locks and
        PostgreSQL's implicit foreign-key ``FOR KEY SHARE`` check on ``models``
        triggered by ``UPDATE deployments``.
        """
        model_id = (
            await self._session.execute(
                select(DeploymentORM.model_id).where(DeploymentORM.id == deployment_id)
            )
        ).scalar_one_or_none()
        if model_id is None:
            return None
        await self.lock_model_routing_scope(model_id)
        stmt = select(DeploymentORM).where(DeploymentORM.id == deployment_id).with_for_update()
        row = (await self._session.execute(stmt)).scalar_one_or_none()
        if row is None or row.model_id != model_id:
            return None
        return row

    async def lock_deployment_for_update(self, deployment_id: UUID) -> DeploymentRecord | None:
        """Acquire global lock scope and return the locked deployment record."""
        row = await self._lock_deployment_row_for_update(deployment_id)
        return _to_deployment_record(row) if row is not None else None

    async def transition_state(
        self,
        deployment_id: UUID,
        *,
        new_observed_state: DeploymentState,
        event_type: str,
        actor: str = "system",
        desired_state: DeploymentState | None = None,
        correlation_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        failure_code: str | None = None,
        failure_reason: str | None = None,
        clear_failure: bool = False,
        validated_batch_sizes: list[int] | None = None,
        device_identity: str | None = None,
        backend_version: str | None = None,
        increment_retry: bool = False,
        reset_retry: bool = False,
        mark_health_check: bool = False,
        scope_locked: bool = False,
    ) -> DeploymentRecord:
        if scope_locked:
            stmt = select(DeploymentORM).where(DeploymentORM.id == deployment_id).with_for_update()
            row = (await self._session.execute(stmt)).scalar_one_or_none()
        else:
            row = await self._lock_deployment_row_for_update(deployment_id)
        if row is None:
            raise DeploymentError(
                DeploymentErrorCode.NOT_FOUND,
                f"Deployment '{deployment_id}' not found.",
            )
        prev = DeploymentState(row.observed_state)
        validate_transition(prev, new_observed_state)

        now = _utcnow()
        row.observed_state = new_observed_state.value
        row.updated_at = now
        if desired_state is not None:
            row.desired_state = desired_state.value
        if failure_code is not None or clear_failure:
            row.failure_code = None if clear_failure else failure_code
        if failure_reason is not None or clear_failure:
            row.failure_reason = None if clear_failure else failure_reason
        if validated_batch_sizes is not None:
            row.validated_batch_sizes = sorted(set(validated_batch_sizes))
        if device_identity is not None:
            row.device_identity = device_identity
        if backend_version is not None:
            row.backend_version = backend_version
        if increment_retry:
            row.retry_count += 1
        if reset_retry:
            row.retry_count = 0
        if mark_health_check:
            row.last_health_check_at = now
        if new_observed_state is DeploymentState.ACTIVE:
            row.activated_at = now

        await self._session.flush()
        failure_info = (
            {"code": failure_code, "reason": failure_reason}
            if failure_code is not None or failure_reason is not None
            else None
        )
        await self.append_event(
            deployment_id=row.id,
            event_type=event_type,
            previous_state=prev.value,
            new_state=new_observed_state.value,
            actor=actor,
            correlation_id=correlation_id,
            metadata=metadata or {},
            failure_info=failure_info,
        )
        return _to_deployment_record(row)

    async def lock_model_routing_scope(self, model_id: UUID) -> ModelRoutingORM | None:
        """Acquire locks in the universal global order: ``models`` -> ``model_routing``.

        Locking the parent ``models`` row first anchors serialization even when
        no ``model_routing`` row exists yet (first activation or after stop),
        preventing AB-BA deadlocks across activation, recovery, and stop.
        """
        model_stmt = select(ModelORM.id).where(ModelORM.id == model_id).with_for_update()
        await self._session.execute(model_stmt)
        route_stmt = (
            select(ModelRoutingORM).where(ModelRoutingORM.model_id == model_id).with_for_update()
        )
        return (await self._session.execute(route_stmt)).scalar_one_or_none()

    async def claim_for_recovery(
        self,
        deployment_id: UUID,
        *,
        expected_desired_state: DeploymentState,
        expected_generation: int,
        actor: str = "reconciler",
        correlation_id: str | None = None,
    ) -> DeploymentRecord | None:
        """Atomically claim a deployment for recovery under global row-lock order.

        Lock order: ``models`` -> ``model_routing`` -> ``deployments``.
        Returns ``None`` (without mutating state) if an operator has changed
        ``desired_state``, bumped ``generation``, or routed the model to a
        newer active deployment since the reconciler's inventory snapshot.
        """
        # Non-locking read to obtain immutable model_id before acquiring any row lock.
        model_id = (
            await self._session.execute(
                select(DeploymentORM.model_id).where(DeploymentORM.id == deployment_id)
            )
        ).scalar_one_or_none()
        if model_id is None:
            return None

        route_row = await self.lock_model_routing_scope(model_id)

        dep_stmt = select(DeploymentORM).where(DeploymentORM.id == deployment_id).with_for_update()
        dep_row = (await self._session.execute(dep_stmt)).scalar_one_or_none()
        if dep_row is None or dep_row.model_id != model_id:
            return None
        if (
            dep_row.desired_state != expected_desired_state.value
            or dep_row.generation != expected_generation
        ):
            return None
        if (
            expected_desired_state is DeploymentState.ACTIVE
            and route_row is not None
            and route_row.active_deployment_id != deployment_id
        ):
            return None

        prev = DeploymentState(dep_row.observed_state)
        validate_transition(prev, DeploymentState.RECOVERING)
        now = _utcnow()
        dep_row.observed_state = DeploymentState.RECOVERING.value
        dep_row.updated_at = now
        await self._session.flush()
        await self.append_event(
            deployment_id=dep_row.id,
            event_type="deployment.recovering",
            previous_state=prev.value,
            new_state=DeploymentState.RECOVERING.value,
            actor=actor,
            correlation_id=correlation_id,
            metadata={
                "retry_count": dep_row.retry_count,
                "expected_generation": expected_generation,
            },
        )
        return _to_deployment_record(dep_row)

    async def atomic_activate_route(
        self,
        *,
        model_id: UUID,
        new_deployment_id: UUID,
        actor: str,
        correlation_id: str | None = None,
        expected_generation: int | None = None,
        expected_deployment_generation: int | None = None,
        require_desired_state: DeploymentState | None = None,
        reason: str = "activation",
    ) -> tuple[ModelRouteRecord, DeploymentRecord, UUID | None]:
        """Atomically switch ``model_routing`` under global row-lock order with CAS check.

        Lock order: ``models`` -> ``model_routing`` -> ``deployments`` (sorted by UUID ASC).
        Linearization point in PostgreSQL. Never called while holding GPU loads;
        the caller must already have loaded, warmed, and health-verified the new
        deployment before invoking this method.
        """
        route_row = await self.lock_model_routing_scope(model_id)
        current_gen = route_row.activation_generation if route_row is not None else 0
        if expected_generation is not None and current_gen != expected_generation:
            raise DeploymentError(
                DeploymentErrorCode.ACTIVATION_CONFLICT,
                f"Activation conflict: expected generation {expected_generation}, "
                f"current is {current_gen}.",
            )

        old_dep_id: UUID | None = (
            route_row.active_deployment_id
            if route_row is not None and route_row.active_deployment_id != new_deployment_id
            else None
        )
        target_dep_ids = sorted(
            {new_deployment_id} | ({old_dep_id} if old_dep_id is not None else set())
        )
        locked_rows = (
            (
                await self._session.execute(
                    select(DeploymentORM)
                    .where(DeploymentORM.id.in_(target_dep_ids))
                    .order_by(DeploymentORM.id.asc())
                    .with_for_update()
                )
            )
            .scalars()
            .all()
        )
        locked_by_id = {row.id: row for row in locked_rows}

        dep_row = locked_by_id.get(new_deployment_id)
        if dep_row is None or dep_row.model_id != model_id:
            raise DeploymentError(
                DeploymentErrorCode.NOT_FOUND,
                f"Deployment '{new_deployment_id}' not found for model '{model_id}'.",
            )
        if (
            require_desired_state is not None
            and dep_row.desired_state != require_desired_state.value
        ):
            raise DeploymentError(
                DeploymentErrorCode.ACTIVATION_CONFLICT,
                f"Deployment '{new_deployment_id}' desired_state is '{dep_row.desired_state}', "
                f"expected '{require_desired_state.value}'.",
            )
        if (
            expected_deployment_generation is not None
            and dep_row.generation != expected_deployment_generation
        ):
            raise DeploymentError(
                DeploymentErrorCode.ACTIVATION_CONFLICT,
                f"Deployment generation conflict: expected {expected_deployment_generation}, "
                f"current is {dep_row.generation}.",
            )
        if (
            require_desired_state is DeploymentState.ACTIVE
            and route_row is not None
            and route_row.active_deployment_id != new_deployment_id
        ):
            raise DeploymentError(
                DeploymentErrorCode.ACTIVATION_CONFLICT,
                f"Model '{model_id}' is already routed to newer deployment "
                f"'{route_row.active_deployment_id}'.",
            )
        prev_state = DeploymentState(dep_row.observed_state)
        validate_transition(prev_state, DeploymentState.ACTIVE)

        now = _utcnow()
        next_gen = current_gen + 1

        if route_row is None:
            route_row = ModelRoutingORM(
                model_id=model_id,
                active_deployment_id=new_deployment_id,
                activation_generation=next_gen,
                activated_by=actor,
                activated_at=now,
                updated_at=now,
            )
            self._session.add(route_row)
        else:
            if old_dep_id is not None:
                old_row = locked_by_id.get(old_dep_id)
                if old_row is not None and old_row.observed_state == DeploymentState.ACTIVE.value:
                    old_row.observed_state = DeploymentState.DRAINING.value
                    old_row.desired_state = DeploymentState.STOPPED.value
                    old_row.updated_at = now
                    await self.append_event(
                        deployment_id=old_row.id,
                        event_type="deployment.superseded",
                        previous_state=DeploymentState.ACTIVE.value,
                        new_state=DeploymentState.DRAINING.value,
                        actor=actor,
                        correlation_id=correlation_id,
                        metadata={"replaced_by": str(new_deployment_id), "reason": reason},
                    )
            route_row.active_deployment_id = new_deployment_id
            route_row.activation_generation = next_gen
            route_row.activated_by = actor
            route_row.activated_at = now
            route_row.updated_at = now

        dep_row.desired_state = DeploymentState.ACTIVE.value
        dep_row.observed_state = DeploymentState.ACTIVE.value
        dep_row.generation = next_gen
        dep_row.activated_at = now
        dep_row.updated_at = now
        dep_row.failure_code = None
        dep_row.failure_reason = None
        if old_dep_id is not None:
            dep_row.previous_deployment_id = old_dep_id
        await self._session.flush()

        await self.append_event(
            deployment_id=dep_row.id,
            event_type="deployment.activated",
            previous_state=prev_state.value,
            new_state=DeploymentState.ACTIVE.value,
            actor=actor,
            correlation_id=correlation_id,
            metadata={
                "activation_generation": next_gen,
                "previous_deployment_id": str(old_dep_id) if old_dep_id is not None else None,
                "reason": reason,
            },
        )
        return _to_route_record(route_row), _to_deployment_record(dep_row), old_dep_id

    async def get_route(self, model_id: UUID) -> ModelRouteRecord | None:
        row = await self._session.get(ModelRoutingORM, model_id)
        return _to_route_record(row) if row is not None else None

    async def clear_route_if_matches(self, model_id: UUID, deployment_id: UUID) -> bool:
        """Delete routing row only if it points to ``deployment_id`` under global lock order."""
        row = await self.lock_model_routing_scope(model_id)
        if row is None or row.active_deployment_id != deployment_id:
            return False
        await self._session.delete(row)
        await self._session.flush()
        return True

    async def append_event(
        self,
        *,
        deployment_id: UUID,
        event_type: str,
        previous_state: str | None,
        new_state: str,
        actor: str = "system",
        correlation_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        failure_info: dict[str, Any] | None = None,
    ) -> DeploymentEventRecord:
        row = DeploymentEventORM(
            deployment_id=deployment_id,
            event_type=event_type,
            previous_state=previous_state,
            new_state=new_state,
            actor=actor,
            correlation_id=correlation_id,
            event_metadata=metadata or {},
            failure_info=failure_info,
            created_at=_utcnow(),
        )
        self._session.add(row)
        await self._session.flush()
        return _to_event_record(row)

    async def list_events(
        self,
        deployment_id: UUID,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> list[DeploymentEventRecord]:
        stmt = (
            select(DeploymentEventORM)
            .where(DeploymentEventORM.deployment_id == deployment_id)
            .order_by(desc(DeploymentEventORM.created_at))
            .limit(limit)
            .offset(offset)
        )
        rows = (await self._session.execute(stmt)).scalars().all()
        return [_to_event_record(r) for r in rows]

    async def get_operation_by_idempotency_key(self, key: str) -> DeploymentOperationRecord | None:
        stmt = select(DeploymentOperationORM).where(DeploymentOperationORM.idempotency_key == key)
        row = (await self._session.execute(stmt)).scalar_one_or_none()
        return _to_operation_record(row) if row is not None else None

    async def get_operation(self, operation_id: UUID) -> DeploymentOperationRecord | None:
        row = await self._session.get(DeploymentOperationORM, operation_id)
        return _to_operation_record(row) if row is not None else None

    async def list_incomplete_operations(self) -> list[DeploymentOperationRecord]:
        stmt = (
            select(DeploymentOperationORM)
            .where(
                DeploymentOperationORM.status.in_(
                    [OperationStatus.PENDING.value, OperationStatus.RUNNING.value]
                )
            )
            .order_by(DeploymentOperationORM.created_at.asc())
        )
        rows = (await self._session.execute(stmt)).scalars().all()
        return [_to_operation_record(r) for r in rows]

    async def create_operation(
        self,
        *,
        operation_id: UUID,
        operation_type: OperationType,
        deployment_id: UUID,
        actor: str,
        idempotency_key: str | None = None,
        request_fingerprint: str | None = None,
        correlation_id: str | None = None,
        deadline_at: datetime | None = None,
    ) -> DeploymentOperationRecord:
        row = DeploymentOperationORM(
            id=operation_id,
            operation_type=operation_type.value,
            idempotency_key=idempotency_key,
            request_fingerprint=request_fingerprint,
            deployment_id=deployment_id,
            actor=actor,
            status=OperationStatus.PENDING.value,
            correlation_id=correlation_id,
            deadline_at=deadline_at,
            created_at=_utcnow(),
        )
        try:
            async with self._session.begin_nested():
                self._session.add(row)
                await self._session.flush()
        except IntegrityError as exc:
            raise DeploymentError(
                DeploymentErrorCode.IDEMPOTENCY_CONFLICT,
                "An operation with that idempotency key already exists.",
            ) from exc
        return _to_operation_record(row)

    async def update_operation_status(
        self,
        operation_id: UUID,
        *,
        status: OperationStatus,
        result_summary: dict[str, Any] | None = None,
        failure_code: str | None = None,
        failure_detail: str | None = None,
    ) -> DeploymentOperationRecord | None:
        row = await self._session.get(DeploymentOperationORM, operation_id)
        if row is None:
            return None
        now = _utcnow()
        row.status = status.value
        if status is OperationStatus.RUNNING and row.started_at is None:
            row.started_at = now
        if status in {
            OperationStatus.SUCCEEDED,
            OperationStatus.FAILED,
            OperationStatus.CANCELLED,
        }:
            row.completed_at = now
        if result_summary is not None:
            row.result_summary = result_summary
        if failure_code is not None:
            row.failure_code = failure_code
        if failure_detail is not None:
            row.failure_detail = failure_detail
        await self._session.flush()
        return _to_operation_record(row)
