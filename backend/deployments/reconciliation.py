"""Restart recovery and complete-inventory reconciliation for persistent deployments."""

from __future__ import annotations

import asyncio
import contextlib
from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from backend.core.logging import get_logger
from backend.database.repositories.deployment_repo import DeploymentRepository
from backend.database.session import session_scope
from backend.deployments.contracts import (
    DeploymentConfig,
    DeploymentState,
    OperationStatus,
)
from backend.deployments.controller import (
    DeploymentController,
    _runtime_identity_from_key,
    verify_unload_model,
)
from backend.deployments.exceptions import DeploymentError, DeploymentErrorCode

logger = get_logger(__name__)


class DeploymentReconciler:
    """Reconciles persisted desired deployment state against the live worker runtime.

    Safety guarantees:
    - Serialized under ``_lock`` so concurrent reconciliation triggers never
      double-load the same deployment.
    - Retrieves the *complete* desired-state inventory via deterministic keyset
      pagination; aborts without destructive cleanup if any page fails.
    - Distinguishes startup-interrupted operations (``startup=True``) from live
      in-flight operations tracked by ``DeploymentController``.
    - Uses verified unload for stale slots and bounded exponential backoff retries.
    """

    def __init__(
        self,
        *,
        session_factory: async_sessionmaker[AsyncSession],
        controller: DeploymentController,
        base_backoff_s: float = 0.25,
        inventory_page_size: int = 100,
    ) -> None:
        self._session_factory = session_factory
        self._controller = controller
        self._base_backoff_s = base_backoff_s
        self._inventory_page_size = inventory_page_size
        self._lock = asyncio.Lock()

    async def reconcile(
        self,
        *,
        actor: str = "reconciler",
        startup: bool = False,
    ) -> dict[str, Any]:
        """Run one full reconciliation pass safely under an exclusive lock."""
        async with self._lock:
            rt = self._controller._gateway.runtime
            if rt is None:
                return {"skipped": True, "reason": "runtime_disabled"}

            active_op_ids = self._controller.active_operation_ids
            active_dep_ids = self._controller.active_deployment_ids

            # 1. Fail interrupted ops ONLY on startup recovery and never live active ops.
            interrupted = 0
            try:
                async with session_scope(self._session_factory) as session:
                    repo = DeploymentRepository(session)
                    if startup:
                        for op in await repo.list_incomplete_operations():
                            if op.id in active_op_ids:
                                continue
                            await repo.update_operation_status(
                                op.id,
                                status=OperationStatus.FAILED,
                                failure_code="interrupted_by_restart",
                                failure_detail="Operation interrupted by application restart.",
                            )
                            interrupted += 1

                    # Complete desired-state inventory via deterministic keyset pagination.
                    desired = await repo.list_all_desired_deployments(
                        desired_states=[DeploymentState.ACTIVE, DeploymentState.READY],
                        page_size=self._inventory_page_size,
                    )
            except Exception as exc:
                logger.warning("reconciliation_db_unavailable", error=str(exc))
                return {"skipped": True, "reason": "database_unavailable", "error": str(exc)}

            # Re-snapshot live deployment IDs after DB query to guard concurrent create/deploy.
            active_dep_ids = active_dep_ids | self._controller.active_deployment_ids

            # 2. Verify-unload stale runtime instances under runtime_ownership_lock,
            #    re-checking live ownership, execution leases, and current DB desired state
            #    so a deployment loaded/activated after Step 1 can never be unloaded as stale.
            desired_keys = {d.runtime_instance_key for d in desired}
            stale_removed = 0
            stale_unload_failed = 0
            stale_skipped_live = 0
            for key in list(rt.loaded_keys()):
                if key in desired_keys:
                    continue
                ident = _runtime_identity_from_key(key)
                async with self._controller.runtime_ownership_lock:
                    if not rt.is_loaded(ident):
                        continue

                    cand_dep_id: UUID | None = None
                    if ident.instance_id is not None:
                        with contextlib.suppress(ValueError):
                            cand_dep_id = UUID(ident.instance_id)

                    # Guard 1: active scheduled or direct controller operation owns this instance.
                    if cand_dep_id is not None and (
                        cand_dep_id in self._controller.active_deployment_ids
                    ):
                        stale_skipped_live += 1
                        continue

                    # Guard 2: live accepting router slot or active worker execution lease.
                    if cand_dep_id is not None:
                        (
                            reg,
                            accepting,
                            _draining,
                            exec_in_flight,
                            _ok,
                            _gen,
                        ) = await self._controller.router.get_slot_stats(cand_dep_id)
                        if (reg and accepting) or exec_in_flight > 0:
                            stale_skipped_live += 1
                            continue

                    # Guard 3: runtime-tracked in-flight execution (covers direct engine calls).
                    get_in_flight = getattr(rt, "get_in_flight_count", None)
                    if callable(get_in_flight) and int(get_in_flight(ident)) > 0:
                        stale_skipped_live += 1
                        continue

                    # Guard 4: authoritative DB PK re-check closes the stale-inventory window.
                    if cand_dep_id is not None:
                        try:
                            async with session_scope(self._session_factory) as session:
                                fresh = await DeploymentRepository(session).get_deployment(
                                    cand_dep_id
                                )
                        except Exception as exc:
                            logger.warning(
                                "reconciliation_stale_recheck_failed",
                                runtime_key=key,
                                error=str(exc),
                            )
                            stale_skipped_live += 1
                            continue
                        if fresh is not None and fresh.desired_state in {
                            DeploymentState.ACTIVE,
                            DeploymentState.READY,
                        }:
                            stale_skipped_live += 1
                            continue

                    outcome, err_info = await verify_unload_model(rt, ident)
                    if outcome in {"unloaded", "already_absent"}:
                        if outcome == "unloaded":
                            stale_removed += 1
                        self._controller._gateway.remove_provenance(
                            ident.model_id,
                            ident.version,
                            instance_id=ident.instance_id,
                        )
                        if cand_dep_id is not None:
                            await self._controller.router.unregister(cand_dep_id)
                    else:
                        stale_unload_failed += 1
                        logger.warning(
                            "reconciliation_stale_unload_failed",
                            runtime_key=key,
                            error_info=err_info,
                        )

            # 3. Reload missing/unhealthy desired deployments deterministically with CAS guards.
            recovered = 0
            failed = 0
            skipped_max_retries = 0
            skipped_active_op = 0
            skipped_stale_snapshot = 0
            for dep in desired:
                if dep.id in active_dep_ids or dep.id in self._controller.active_deployment_ids:
                    skipped_active_op += 1
                    continue

                cfg = DeploymentConfig.from_dict(dep.deployment_config)
                ident = _runtime_identity_from_key(dep.runtime_instance_key)
                if rt.is_loaded(ident):
                    async with self._controller.runtime_ownership_lock:
                        # Re-validate current DB desired state, generation, and active route
                        # before refreshing router state so stale snapshots cannot reactivate
                        # a stopped or replaced deployment.
                        async with session_scope(self._session_factory) as session:
                            repo = DeploymentRepository(session)
                            fresh = await repo.get_deployment(dep.id)
                            route = await repo.get_route(dep.model_id)
                        if (
                            fresh is None
                            or fresh.desired_state != dep.desired_state
                            or fresh.generation != dep.generation
                            or fresh.desired_state
                            not in {DeploymentState.ACTIVE, DeploymentState.READY}
                        ):
                            skipped_stale_snapshot += 1
                            continue
                        if (
                            fresh.desired_state is DeploymentState.ACTIVE
                            and route is not None
                            and route.active_deployment_id != dep.id
                        ):
                            skipped_stale_snapshot += 1
                            continue
                        await self._controller.refresh_validation_snapshot(deployment_id=dep.id)
                        await self._controller.router.register_ready(
                            deployment_id=dep.id,
                            model_id=dep.model_id,
                            version=ident.version,
                            runtime_instance_id=ident.instance_id or str(dep.id),
                            accepting=True,
                            activation_generation=fresh.generation,
                        )
                        if fresh.desired_state is DeploymentState.ACTIVE:
                            await self._controller.router.swap_active_route(
                                model_id=dep.model_id,
                                new_deployment_id=dep.id,
                                activation_generation=fresh.generation,
                            )
                    continue

                if dep.retry_count >= cfg.max_retries:
                    skipped_max_retries += 1
                    continue

                if dep.retry_count > 0:
                    backoff = min(self._base_backoff_s * (2 ** (dep.retry_count - 1)), 5.0)
                    await asyncio.sleep(backoff)

                # Transactionally claim recovery only if desired_state, generation, and
                # active model route still match the snapshot (SELECT ... FOR UPDATE CAS).
                try:
                    async with session_scope(self._session_factory) as session:
                        claimed = await DeploymentRepository(session).claim_for_recovery(
                            dep.id,
                            expected_desired_state=dep.desired_state,
                            expected_generation=dep.generation,
                            actor=actor,
                        )
                except Exception as exc:
                    failed += 1
                    logger.warning(
                        "reconciliation_claim_failed",
                        deployment_id=str(dep.id),
                        error=str(exc),
                    )
                    continue

                if claimed is None:
                    skipped_stale_snapshot += 1
                    continue

                try:
                    await self._controller.execute_deploy(
                        deployment_id=dep.id,
                        actor=actor,
                        auto_activate=(claimed.desired_state is DeploymentState.ACTIVE),
                        expected_desired_states=frozenset({claimed.desired_state}),
                        expected_deployment_generation=claimed.generation,
                        reason="startup_reconciliation" if startup else "reconciliation",
                    )
                    recovered += 1
                except DeploymentError as exc:
                    if exc.code is DeploymentErrorCode.ACTIVATION_CONFLICT:
                        skipped_stale_snapshot += 1
                    else:
                        failed += 1
                        logger.warning(
                            "reconciliation_deployment_failed",
                            deployment_id=str(dep.id),
                            error=str(exc),
                        )
                except Exception as exc:
                    failed += 1
                    logger.warning(
                        "reconciliation_deployment_failed",
                        deployment_id=str(dep.id),
                        error=str(exc),
                    )

            return {
                "interrupted_operations_failed": interrupted,
                "stale_instances_removed": stale_removed,
                "stale_unload_failed": stale_unload_failed,
                "stale_skipped_live": stale_skipped_live,
                "desired_count": len(desired),
                "recovered": recovered,
                "failed": failed,
                "skipped_max_retries": skipped_max_retries,
                "skipped_active_op": skipped_active_op,
                "skipped_stale_snapshot": skipped_stale_snapshot,
            }
