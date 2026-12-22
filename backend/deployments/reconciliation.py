"""Restart recovery and complete-inventory reconciliation for persistent deployments."""

from __future__ import annotations

import asyncio
import contextlib
from typing import Any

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

            # 2. Verify-unload stale runtime instances not in the complete desired set.
            desired_keys = {d.runtime_instance_key for d in desired}
            stale_removed = 0
            stale_unload_failed = 0
            for key in list(rt.loaded_keys()):
                if key in desired_keys:
                    continue
                ident = _runtime_identity_from_key(key)
                if ident.instance_id is not None and any(
                    str(dep_id) == ident.instance_id for dep_id in active_dep_ids
                ):
                    # Skip instances belonging to currently executing controller operations.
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
                else:
                    stale_unload_failed += 1
                    logger.warning(
                        "reconciliation_stale_unload_failed",
                        runtime_key=key,
                        error_info=err_info,
                    )

            # 3. Reload missing/unhealthy desired deployments deterministically with bounded retry.
            recovered = 0
            failed = 0
            skipped_max_retries = 0
            skipped_active_op = 0
            for dep in desired:
                if dep.id in active_dep_ids or dep.id in self._controller.active_deployment_ids:
                    skipped_active_op += 1
                    continue

                cfg = DeploymentConfig.from_dict(dep.deployment_config)
                ident = _runtime_identity_from_key(dep.runtime_instance_key)
                if rt.is_loaded(ident):
                    await self._controller.refresh_validation_snapshot(deployment_id=dep.id)
                    await self._controller.router.register_ready(
                        deployment_id=dep.id,
                        model_id=dep.model_id,
                        version=ident.version,
                        runtime_instance_id=ident.instance_id or str(dep.id),
                        accepting=True,
                        activation_generation=dep.generation,
                    )
                    if dep.desired_state is DeploymentState.ACTIVE:
                        await self._controller.router.swap_active_route(
                            model_id=dep.model_id,
                            new_deployment_id=dep.id,
                            activation_generation=dep.generation,
                        )
                    continue

                if dep.retry_count >= cfg.max_retries:
                    skipped_max_retries += 1
                    continue

                if dep.retry_count > 0:
                    backoff = min(self._base_backoff_s * (2 ** (dep.retry_count - 1)), 5.0)
                    await asyncio.sleep(backoff)

                with contextlib.suppress(Exception):
                    async with session_scope(self._session_factory) as session:
                        repo = DeploymentRepository(session)
                        await repo.transition_state(
                            dep.id,
                            new_observed_state=DeploymentState.RECOVERING,
                            event_type="deployment.recovering",
                            actor=actor,
                            metadata={"retry_count": dep.retry_count},
                        )

                try:
                    await self._controller.execute_deploy(
                        deployment_id=dep.id,
                        actor=actor,
                        auto_activate=(dep.desired_state is DeploymentState.ACTIVE),
                        reason="startup_reconciliation" if startup else "reconciliation",
                    )
                    recovered += 1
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
                "desired_count": len(desired),
                "recovered": recovered,
                "failed": failed,
                "skipped_max_retries": skipped_max_retries,
                "skipped_active_op": skipped_active_op,
            }
