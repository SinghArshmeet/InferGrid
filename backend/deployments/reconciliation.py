"""Restart recovery and periodic reconciliation loop for persistent deployments."""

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
from backend.deployments.controller import DeploymentController, _runtime_identity_from_key

logger = get_logger(__name__)


class DeploymentReconciler:
    """Reconciles persisted desired deployment state against the live worker runtime.

    Safety guarantees:
    - Serialized under ``_lock`` so concurrent reconciliation triggers never
      double-load the same deployment.
    - Marks interrupted in-flight operations as ``FAILED`` on startup recovery.
    - Cleans up stale runtime slots that no longer correspond to desired deployments.
    - Uses bounded exponential backoff retries to prevent retry storms.
    """

    def __init__(
        self,
        *,
        session_factory: async_sessionmaker[AsyncSession],
        controller: DeploymentController,
        base_backoff_s: float = 0.25,
    ) -> None:
        self._session_factory = session_factory
        self._controller = controller
        self._base_backoff_s = base_backoff_s
        self._lock = asyncio.Lock()

    async def reconcile(self, *, actor: str = "reconciler") -> dict[str, Any]:
        """Run one full reconciliation pass safely under an exclusive lock."""
        async with self._lock:
            rt = self._controller._gateway.runtime
            if rt is None:
                return {"skipped": True, "reason": "runtime_disabled"}

            # 1. Fail any interrupted operations left PENDING/RUNNING across restart.
            interrupted = 0
            try:
                async with session_scope(self._session_factory) as session:
                    repo = DeploymentRepository(session)
                    for op in await repo.list_incomplete_operations():
                        await repo.update_operation_status(
                            op.id,
                            status=OperationStatus.FAILED,
                            failure_code="interrupted_by_restart",
                            failure_detail="Operation interrupted by application restart.",
                        )
                        interrupted += 1

                    desired = await repo.list_deployments(
                        desired_states=[DeploymentState.ACTIVE, DeploymentState.READY],
                        limit=200,
                    )
            except Exception as exc:
                logger.warning("reconciliation_db_unavailable", error=str(exc))
                return {"skipped": True, "reason": "database_unavailable", "error": str(exc)}

            # 2. Ensure stale runtime instances not in desired set are cleaned up.
            desired_keys = {d.runtime_instance_key for d in desired}
            stale_removed = 0
            for key in list(rt.loaded_keys()):
                if key not in desired_keys:
                    ident = _runtime_identity_from_key(key)
                    with contextlib.suppress(Exception):
                        await asyncio.to_thread(rt.unload_model, ident)
                        stale_removed += 1

            # 3. Reload missing/unhealthy desired deployments deterministically with bounded retry.
            recovered = 0
            failed = 0
            skipped_max_retries = 0
            for dep in desired:
                cfg = DeploymentConfig.from_dict(dep.deployment_config)
                ident = _runtime_identity_from_key(dep.runtime_instance_key)
                if rt.is_loaded(ident):
                    # Refresh in-memory routing and validation snapshot if still resident.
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

                # Reset observed state to RECOVERING -> VALIDATING cleanly inside a short tx.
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
                        reason="startup_reconciliation",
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
                "desired_count": len(desired),
                "recovered": recovered,
                "failed": failed,
                "skipped_max_retries": skipped_max_retries,
            }
