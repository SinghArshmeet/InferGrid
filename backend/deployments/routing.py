"""In-memory deployment routing table and per-deployment request draining."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import UTC, datetime
from uuid import UUID

from backend.deployments.exceptions import DeploymentError, DeploymentErrorCode


@dataclass
class _DeploymentSlot:
    deployment_id: UUID
    model_id: UUID
    version: str
    runtime_instance_id: str
    accepting: bool = False
    draining: bool = False
    in_flight: int = 0
    drain_event: asyncio.Event = field(default_factory=asyncio.Event)
    last_successful_inference_at: datetime | None = None
    activation_generation: int = 0

    def __post_init__(self) -> None:
        self.drain_event.set()


class DeploymentRouter:
    """Coherent in-memory routing and per-deployment drain accounting.

    Linearization point for atomic version switching: ``swap_active_route()``
    executes synchronously under an internal lock *after* PostgreSQL commits
    the authoritative ``model_routing`` row update. New admissions immediately
    resolve the new deployment while previously admitted requests continue
    holding their slot on the draining old deployment until completion.
    """

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._slots: dict[UUID, _DeploymentSlot] = {}
        self._active_by_model: dict[UUID, UUID] = {}

    async def register_ready(
        self,
        *,
        deployment_id: UUID,
        model_id: UUID,
        version: str,
        runtime_instance_id: str,
        accepting: bool = True,
        activation_generation: int = 0,
    ) -> None:
        async with self._lock:
            slot = self._slots.get(deployment_id)
            if slot is None:
                self._slots[deployment_id] = _DeploymentSlot(
                    deployment_id=deployment_id,
                    model_id=model_id,
                    version=version,
                    runtime_instance_id=runtime_instance_id,
                    accepting=accepting,
                    draining=False,
                    activation_generation=activation_generation,
                )
            else:
                slot.accepting = accepting
                slot.draining = False
                slot.runtime_instance_id = runtime_instance_id
                slot.activation_generation = max(slot.activation_generation, activation_generation)

    async def swap_active_route(
        self,
        *,
        model_id: UUID,
        new_deployment_id: UUID,
        activation_generation: int,
    ) -> UUID | None:
        """Atomically redirect default active traffic for ``model_id`` and return old ID."""
        async with self._lock:
            new_slot = self._slots.get(new_deployment_id)
            if new_slot is None:
                raise DeploymentError(
                    DeploymentErrorCode.DEPLOYMENT_NOT_ACTIVE,
                    f"Deployment '{new_deployment_id}' is not registered in the runtime router.",
                )
            old_id = self._active_by_model.get(model_id)
            if old_id is not None and old_id != new_deployment_id:
                old_slot = self._slots.get(old_id)
                if old_slot is not None:
                    old_slot.accepting = False
                    old_slot.draining = True
            new_slot.accepting = True
            new_slot.draining = False
            new_slot.activation_generation = activation_generation
            self._active_by_model[model_id] = new_deployment_id
            return old_id if old_id != new_deployment_id else None

    async def clear_active_route(
        self, model_id: UUID, *, deployment_id: UUID | None = None
    ) -> None:
        async with self._lock:
            current = self._active_by_model.get(model_id)
            if current is None:
                return
            if deployment_id is not None and current != deployment_id:
                return
            self._active_by_model.pop(model_id, None)

    async def get_active_deployment_id(self, model_id: UUID) -> UUID | None:
        async with self._lock:
            return self._active_by_model.get(model_id)

    async def begin_drain(self, deployment_id: UUID) -> int:
        """Stop admitting new requests to ``deployment_id`` and return current in-flight count."""
        async with self._lock:
            slot = self._slots.get(deployment_id)
            if slot is None:
                return 0
            slot.accepting = False
            slot.draining = True
            if self._active_by_model.get(slot.model_id) == deployment_id:
                self._active_by_model.pop(slot.model_id, None)
            if slot.in_flight == 0:
                slot.drain_event.set()
            else:
                slot.drain_event.clear()
            return slot.in_flight

    async def wait_for_drain(self, deployment_id: UUID, timeout_s: float) -> bool:
        """Wait up to ``timeout_s`` for admitted in-flight requests to finish.

        Returns ``True`` if drained cleanly, ``False`` if requests remain active
        when ``timeout_s`` expires (caller MUST NOT unload resources while
        worker execution still depends on them!).
        """
        async with self._lock:
            slot = self._slots.get(deployment_id)
            if slot is None or slot.in_flight == 0:
                return True
            ev = slot.drain_event
        try:
            await asyncio.wait_for(ev.wait(), timeout=timeout_s)
            return True
        except TimeoutError:
            return False

    async def unregister(self, deployment_id: UUID) -> None:
        async with self._lock:
            slot = self._slots.pop(deployment_id, None)
            if slot is not None and self._active_by_model.get(slot.model_id) == deployment_id:
                self._active_by_model.pop(slot.model_id, None)

    async def acquire_slot(self, deployment_id: UUID) -> str:
        """Admit one inference request onto ``deployment_id`` and return its instance_id."""
        async with self._lock:
            slot = self._slots.get(deployment_id)
            if slot is None:
                raise DeploymentError(
                    DeploymentErrorCode.DEPLOYMENT_NOT_ACTIVE,
                    f"Deployment '{deployment_id}' is not loaded for serving.",
                )
            if slot.draining:
                raise DeploymentError(
                    DeploymentErrorCode.DEPLOYMENT_DRAINING,
                    f"Deployment '{deployment_id}' is draining and rejects new requests.",
                )
            if not slot.accepting:
                raise DeploymentError(
                    DeploymentErrorCode.DEPLOYMENT_NOT_ACTIVE,
                    f"Deployment '{deployment_id}' is not accepting requests.",
                )
            slot.in_flight += 1
            slot.drain_event.clear()
            return slot.runtime_instance_id

    async def release_slot(self, deployment_id: UUID, *, succeeded: bool = False) -> None:
        """Release one previously admitted inference request slot (idempotent guard)."""
        async with self._lock:
            slot = self._slots.get(deployment_id)
            if slot is None:
                return
            slot.in_flight = max(0, slot.in_flight - 1)
            if succeeded:
                slot.last_successful_inference_at = datetime.now(tz=UTC)
            if slot.in_flight == 0:
                slot.drain_event.set()

    async def get_slot_stats(
        self,
        deployment_id: UUID,
    ) -> tuple[bool, bool, bool, int, datetime | None, int]:
        """Return ``(registered, accepting, draining, in_flight, last_ok_at, gen)``."""
        async with self._lock:
            slot = self._slots.get(deployment_id)
            if slot is None:
                return (False, False, False, 0, None, 0)
            return (
                True,
                slot.accepting,
                slot.draining,
                slot.in_flight,
                slot.last_successful_inference_at,
                slot.activation_generation,
            )

    async def clear(self) -> None:
        async with self._lock:
            self._slots.clear()
            self._active_by_model.clear()
