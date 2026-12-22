"""In-memory deployment routing table and worker-completion-aware request draining."""

from __future__ import annotations

import asyncio
import contextlib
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
    # Separate HTTP caller wait accounting from actual worker execution accounting.
    caller_in_flight: int = 0
    exec_in_flight: int = 0
    drain_event: asyncio.Event = field(default_factory=asyncio.Event)
    last_successful_inference_at: datetime | None = None
    activation_generation: int = 0

    def __post_init__(self) -> None:
        self.drain_event.set()


class ExecutionLease:
    """Exactly-once execution ownership token for a single admitted inference request.

    Separates HTTP caller completion from worker execution completion: a caller
    timing out or cancelling releases its *caller* wait immediately, while this
    lease stays held until worker completion, confirmed pre-dispatch cancellation,
    or worker termination.
    """

    def __init__(
        self,
        router: DeploymentRouter,
        deployment_id: UUID,
        runtime_instance_id: str,
    ) -> None:
        self._router = router
        self.deployment_id = deployment_id
        self.runtime_instance_id = runtime_instance_id
        self._caller_released = False
        self._exec_released = False

    async def release_caller(self, *, succeeded: bool = False) -> None:
        if self._caller_released:
            return
        self._caller_released = True
        await self._router._decrement_caller(self.deployment_id, succeeded=succeeded)

    async def release_execution(self) -> None:
        if self._exec_released:
            return
        self._exec_released = True
        await self._router._decrement_execution(self.deployment_id)

    def release_execution_nowait_from_thread(self, loop: asyncio.AbstractEventLoop) -> None:
        """Schedule exactly-once execution release safely from a worker IPC thread."""
        if self._exec_released:
            return
        if loop.is_closed():
            return
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(lambda: asyncio.create_task(self.release_execution()))


class DeploymentRouter:
    """Coherent in-memory routing and worker-completion-aware drain accounting.

    Linearization point for atomic version switching: ``swap_active_route()``
    executes synchronously under an internal lock *after* PostgreSQL commits
    the authoritative ``model_routing`` row update. Draining waits strictly for
    ``exec_in_flight == 0`` (actual worker execution completion), never merely
    for HTTP callers to finish waiting.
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
                    if old_slot.exec_in_flight > 0:
                        old_slot.drain_event.clear()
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
        """Stop admitting new requests to ``deployment_id`` and return active worker exec count."""
        async with self._lock:
            slot = self._slots.get(deployment_id)
            if slot is None:
                return 0
            slot.accepting = False
            slot.draining = True
            if self._active_by_model.get(slot.model_id) == deployment_id:
                self._active_by_model.pop(slot.model_id, None)
            if slot.exec_in_flight == 0:
                slot.drain_event.set()
            else:
                slot.drain_event.clear()
            return slot.exec_in_flight

    async def wait_for_drain(self, deployment_id: UUID, timeout_s: float) -> bool:
        """Wait up to ``timeout_s`` for actual worker executions to complete.

        Returns ``True`` only when ``exec_in_flight == 0``.
        """
        async with self._lock:
            slot = self._slots.get(deployment_id)
            if slot is None or slot.exec_in_flight == 0:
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

    async def acquire_lease(self, deployment_id: UUID) -> ExecutionLease:
        """Admit one request and return an exactly-once ``ExecutionLease``."""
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
            slot.caller_in_flight += 1
            slot.exec_in_flight += 1
            slot.drain_event.clear()
            return ExecutionLease(self, deployment_id, slot.runtime_instance_id)

    async def acquire_slot(self, deployment_id: UUID) -> str:
        """Backward-compatible helper acquiring a lease and returning ``runtime_instance_id``."""
        lease = await self.acquire_lease(deployment_id)
        return lease.runtime_instance_id

    async def release_slot(self, deployment_id: UUID, *, succeeded: bool = False) -> None:
        """Backward-compatible helper releasing both caller and execution counts once."""
        await self._decrement_caller(deployment_id, succeeded=succeeded)
        await self._decrement_execution(deployment_id)

    async def _decrement_caller(self, deployment_id: UUID, *, succeeded: bool = False) -> None:
        async with self._lock:
            slot = self._slots.get(deployment_id)
            if slot is None:
                return
            slot.caller_in_flight = max(0, slot.caller_in_flight - 1)
            if succeeded:
                slot.last_successful_inference_at = datetime.now(tz=UTC)

    async def _decrement_execution(self, deployment_id: UUID) -> None:
        async with self._lock:
            slot = self._slots.get(deployment_id)
            if slot is None:
                return
            slot.exec_in_flight = max(0, slot.exec_in_flight - 1)
            if slot.exec_in_flight == 0:
                slot.drain_event.set()

    async def get_slot_stats(
        self,
        deployment_id: UUID,
    ) -> tuple[bool, bool, bool, int, datetime | None, int]:
        """Return ``(registered, accepting, draining, exec_in_flight, last_ok_at, gen)``."""
        async with self._lock:
            slot = self._slots.get(deployment_id)
            if slot is None:
                return (False, False, False, 0, None, 0)
            return (
                True,
                slot.accepting,
                slot.draining,
                slot.exec_in_flight,
                slot.last_successful_inference_at,
                slot.activation_generation,
            )

    async def get_detailed_counts(self, deployment_id: UUID) -> tuple[int, int]:
        """Return ``(caller_in_flight, exec_in_flight)`` for tests and diagnostics."""
        async with self._lock:
            slot = self._slots.get(deployment_id)
            if slot is None:
                return (0, 0)
            return (slot.caller_in_flight, slot.exec_in_flight)

    async def clear(self) -> None:
        async with self._lock:
            self._slots.clear()
            self._active_by_model.clear()
