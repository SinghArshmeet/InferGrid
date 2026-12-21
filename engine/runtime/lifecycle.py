"""Authoritative model instance lifecycle state machine.

Defines the single source of truth for allowed in-memory model instance
transitions inside an inference worker (distinct from the future persistent
deployment state machine stored in PostgreSQL).
"""

from __future__ import annotations

import logging
import threading

from engine.contracts.metadata import ModelLifecycleState
from engine.runtime.exceptions import EngineError, EngineErrorCode

logger = logging.getLogger(__name__)

ALLOWED_TRANSITIONS: dict[ModelLifecycleState, frozenset[ModelLifecycleState]] = {
    ModelLifecycleState.UNLOADED: frozenset({ModelLifecycleState.LOADING}),
    ModelLifecycleState.LOADING: frozenset(
        {
            ModelLifecycleState.WARMING,
            ModelLifecycleState.FAILED,
            ModelLifecycleState.UNLOADED,
        }
    ),
    ModelLifecycleState.WARMING: frozenset(
        {
            ModelLifecycleState.READY,
            ModelLifecycleState.FAILED,
            ModelLifecycleState.UNLOADED,
        }
    ),
    ModelLifecycleState.READY: frozenset(
        {
            ModelLifecycleState.DRAINING,
            ModelLifecycleState.FAILED,
        }
    ),
    ModelLifecycleState.DRAINING: frozenset(
        {
            ModelLifecycleState.UNLOADED,
            ModelLifecycleState.FAILED,
        }
    ),
    ModelLifecycleState.FAILED: frozenset(
        {
            ModelLifecycleState.LOADING,  # explicit recovery reload
            ModelLifecycleState.UNLOADED,
        }
    ),
}


def is_valid_transition(current: ModelLifecycleState, target: ModelLifecycleState) -> bool:
    """Return ``True`` when transitioning ``current -> target`` is permitted."""
    return target in ALLOWED_TRANSITIONS[current]


class ModelLifecycleController:
    """Thread-safe lifecycle coordinator for a single model instance."""

    def __init__(self, model_key: str) -> None:
        self._model_key = model_key
        self._lock = threading.Lock()
        self._state = ModelLifecycleState.UNLOADED
        self._last_error: str | None = None

    @property
    def state(self) -> ModelLifecycleState:
        with self._lock:
            return self._state

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    def transition(
        self,
        target: ModelLifecycleState,
        *,
        error: str | None = None,
    ) -> ModelLifecycleState:
        """Atomically move to ``target`` or raise ``INVALID_STATE_TRANSITION``."""
        with self._lock:
            current = self._state
            if not is_valid_transition(current, target):
                raise EngineError(
                    EngineErrorCode.INVALID_STATE_TRANSITION,
                    f"Model '{self._model_key}' cannot transition from "
                    f"'{current.value}' to '{target.value}'.",
                )
            self._state = target
            if target is ModelLifecycleState.FAILED:
                self._last_error = error
            elif target in {ModelLifecycleState.LOADING, ModelLifecycleState.UNLOADED}:
                self._last_error = None
            logger.info(
                "model_lifecycle_transition model=%s from=%s to=%s error=%s",
                self._model_key,
                current.value,
                target.value,
                error or "",
            )
            return target
