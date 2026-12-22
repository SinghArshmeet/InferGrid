"""Authoritative persistent deployment state machine and transition validation."""

from __future__ import annotations

from backend.deployments.contracts import DeploymentState
from backend.deployments.exceptions import DeploymentError, DeploymentErrorCode

ALLOWED_DEPLOYMENT_TRANSITIONS: dict[DeploymentState, frozenset[DeploymentState]] = {
    DeploymentState.PENDING: frozenset(
        {
            DeploymentState.VALIDATING,
            DeploymentState.RECOVERING,
            DeploymentState.FAILED,
            DeploymentState.STOPPED,
        }
    ),
    DeploymentState.VALIDATING: frozenset(
        {
            DeploymentState.LOADING,
            DeploymentState.RECOVERING,
            DeploymentState.FAILED,
            DeploymentState.STOPPED,
        }
    ),
    DeploymentState.LOADING: frozenset(
        {
            DeploymentState.WARMING,
            DeploymentState.RECOVERING,
            DeploymentState.FAILED,
            DeploymentState.STOPPED,
        }
    ),
    DeploymentState.WARMING: frozenset(
        {
            DeploymentState.READY,
            DeploymentState.RECOVERING,
            DeploymentState.FAILED,
            DeploymentState.STOPPED,
        }
    ),
    DeploymentState.READY: frozenset(
        {
            DeploymentState.ACTIVE,
            DeploymentState.DRAINING,
            DeploymentState.RECOVERING,
            DeploymentState.STOPPED,
            DeploymentState.DEGRADED,
            DeploymentState.FAILED,
        }
    ),
    DeploymentState.ACTIVE: frozenset(
        {
            DeploymentState.DRAINING,
            DeploymentState.DEGRADED,
            DeploymentState.RECOVERING,
            DeploymentState.FAILED,
            DeploymentState.READY,
        }
    ),
    DeploymentState.DRAINING: frozenset(
        {
            DeploymentState.STOPPED,
            DeploymentState.READY,
            DeploymentState.FAILED,
            DeploymentState.DEGRADED,
        }
    ),
    DeploymentState.STOPPED: frozenset(
        {
            DeploymentState.VALIDATING,
            DeploymentState.RECOVERING,
            DeploymentState.PENDING,
        }
    ),
    DeploymentState.DEGRADED: frozenset(
        {
            DeploymentState.RECOVERING,
            DeploymentState.DRAINING,
            DeploymentState.STOPPED,
            DeploymentState.FAILED,
            DeploymentState.ACTIVE,
            DeploymentState.READY,
        }
    ),
    DeploymentState.RECOVERING: frozenset(
        {
            DeploymentState.VALIDATING,
            DeploymentState.LOADING,
            DeploymentState.READY,
            DeploymentState.ACTIVE,
            DeploymentState.DEGRADED,
            DeploymentState.FAILED,
            DeploymentState.STOPPED,
        }
    ),
    DeploymentState.FAILED: frozenset(
        {
            DeploymentState.VALIDATING,
            DeploymentState.RECOVERING,
            DeploymentState.STOPPED,
        }
    ),
}


def validate_transition(current: DeploymentState, target: DeploymentState) -> None:
    """Validate that ``current -> target`` is legal; raise ``DeploymentError`` otherwise."""
    if current is target:
        return
    allowed = ALLOWED_DEPLOYMENT_TRANSITIONS.get(current, frozenset())
    if target not in allowed:
        raise DeploymentError(
            DeploymentErrorCode.INVALID_STATE_TRANSITION,
            f"Illegal deployment state transition: '{current.value}' -> '{target.value}'.",
        )
