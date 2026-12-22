"""Lightweight deployment health snapshot builder (zero inference execution)."""

from __future__ import annotations

from dataclasses import asdict
from datetime import UTC, datetime

from engine.contracts.configuration import ModelIdentity
from engine.runtime.manager import RuntimeManager

from backend.deployments.contracts import (
    DeploymentHealthSnapshot,
    DeploymentRecord,
    DeploymentState,
)
from backend.deployments.routing import DeploymentRouter


async def build_deployment_health(
    *,
    deployment: DeploymentRecord,
    router: DeploymentRouter,
    runtime: RuntimeManager | None,
    is_routed_active: bool,
) -> DeploymentHealthSnapshot:
    """Assemble lightweight health diagnostics without executing model inference."""
    now = datetime.now(tz=UTC)
    (
        registered,
        accepting,
        draining,
        in_flight,
        last_ok_at,
        router_gen,
    ) = await router.get_slot_stats(deployment.id)

    worker_available = False
    model_ready = False
    memory: dict[str, object] = {}

    if runtime is not None:
        rh = runtime.health_check(timeout_s=2.0)
        worker_available = rh.worker_alive
        if rh.memory is not None:
            memory = asdict(rh.memory)
        if worker_available:
            # Split runtime_instance_key if present; check parent-tracked loaded state first
            model_ready = any(k == deployment.runtime_instance_key for k in runtime.loaded_keys())
            if model_ready:
                try:
                    # Extract instance_id suffix if present for exact identity check
                    if "#" in deployment.runtime_instance_key:
                        base, inst_id = deployment.runtime_instance_key.split("#", 1)
                        model_name, ver = base.rsplit(":", 1)
                        ident = ModelIdentity(model_id=model_name, version=ver, instance_id=inst_id)
                    else:
                        model_name, ver = deployment.runtime_instance_key.rsplit(":", 1)
                        ident = ModelIdentity(model_id=model_name, version=ver)
                    m_status = runtime.get_model_status(ident, timeout_s=2.0)
                    model_ready = m_status.state.value == "ready"
                    if m_status.memory is not None:
                        memory = asdict(m_status.memory)
                except Exception:
                    model_ready = False

    warmup_completed = deployment.observed_state in {
        DeploymentState.READY,
        DeploymentState.ACTIVE,
        DeploymentState.DRAINING,
    } or (registered and accepting)

    return DeploymentHealthSnapshot(
        deployment_id=deployment.id,
        model_id=deployment.model_id,
        observed_state=deployment.observed_state,
        desired_state=deployment.desired_state,
        worker_available=worker_available,
        model_ready=model_ready,
        warmup_completed=warmup_completed,
        is_routed_active=is_routed_active,
        is_draining=draining,
        in_flight_requests=in_flight,
        activation_generation=max(deployment.generation, router_gen),
        last_successful_inference_at=last_ok_at,
        last_health_check_at=now,
        recent_failure_code=deployment.failure_code,
        recent_failure_reason=deployment.failure_reason,
        memory=memory,
    )
