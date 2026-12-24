"""Phase 7.4 live PostgreSQL deadlock, lock-order, and connection-pool lifecycle tests."""

from __future__ import annotations

import asyncio
import os
import struct
import threading
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
from backend.api.app import create_app
from backend.auth.passwords import hash_password
from backend.core.config import AppEnvironment, Settings
from backend.database.configuration import DatabaseSettings
from backend.database.models.auth import ApiKeyORM, SecurityAuditEventORM, UserORM
from backend.database.models.deployments import (
    DeploymentEventORM,
    DeploymentOperationORM,
    DeploymentORM,
    ModelRoutingORM,
)
from backend.database.models.registry import (
    ModelArtifactORM,
    ModelORM,
    ModelVersionORM,
    RegistryEventORM,
    ValidationRecordORM,
)
from backend.database.repositories.deployment_repo import DeploymentRepository
from backend.database.repositories.registry_repo import SqlAlchemyRegistryRepository
from backend.database.session import (
    create_engine_from_settings,
    create_session_factory,
    get_pool_diagnostics,
    session_scope,
)
from backend.deployments.contracts import DeploymentState
from backend.deployments.controller import DeploymentController
from backend.deployments.reconciliation import DeploymentReconciler
from backend.deployments.routing import DeploymentRouter
from backend.registry.contracts import ArtifactFormat, ValidationOutcome, VersionStatus
from backend.registry.service import ModelRegistryService
from backend.services.inference import InferenceGatewayService
from backend.storage.local import LocalArtifactStore
from engine.contracts.configuration import ModelIdentity, PrecisionKind, TensorDType
from engine.contracts.metadata import (
    HardwareCapabilities,
    ModelLifecycleState,
    ModelStatus,
)
from engine.contracts.requests import TensorPayload
from engine.contracts.responses import InferenceResponse, InferenceTiming
from engine.runtime.exceptions import EngineError, EngineErrorCode
from sqlalchemy import delete, select

_RUN_PG = os.environ.get("INFERGRID_RUN_POSTGRES_TESTS") == "1"
_RUN_REDIS = os.environ.get("INFERGRID_RUN_REDIS_TESTS") == "1"


def _redis_url_for_test() -> str:
    cfg = Settings()
    if cfg.redis_url:
        base = cfg.redis_url.rsplit("/", 1)[0]
        return f"{base}/15"
    return os.environ.get("INFERGRID_REDIS_URL", "redis://127.0.0.1:6379/15")


async def _seed_model_and_dep(
    sf: Any,
    store: LocalArtifactStore,
    tmp_path: Path,
    *,
    desired_state: DeploymentState = DeploymentState.ACTIVE,
    observed_state: DeploymentState = DeploymentState.DEGRADED,
    activate_route: bool = False,
) -> tuple[UUID, str, UUID, UUID, UUID, str, str]:
    suffix = uuid4().hex[:8]
    async with session_scope(sf) as session:
        reg = ModelRegistryService(SqlAlchemyRegistryRepository(session), store)
        model = await reg.register_model(
            name=f"p74-lock-{suffix}",
            description="Phase 7.4 lock test model",
            task_type="classification",
            architecture="tiny_conv",
        )
        ver = await reg.create_version(
            model_id=model.id,
            version="1.0.0",
            framework="pytorch",
            input_schema={"name": "input", "shape": [-1, 3, 16, 16], "dtype": "float32"},
            output_schema={"name": "logits", "shape": [-1, 10], "dtype": "float32"},
        )
        ckpt = tmp_path / f"w-{suffix}.pt"
        ckpt.write_bytes(b"p74-weights")
        art = await reg.register_artifact(
            version_id=ver.id,
            source_path=ckpt,
            artifact_format=ArtifactFormat.PYTORCH_STATE_DICT,
        )
        await reg.record_validation_evidence(
            artifact=art,
            backend="pytorch",
            backend_version="2.15.0+cpu",
            device_type="cpu",
            device_hardware_identity="cpu",
            precision="fp32",
            batch_size=1,
            input_signature="(-1,3,16,16):float32",
            validation_policy_version="combined_v1",
            numerical_metrics={"source": "p74_test"},
            validation_status=ValidationOutcome.VALIDATED_PASS,
        )
        await reg.transition_version_status(version_id=ver.id, target=VersionStatus.VALIDATING)
        await reg.transition_version_status(version_id=ver.id, target=VersionStatus.READY)
        dep_id = uuid4()
        runtime_key = f"{model.normalized_name}:1.0.0#{dep_id}"
        repo = DeploymentRepository(session)
        await repo.create_deployment(
            deployment_id=dep_id,
            model_id=model.id,
            model_version_id=ver.id,
            artifact_id=art.id,
            artifact_sha256=art.sha256_digest,
            backend="pytorch",
            backend_version="2.15.0+cpu",
            device_type="cpu",
            device_identity="cpu",
            precision="fp32",
            validated_batch_sizes=[1],
            validation_policy_version="combined_v1",
            max_batch_size=4,
            deployment_config={"max_retries": 3},
            runtime_instance_key=runtime_key,
            desired_state=desired_state,
            created_by_user_id=None,
            created_by_actor="test",
        )
        if observed_state in {
            DeploymentState.LOADING,
            DeploymentState.READY,
            DeploymentState.ACTIVE,
            DeploymentState.DEGRADED,
        }:
            await repo.transition_state(
                dep_id,
                new_observed_state=DeploymentState.VALIDATING,
                event_type="deployment.validating",
            )
            await repo.transition_state(
                dep_id,
                new_observed_state=DeploymentState.LOADING,
                event_type="deployment.loading",
            )
        if observed_state in {
            DeploymentState.READY,
            DeploymentState.ACTIVE,
            DeploymentState.DEGRADED,
        }:
            await repo.transition_state(
                dep_id,
                new_observed_state=DeploymentState.WARMING,
                event_type="deployment.warming",
            )
            await repo.transition_state(
                dep_id,
                new_observed_state=DeploymentState.READY,
                event_type="deployment.ready",
            )
        if observed_state is DeploymentState.DEGRADED:
            await repo.transition_state(
                dep_id,
                new_observed_state=DeploymentState.DEGRADED,
                event_type="deployment.degraded",
            )
        if activate_route:
            await repo.atomic_activate_route(
                model_id=model.id,
                new_deployment_id=dep_id,
                actor="seed",
                reason="seed",
            )
        return (
            model.id,
            model.normalized_name,
            ver.id,
            art.id,
            dep_id,
            art.sha256_digest,
            runtime_key,
        )


async def _cleanup_model(sf: Any, model_id: UUID | None) -> None:
    if model_id is None:
        return
    async with session_scope(sf) as session:
        dep_ids = list(
            (
                await session.execute(
                    select(DeploymentORM.id).where(DeploymentORM.model_id == model_id)
                )
            )
            .scalars()
            .all()
        )
        ver_ids = list(
            (
                await session.execute(
                    select(ModelVersionORM.id).where(ModelVersionORM.model_id == model_id)
                )
            )
            .scalars()
            .all()
        )
        await session.execute(delete(ModelRoutingORM).where(ModelRoutingORM.model_id == model_id))
        if dep_ids:
            await session.execute(
                delete(DeploymentEventORM).where(DeploymentEventORM.deployment_id.in_(dep_ids))
            )
            await session.execute(
                delete(DeploymentOperationORM).where(
                    DeploymentOperationORM.deployment_id.in_(dep_ids)
                )
            )
        await session.execute(delete(DeploymentORM).where(DeploymentORM.model_id == model_id))
        if ver_ids:
            art_ids = list(
                (
                    await session.execute(
                        select(ModelArtifactORM.id).where(
                            ModelArtifactORM.model_version_id.in_(ver_ids)
                        )
                    )
                )
                .scalars()
                .all()
            )
            if art_ids:
                await session.execute(
                    delete(ValidationRecordORM).where(ValidationRecordORM.artifact_id.in_(art_ids))
                )
            await session.execute(
                delete(ModelArtifactORM).where(ModelArtifactORM.model_version_id.in_(ver_ids))
            )
        await session.execute(delete(RegistryEventORM).where(RegistryEventORM.model_id == model_id))
        await session.execute(delete(ModelVersionORM).where(ModelVersionORM.model_id == model_id))
        await session.execute(delete(ModelORM).where(ModelORM.id == model_id))


async def _cleanup_users_and_model(
    sf: Any,
    model_id: UUID | None,
    user_ids: list[UUID],
    emails: list[str],
) -> None:
    await _cleanup_model(sf, model_id)
    async with session_scope(sf) as session:
        if user_ids:
            await session.execute(delete(ApiKeyORM).where(ApiKeyORM.user_id.in_(user_ids)))
        if emails:
            await session.execute(
                delete(SecurityAuditEventORM).where(SecurityAuditEventORM.actor.in_(emails))
            )
        if user_ids:
            actor_labels = [f"user:{uid}" for uid in user_ids]
            await session.execute(
                delete(SecurityAuditEventORM).where(SecurityAuditEventORM.actor.in_(actor_labels))
            )
            await session.execute(delete(UserORM).where(UserORM.id.in_(user_ids)))


@pytest.mark.postgres
@pytest.mark.skipif(not _RUN_PG, reason="Requires live PostgreSQL 16.")
async def test_step1_recovery_vs_stop_no_deadlock(tmp_path: Path) -> None:
    """Step 1 global lock order (models -> model_routing -> deployments) prevents AB-BA."""
    eng = create_engine_from_settings(DatabaseSettings())
    sf = create_session_factory(eng)
    store = LocalArtifactStore(tmp_path / "store")
    mid: UUID | None = None
    try:
        mid, _mname, _vid, _aid, dep_id, _sha, _rkey = await _seed_model_and_dep(
            sf,
            store,
            tmp_path,
            desired_state=DeploymentState.ACTIVE,
            observed_state=DeploymentState.DEGRADED,
            activate_route=True,
        )
        stop_locked = asyncio.Event()
        release_stop = asyncio.Event()

        async def _stop_tx() -> None:
            async with session_scope(sf) as session:
                repo = DeploymentRepository(session)
                await repo.lock_model_routing_scope(mid)
                stop_locked.set()
                await release_stop.wait()
                await repo.get_deployment(dep_id, for_update=True)
                await repo.clear_route_if_matches(mid, dep_id)
                await repo.transition_state(
                    dep_id,
                    new_observed_state=DeploymentState.DRAINING,
                    desired_state=DeploymentState.STOPPED,
                    event_type="deployment.draining",
                    scope_locked=True,
                )

        async def _step1_tx() -> DeploymentState:
            await stop_locked.wait()
            async with session_scope(sf) as session:
                repo = DeploymentRepository(session)
                cur = await repo.lock_deployment_for_update(dep_id)
                assert cur is not None
                return cur.desired_state

        stop_task = asyncio.create_task(_stop_tx())
        step1_task = asyncio.create_task(_step1_tx())
        await stop_locked.wait()
        await asyncio.sleep(0.05)
        release_stop.set()

        _, observed_desired = await asyncio.wait_for(
            asyncio.gather(stop_task, step1_task), timeout=5.0
        )
        assert observed_desired is DeploymentState.STOPPED
    finally:
        await _cleanup_model(sf, mid)
        await eng.dispose()


@pytest.mark.postgres
@pytest.mark.skipif(not _RUN_PG, reason="Requires live PostgreSQL 16.")
async def test_step5_ready_transition_vs_stop_no_deadlock(tmp_path: Path) -> None:
    """Exact CI run 51443852853 scenario: Step 5 WARMING->READY vs stop_deployment."""
    eng = create_engine_from_settings(DatabaseSettings())
    sf = create_session_factory(eng)
    store = LocalArtifactStore(tmp_path / "store")
    mid: UUID | None = None
    try:
        mid, _mname, _vid, _aid, dep_id, _sha, _rkey = await _seed_model_and_dep(
            sf,
            store,
            tmp_path,
            desired_state=DeploymentState.ACTIVE,
            observed_state=DeploymentState.LOADING,
            activate_route=False,
        )
        step5_locked = asyncio.Event()
        release_step5 = asyncio.Event()

        async def _step5_tx() -> None:
            async with session_scope(sf) as session:
                repo = DeploymentRepository(session)
                cur = await repo.lock_deployment_for_update(dep_id)
                assert cur is not None
                step5_locked.set()
                await release_step5.wait()
                await repo.transition_state(
                    dep_id,
                    new_observed_state=DeploymentState.WARMING,
                    event_type="deployment.warming",
                    scope_locked=True,
                )
                await repo.transition_state(
                    dep_id,
                    new_observed_state=DeploymentState.READY,
                    event_type="deployment.ready",
                    clear_failure=True,
                    reset_retry=True,
                    mark_health_check=True,
                    scope_locked=True,
                )

        async def _stop_tx() -> None:
            await step5_locked.wait()
            async with session_scope(sf) as session:
                repo = DeploymentRepository(session)
                await repo.lock_model_routing_scope(mid)
                dep = await repo.get_deployment(dep_id, for_update=True)
                assert dep is not None
                await repo.clear_route_if_matches(mid, dep_id)
                await repo.transition_state(
                    dep_id,
                    new_observed_state=DeploymentState.DRAINING,
                    desired_state=DeploymentState.STOPPED,
                    event_type="deployment.draining",
                    scope_locked=True,
                )

        t5 = asyncio.create_task(_step5_tx())
        ts = asyncio.create_task(_stop_tx())
        await step5_locked.wait()
        await asyncio.sleep(0.05)
        release_step5.set()

        await asyncio.wait_for(asyncio.gather(t5, ts), timeout=5.0)
        async with session_scope(sf) as session:
            row = await DeploymentRepository(session).get_deployment(dep_id)
            route = await DeploymentRepository(session).get_route(mid)
        assert row is not None
        assert row.desired_state is DeploymentState.STOPPED
        assert row.observed_state is DeploymentState.DRAINING
        assert route is None
    finally:
        await _cleanup_model(sf, mid)
        await eng.dispose()


@pytest.mark.postgres
@pytest.mark.skipif(not _RUN_PG, reason="Requires live PostgreSQL 16.")
async def test_transition_state_default_locking_vs_stop_no_deadlock(tmp_path: Path) -> None:
    """Default transition_state(scope_locked=False) acquires models->model_routing->deployments."""
    eng = create_engine_from_settings(DatabaseSettings())
    sf = create_session_factory(eng)
    store = LocalArtifactStore(tmp_path / "store")
    mid: UUID | None = None
    try:
        mid, _mname, _vid, _aid, dep_id, _sha, _rkey = await _seed_model_and_dep(
            sf,
            store,
            tmp_path,
            desired_state=DeploymentState.ACTIVE,
            observed_state=DeploymentState.LOADING,
            activate_route=False,
        )
        stop_locked = asyncio.Event()
        release_stop = asyncio.Event()

        async def _stop_tx() -> None:
            async with session_scope(sf) as session:
                repo = DeploymentRepository(session)
                await repo.lock_model_routing_scope(mid)
                stop_locked.set()
                await release_stop.wait()
                await repo.get_deployment(dep_id, for_update=True)
                await repo.transition_state(
                    dep_id,
                    new_observed_state=DeploymentState.FAILED,
                    desired_state=DeploymentState.STOPPED,
                    event_type="deployment.failed",
                    scope_locked=True,
                )

        from backend.deployments.exceptions import DeploymentError, DeploymentErrorCode

        async def _ready_tx() -> str:
            await stop_locked.wait()
            async with session_scope(sf) as session:
                repo = DeploymentRepository(session)
                # Uses default scope_locked=False (covers cleanup/compensation paths too).
                try:
                    await repo.transition_state(
                        dep_id,
                        new_observed_state=DeploymentState.READY,
                        event_type="deployment.ready",
                    )
                    return "transitioned"
                except DeploymentError as exc:
                    assert exc.code is DeploymentErrorCode.INVALID_STATE_TRANSITION
                    return "rejected_stale_state"

        ts = asyncio.create_task(_stop_tx())
        tr = asyncio.create_task(_ready_tx())
        await stop_locked.wait()
        await asyncio.sleep(0.05)
        release_stop.set()

        _, ready_outcome = await asyncio.wait_for(asyncio.gather(ts, tr), timeout=5.0)
        assert ready_outcome == "rejected_stale_state"
        async with session_scope(sf) as session:
            row = await DeploymentRepository(session).get_deployment(dep_id)
        assert row is not None
        assert row.desired_state is DeploymentState.STOPPED
    finally:
        await _cleanup_model(sf, mid)
        await eng.dispose()


@pytest.mark.postgres
@pytest.mark.skipif(not _RUN_PG, reason="Requires live PostgreSQL 16.")
async def test_concurrent_activation_and_recovery_no_deadlock(tmp_path: Path) -> None:
    """Concurrent atomic_activate_route(v2) vs claim_for_recovery(v1) serializes cleanly."""
    eng = create_engine_from_settings(DatabaseSettings())
    sf = create_session_factory(eng)
    store = LocalArtifactStore(tmp_path / "store")
    mid: UUID | None = None
    try:
        mid, mname, vid, aid, v1, sha, _rkey = await _seed_model_and_dep(
            sf,
            store,
            tmp_path,
            desired_state=DeploymentState.ACTIVE,
            observed_state=DeploymentState.DEGRADED,
            activate_route=True,
        )
        v2 = uuid4()
        async with session_scope(sf) as session:
            repo = DeploymentRepository(session)
            await repo.create_deployment(
                deployment_id=v2,
                model_id=mid,
                model_version_id=vid,
                artifact_id=aid,
                artifact_sha256=sha,
                backend="pytorch",
                backend_version="2.15.0+cpu",
                device_type="cpu",
                device_identity="cpu",
                precision="fp32",
                validated_batch_sizes=[1],
                validation_policy_version="combined_v1",
                max_batch_size=1,
                deployment_config={"max_retries": 3},
                runtime_instance_key=f"{mname}:1.0.0#{v2}",
                desired_state=DeploymentState.READY,
                created_by_user_id=None,
                created_by_actor="test",
            )
            for st in (
                DeploymentState.VALIDATING,
                DeploymentState.LOADING,
                DeploymentState.WARMING,
                DeploymentState.READY,
            ):
                await repo.transition_state(v2, new_observed_state=st, event_type=f"dep.{st.value}")

        barrier = asyncio.Barrier(2)

        async def _activate_v2() -> None:
            await barrier.wait()
            async with session_scope(sf) as session:
                await DeploymentRepository(session).atomic_activate_route(
                    model_id=mid,
                    new_deployment_id=v2,
                    actor="op",
                    reason="upgrade",
                )

        async def _recover_v1() -> None:
            await barrier.wait()
            async with session_scope(sf) as session:
                await DeploymentRepository(session).claim_for_recovery(
                    v1,
                    expected_desired_state=DeploymentState.ACTIVE,
                    expected_generation=1,
                    actor="reconciler",
                )

        await asyncio.wait_for(asyncio.gather(_activate_v2(), _recover_v1()), timeout=5.0)
        async with session_scope(sf) as session:
            route = await DeploymentRepository(session).get_route(mid)
            v1_row = await DeploymentRepository(session).get_deployment(v1)
        assert route is not None and route.active_deployment_id == v2
        assert v1_row is not None
    finally:
        await _cleanup_model(sf, mid)
        await eng.dispose()


class _BarrierFakeRuntime:
    """Minimal fake runtime matching the worker interface with deterministic barriers."""

    def __init__(
        self, *, entered: threading.Event | None = None, release: threading.Event | None = None
    ) -> None:
        self._entered = entered
        self._release = release
        self._loaded: dict[str, ModelIdentity] = {}
        self.infer_error: EngineError | None = None

    def get_hardware_capabilities(
        self,
        *,
        device_index: int = 0,
        probe_cuda: bool = False,
        backend: str = "pytorch",
        timeout_s: float = 10.0,
    ) -> HardwareCapabilities:
        return HardwareCapabilities(
            backend_version="2.15.0+cpu",
            cuda_available=False,
            device_hardware_identity="cpu",
            cpu_total_mib=8192.0,
            cpu_available_mib=4096.0,
        )

    def load_model(self, spec: Any, *, warmup: bool = True) -> ModelStatus:
        key = spec.identity.key
        self._loaded[key] = spec.identity
        return ModelStatus(
            identity=spec.identity,
            state=ModelLifecycleState.READY,
            backend=spec.backend_config.backend.value,
            device=spec.backend_config.device.value,
            precision="fp32",
            load_duration_ms=1.0,
            warmup_duration_ms=0.5,
        )

    def get_in_flight_count(self, identity: ModelIdentity) -> int:
        return 0

    def unload_model(self, identity: ModelIdentity) -> bool:
        return self._loaded.pop(identity.key, None) is not None

    def is_loaded(self, identity: ModelIdentity) -> bool:
        return identity.key in self._loaded

    def loaded_keys(self) -> list[str]:
        return list(self._loaded.keys())

    async def async_infer(
        self,
        req: Any,
        *,
        timeout_s: float | None = None,
        on_execution_complete: Any = None,
    ) -> InferenceResponse:
        def _run() -> None:
            if self._entered is not None:
                self._entered.set()
            if self._release is not None:
                self._release.wait(timeout=5.0)

        try:
            if self._entered is not None or self._release is not None:
                await asyncio.to_thread(_run)
            if self.infer_error is not None:
                raise self.infer_error
            out_bytes = struct.pack("<10f", *[float(i) for i in range(10)])
            return InferenceResponse(
                request_id=req.request_id,
                model=req.model,
                backend="pytorch",
                device="cpu",
                precision=PrecisionKind.FP32,
                output=TensorPayload(
                    name="logits",
                    dtype=TensorDType.FLOAT32,
                    shape=(1, 10),
                    data=out_bytes,
                ),
                timing=InferenceTiming(
                    admission_timestamp_ns=0,
                    queue_wait_ms=0.1,
                    h2d_transfer_ms=0.0,
                    model_exec_ms=0.2,
                    d2h_transfer_ms=0.0,
                    worker_total_ms=0.3,
                    total_ms=0.4,
                ),
            )
        finally:
            if on_execution_complete is not None:
                on_execution_complete()


@pytest.mark.postgres
@pytest.mark.skipif(not _RUN_PG, reason="Requires live PostgreSQL 16.")
async def test_mid_load_stop_vs_recovery_zero_deadlocks(tmp_path: Path) -> None:
    """Mid-load operator stop vs reconciler completes cleanly with zero deadlocks."""
    eng = create_engine_from_settings(DatabaseSettings())
    sf = create_session_factory(eng)
    store = LocalArtifactStore(tmp_path / "store")
    mid: UUID | None = None
    try:
        mid, _mname, _vid, _aid, v1, _sha, v1_key = await _seed_model_and_dep(
            sf,
            store,
            tmp_path,
            desired_state=DeploymentState.ACTIVE,
            observed_state=DeploymentState.DEGRADED,
        )
        rt = _BarrierFakeRuntime()
        entered = threading.Event()
        release = threading.Event()
        orig_load = rt.load_model

        def _blocked_load(spec: Any, *, warmup: bool = True) -> ModelStatus:
            entered.set()
            release.wait(timeout=5.0)
            return orig_load(spec, warmup=warmup)

        rt.load_model = _blocked_load  # type: ignore[method-assign]
        router = DeploymentRouter()
        ctrl = DeploymentController(
            session_factory=sf,
            store=store,
            gateway=InferenceGatewayService(rt),  # type: ignore[arg-type]
            router=router,
        )
        reconciler = DeploymentReconciler(session_factory=sf, controller=ctrl)
        rec_task = asyncio.create_task(reconciler.reconcile(actor="rec", startup=False))
        await asyncio.to_thread(entered.wait, 3.0)
        assert entered.is_set()
        stop_task = asyncio.create_task(ctrl.stop_deployment(deployment_id=v1, actor="op"))
        await asyncio.sleep(0.05)
        release.set()

        rec, stop_res = await asyncio.wait_for(asyncio.gather(rec_task, stop_task), timeout=5.0)
        assert rec["failed"] == 0
        assert stop_res["state"] == DeploymentState.STOPPED.value
        assert v1_key not in rt.loaded_keys()
        async with session_scope(sf) as session:
            row = await DeploymentRepository(session).get_deployment(v1)
        assert row is not None
        assert row.desired_state is DeploymentState.STOPPED
        assert row.observed_state is DeploymentState.STOPPED
    finally:
        await _cleanup_model(sf, mid)
        await eng.dispose()


@pytest.mark.postgres
@pytest.mark.skipif(not (_RUN_PG and _RUN_REDIS), reason="Requires live PostgreSQL 16 and Redis 7.")
async def test_auth_session_release_constrained_pool_gpu_barrier_and_503_recovery(
    tmp_path: Path,
) -> None:
    """Verifies single-connection auth+admission, blocked GPU release, same API key & 503."""
    db_url = DatabaseSettings().database_url
    redis_url = _redis_url_for_test()
    store_root = tmp_path / "artifacts"
    store = LocalArtifactStore(store_root)
    suffix = uuid4().hex[:8]
    admin_email = f"p74-admin-{suffix}@infergrid.local"
    viewer_email = f"p74-viewer-{suffix}@infergrid.local"
    pw = "P74Password123!"

    setup_eng = create_engine_from_settings(DatabaseSettings(database_url=db_url))
    setup_sf = create_session_factory(setup_eng)

    model_id: UUID | None = None
    admin_id: UUID | None = None
    viewer_id: UUID | None = None
    art_id: UUID | None = None
    art_sha = ""
    dep_id = uuid4()
    version_id: UUID | None = None
    mname = f"p74-pool-{suffix}"
    try:
        async with session_scope(setup_sf) as session:
            admin = UserORM(
                email=admin_email,
                display_name="P74 Admin",
                password_hash=hash_password(pw),
                role="admin",
                is_active=True,
            )
            viewer = UserORM(
                email=viewer_email,
                display_name="P74 Viewer",
                password_hash=hash_password(pw),
                role="viewer",
                is_active=True,
            )
            session.add_all([admin, viewer])
            await session.flush()
            admin_id, viewer_id = admin.id, viewer.id

            reg = ModelRegistryService(SqlAlchemyRegistryRepository(session), store)
            model = await reg.register_model(
                name=mname,
                description="Pool lifecycle test model",
                task_type="classification",
                architecture="tiny_conv",
                owner_user_id=admin.id,
                visibility="private",
            )
            ver = await reg.create_version(
                model_id=model.id,
                version="1.0.0",
                framework="pytorch",
                input_schema={"name": "input", "shape": [-1, 3, 4, 4], "dtype": "float32"},
                output_schema={"name": "logits", "shape": [-1, 10], "dtype": "float32"},
            )
            ckpt = tmp_path / "tiny.pt"
            ckpt.write_bytes(b"p74-model-weights")
            art = await reg.register_artifact(
                version_id=ver.id,
                source_path=ckpt,
                artifact_format=ArtifactFormat.PYTORCH_STATE_DICT,
            )
            await reg.record_validation_evidence(
                artifact=art,
                backend="pytorch",
                backend_version="2.15.0+cpu",
                device_type="cpu",
                device_hardware_identity="cpu",
                precision="fp32",
                batch_size=1,
                input_signature="(-1,3,4,4):float32",
                validation_policy_version="combined_v1",
                numerical_metrics={"source": "p74_test"},
                validation_status=ValidationOutcome.VALIDATED_PASS,
            )
            await reg.transition_version_status(version_id=ver.id, target=VersionStatus.VALIDATING)
            await reg.transition_version_status(version_id=ver.id, target=VersionStatus.READY)
            model_id, version_id, art_id, art_sha = model.id, ver.id, art.id, art.sha256_digest

            repo = DeploymentRepository(session)
            await repo.create_deployment(
                deployment_id=dep_id,
                model_id=model.id,
                model_version_id=ver.id,
                artifact_id=art.id,
                artifact_sha256=art.sha256_digest,
                backend="pytorch",
                backend_version="2.15.0+cpu",
                device_type="cpu",
                device_identity="cpu",
                precision="fp32",
                validated_batch_sizes=[1],
                validation_policy_version="combined_v1",
                max_batch_size=1,
                deployment_config={"max_retries": 3},
                runtime_instance_key=f"{model.normalized_name}:1.0.0#{dep_id}",
                desired_state=DeploymentState.ACTIVE,
                created_by_user_id=admin.id,
                created_by_actor=f"user:{admin.id}",
            )
            for st in (
                DeploymentState.VALIDATING,
                DeploymentState.LOADING,
                DeploymentState.WARMING,
                DeploymentState.READY,
            ):
                await repo.transition_state(
                    dep_id, new_observed_state=st, event_type=f"dep.{st.value}"
                )
            await repo.atomic_activate_route(
                model_id=model.id, new_deployment_id=dep_id, actor="seed", reason="seed"
            )

        assert model_id is not None and version_id is not None and art_id is not None
        fake_rt = _BarrierFakeRuntime()
        gw = InferenceGatewayService(fake_rt)  # type: ignore[arg-type]
        from backend.services.inference import LoadedModelProvenance
        from engine.runtime.precision import ArtifactBatchValidationSnapshot

        snap = ArtifactBatchValidationSnapshot(
            model_id=mname,
            model_version="1.0.0",
            artifact_id=str(art_id),
            artifact_sha256=art_sha,
            backend="pytorch",
            backend_version="2.15.0+cpu",
            device_type="cpu",
            device_hardware_identity="cpu",
            precision="fp32",
            input_signature="(-1,3,4,4):float32",
            policy_version="combined_v1",
            passed_batch_sizes=frozenset({1}),
        )
        gw.register_loaded_provenance(
            LoadedModelProvenance(
                model_id=model_id,
                normalized_name=mname,
                version_id=version_id,
                version="1.0.0",
                artifact_id=art_id,
                artifact_sha256=art_sha,
                device="cpu",
                precision="fp32",
                validation_snapshot=snap,
                deployment_id=dep_id,
                instance_id=str(dep_id),
                backend="pytorch",
                device_hardware_identity="cpu",
            )
        )
        settings = Settings(
            environment=AppEnvironment.TESTING,
            database_url=db_url,
            redis_url=redis_url,
            jwt_secret="p74-test-secret-key-at-least-32-chars!!",
            artifact_store_root=str(store_root),
            inference_enabled=False,
            deployment_manager_enabled=True,
            deployment_reconcile_on_startup=False,
            rate_limit_login_per_min=100,
            rate_limit_api_per_min=1000,
            rate_limit_inference_per_min=1000,
        )
        app = create_app(settings=settings, inference_gateway=gw)
        async with app.router.lifespan_context(app):
            await app.state.deployment_router.register_ready(
                deployment_id=dep_id,
                model_id=model_id,
                version="1.0.0",
                runtime_instance_id=str(dep_id),
                accepting=True,
                activation_generation=1,
            )
            await app.state.deployment_router.swap_active_route(
                model_id=model_id,
                new_deployment_id=dep_id,
                activation_generation=1,
            )

            orig_eng = app.state.db_engine
            orig_sf = app.state.db_session_factory
            orig_diag = app.state.db_pool_diagnostics
            # 1) Deliberately constrained pool: size=1, overflow=0.
            #    With the old bug, even c=1 deadlocked (auth held conn #1, admission needed #2).
            tiny_eng = create_engine_from_settings(
                DatabaseSettings(
                    database_url=db_url,
                    db_pool_size=1,
                    db_max_overflow=0,
                    db_pool_timeout_s=0.25,
                )
            )
            tiny_sf = create_session_factory(tiny_eng)
            tiny_diag = get_pool_diagnostics(tiny_eng)
            assert tiny_diag is not None
            app.state.db_engine = tiny_eng
            app.state.db_session_factory = tiny_sf
            app.state.db_pool_diagnostics = tiny_diag
            try:
                raw_input = struct.pack("<48f", *[0.1] * 48)
                json_body = {"shape": [1, 3, 4, 4], "dtype": "float32", "data": [0.1] * 48}
                bin_headers = {
                    "Content-Type": "application/octet-stream",
                    "Accept": "application/octet-stream",
                    "X-Tensor-Shape": "1,3,4,4",
                    "X-Tensor-DType": "float32",
                    "X-Tensor-Byte-Order": "little",
                }
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                    al = await client.post(
                        "/api/v1/auth/login", json={"email": admin_email, "password": pw}
                    )
                    assert al.status_code == 200
                    admin_jwt = al.json()["access_token"]
                    vl = await client.post(
                        "/api/v1/auth/login", json={"email": viewer_email, "password": pw}
                    )
                    assert vl.status_code == 200
                    viewer_jwt = vl.json()["access_token"]

                    ck = await client.post(
                        "/api/v1/api-keys",
                        headers={"Authorization": f"Bearer {admin_jwt}"},
                        json={"name": "p74-key", "scopes": ["models:read", "inference:execute"]},
                    )
                    assert ck.status_code == 201
                    api_key_secret = ck.json()["secret_key"]
                    api_key_id = UUID(ck.json()["id"])

                    tiny_diag.reset()
                    # Single-connection JWT + API-key across JSON & binary must ALL succeed!
                    r_jwt_json = await client.post(
                        f"/api/v1/inference/{model_id}",
                        headers={"Authorization": f"Bearer {admin_jwt}"},
                        json=json_body,
                    )
                    r_jwt_bin = await client.post(
                        f"/api/v1/inference/{model_id}/binary",
                        headers={"Authorization": f"Bearer {admin_jwt}", **bin_headers},
                        content=raw_input,
                    )
                    r_key_json = await client.post(
                        f"/api/v1/inference/{model_id}",
                        headers={"X-API-Key": api_key_secret},
                        json=json_body,
                    )
                    r_key_bin = await client.post(
                        f"/api/v1/inference/{model_id}/binary",
                        headers={"X-API-Key": api_key_secret, **bin_headers},
                        content=raw_input,
                    )
                    assert [
                        r.status_code for r in (r_jwt_json, r_jwt_bin, r_key_json, r_key_bin)
                    ] == [
                        200,
                        200,
                        200,
                        200,
                    ]
                    snap_1 = tiny_diag.snapshot()
                    assert snap_1["peak_checked_out"] <= 1
                    assert snap_1["total_timeouts"] == 0
                    assert snap_1["active_checked_out"] == 0
                    assert snap_1["active_sessions"] == 0
                    assert snap_1["total_checkouts"] == snap_1["total_checkins"]

                    # Verify blocked GPU execution holds ZERO DB connections!
                    entered_gpu = threading.Event()
                    release_gpu = threading.Event()
                    fake_rt._entered = entered_gpu
                    fake_rt._release = release_gpu
                    tiny_diag.reset()
                    t_bin = asyncio.create_task(
                        client.post(
                            f"/api/v1/inference/{model_id}/binary",
                            headers={"Authorization": f"Bearer {admin_jwt}", **bin_headers},
                            content=raw_input,
                        )
                    )
                    await asyncio.to_thread(entered_gpu.wait, 3.0)
                    assert entered_gpu.is_set()
                    during_gpu = tiny_diag.snapshot()
                    assert during_gpu["active_checked_out"] == 0
                    assert during_gpu["active_sessions"] == 0
                    release_gpu.set()
                    assert (await t_bin).status_code == 200
                    fake_rt._entered = None
                    fake_rt._release = None

                    # Verify mid-inference caller cancellation returns all DB connections.
                    cancel_entered = threading.Event()
                    cancel_release = threading.Event()
                    fake_rt._entered = cancel_entered
                    fake_rt._release = cancel_release
                    t_cancel = asyncio.create_task(
                        client.post(
                            f"/api/v1/inference/{model_id}/binary",
                            headers={"Authorization": f"Bearer {admin_jwt}", **bin_headers},
                            content=raw_input,
                        )
                    )
                    await asyncio.to_thread(cancel_entered.wait, 3.0)
                    t_cancel.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await t_cancel
                    cancel_release.set()
                    fake_rt._entered = None
                    fake_rt._release = None
                    after_cancel = tiny_diag.snapshot()
                    assert after_cancel["active_checked_out"] == 0
                    assert after_cancel["active_sessions"] == 0

                    # Verify timeout (504), cancellation, auth/RBAC/validation errors return conns.
                    fake_rt.infer_error = EngineError(EngineErrorCode.REQUEST_TIMEOUT, "timed out")
                    r_to = await client.post(
                        f"/api/v1/inference/{model_id}/binary",
                        headers={"Authorization": f"Bearer {admin_jwt}", **bin_headers},
                        content=raw_input,
                    )
                    assert r_to.status_code == 504
                    fake_rt.infer_error = None

                    r_unauth = await client.post(f"/api/v1/inference/{model_id}", json=json_body)
                    r_bad_scheme = await client.post(
                        f"/api/v1/inference/{model_id}",
                        headers={"Authorization": "Basic abc"},
                        json=json_body,
                    )
                    r_forb = await client.post(
                        f"/api/v1/inference/{model_id}",
                        headers={"Authorization": f"Bearer {viewer_jwt}"},
                        json=json_body,
                    )
                    r_415 = await client.post(
                        f"/api/v1/inference/{model_id}/binary",
                        headers={
                            "Authorization": f"Bearer {admin_jwt}",
                            "Content-Type": "text/plain",
                        },
                        content=raw_input,
                    )
                    bad_nan = struct.pack("<48f", float("nan"), *([0.1] * 47))
                    r_nan = await client.post(
                        f"/api/v1/inference/{model_id}/binary",
                        headers={"Authorization": f"Bearer {admin_jwt}", **bin_headers},
                        content=bad_nan,
                    )
                    r_404 = await client.post(
                        f"/api/v1/inference/{uuid4()}",
                        headers={"Authorization": f"Bearer {admin_jwt}"},
                        json=json_body,
                    )
                    assert (r_unauth.status_code, r_bad_scheme.status_code, r_forb.status_code) == (
                        401,
                        401,
                        403,
                    )
                    assert (r_415.status_code, r_nan.status_code, r_404.status_code) == (
                        415,
                        400,
                        404,
                    )

                    # Genuine pool exhaustion returns sanitized 503 and recovers cleanly!
                    tiny_diag.reset()
                    async with tiny_eng.connect() as held_conn:
                        r_503 = await client.post(
                            f"/api/v1/inference/{model_id}/binary",
                            headers={"Authorization": f"Bearer {admin_jwt}", **bin_headers},
                            content=raw_input,
                        )
                        assert r_503.status_code == 503
                        body_low = r_503.text.lower()
                        assert "queuepool" not in body_low
                        assert "postgresql" not in body_low
                        assert "timeout 0." not in body_low
                        assert tiny_diag.snapshot()["total_timeouts"] >= 1
                        assert held_conn is not None
                    r_rec = await client.post(
                        f"/api/v1/inference/{model_id}/binary",
                        headers={"Authorization": f"Bearer {admin_jwt}", **bin_headers},
                        content=raw_input,
                    )
                    assert r_rec.status_code == 200
                    after_503 = tiny_diag.snapshot()
                    assert after_503["active_checked_out"] == 0
                    assert after_503["active_sessions"] == 0

                    # Concurrent same API key (c=8 on default 5+10 pool) & c=16 mixed.
                    app.state.db_engine = orig_eng
                    app.state.db_session_factory = orig_sf
                    app.state.db_pool_diagnostics = orig_diag
                    orig_diag.reset()

                    same_key_res = await asyncio.gather(
                        *[
                            client.post(
                                f"/api/v1/inference/{model_id}/binary"
                                if i % 2 == 0
                                else f"/api/v1/inference/{model_id}",
                                headers={
                                    "X-API-Key": api_key_secret,
                                    **(bin_headers if i % 2 == 0 else {}),
                                },
                                content=raw_input if i % 2 == 0 else None,
                                json=None if i % 2 == 0 else json_body,
                            )
                            for i in range(8)
                        ]
                    )
                    assert all(r.status_code == 200 for r in same_key_res)

                    mixed_res = await asyncio.gather(
                        *[
                            client.post(
                                f"/api/v1/inference/{model_id}/binary"
                                if i % 2 == 0
                                else f"/api/v1/inference/{model_id}",
                                headers={
                                    "Authorization": f"Bearer {admin_jwt}",
                                    **(bin_headers if i % 2 == 0 else {}),
                                },
                                content=raw_input if i % 2 == 0 else None,
                                json=None if i % 2 == 0 else json_body,
                            )
                            for i in range(32)
                        ]
                    )
                    assert all(r.status_code == 200 for r in mixed_res)
                    final_snap = orig_diag.snapshot()
                    assert final_snap["total_timeouts"] == 0
                    assert final_snap["active_checked_out"] == 0
                    assert final_snap["active_sessions"] == 0
                    assert final_snap["total_checkouts"] == final_snap["total_checkins"]

                    async with session_scope(orig_sf) as session:
                        krow = await session.get(ApiKeyORM, api_key_id)
                        assert krow is not None and krow.last_used_at is not None
            finally:
                app.state.db_engine = orig_eng
                app.state.db_session_factory = orig_sf
                app.state.db_pool_diagnostics = orig_diag
                await tiny_eng.dispose()
    finally:
        user_ids = [u for u in (admin_id, viewer_id) if u is not None]
        await _cleanup_users_and_model(setup_sf, model_id, user_ids, [admin_email, viewer_email])
        await setup_eng.dispose()
