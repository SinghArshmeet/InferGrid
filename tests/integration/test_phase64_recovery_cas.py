"""Deterministic barrier tests for reconciliation recovery-path CAS guards."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable
from pathlib import Path
from threading import Event as ThreadEvent
from unittest.mock import patch
from uuid import UUID, uuid4

import pytest
from backend.database.configuration import DatabaseSettings
from backend.database.models.deployments import DeploymentORM
from backend.database.repositories.deployment_repo import DeploymentRepository
from backend.database.repositories.registry_repo import SqlAlchemyRegistryRepository
from backend.database.session import (
    create_engine_from_settings,
    create_session_factory,
    session_scope,
)
from backend.deployments.contracts import DeploymentState
from backend.deployments.controller import DeploymentController
from backend.deployments.exceptions import DeploymentError, DeploymentErrorCode
from backend.deployments.reconciliation import DeploymentReconciler
from backend.deployments.routing import DeploymentRouter
from backend.registry.contracts import (
    ValidationOutcome,
    VersionStatus,
)
from backend.registry.service import ModelRegistryService
from backend.services.inference import InferenceGatewayService
from backend.storage.local import LocalArtifactStore
from engine.contracts.configuration import ModelIdentity, ModelSpec
from engine.contracts.metadata import HardwareCapabilities, ModelLifecycleState, ModelStatus
from sqlalchemy import text, update

_RUN_PG = os.getenv("INFERGRID_RUN_POSTGRES_TESTS") == "1"

pytestmark = [
    pytest.mark.integration,
    pytest.mark.postgres,
    pytest.mark.skipif(not _RUN_PG, reason="Requires live PostgreSQL 16."),
]


class _StubRuntime:
    """Minimal runtime stub tracking loaded keys, loads, unloads, and optional load hook."""

    def __init__(self, initial: set[str] | None = None) -> None:
        self.loaded: set[str] = set(initial or set())
        self.load_calls: list[str] = []
        self.unloaded: list[str] = []
        self.on_load: Callable[[], None] | None = None

    def loaded_keys(self) -> list[str]:
        return list(self.loaded)

    def is_loaded(self, ident: ModelIdentity) -> bool:
        return ident.key in self.loaded

    def get_in_flight_count(self, ident: ModelIdentity) -> int:
        return 0

    def get_hardware_capabilities(
        self,
        *,
        device_index: int = 0,
        probe_cuda: bool = False,
        backend: str = "pytorch",
        timeout_s: float = 10.0,
    ) -> HardwareCapabilities:
        return HardwareCapabilities(
            backend_version="2.15.0",
            cuda_available=False,
            device_hardware_identity="cpu",
            cpu_total_mib=8192.0,
            cpu_available_mib=4096.0,
        )

    def load_model(self, spec: ModelSpec, *, warmup: bool = True) -> ModelStatus:
        key = spec.identity.key
        self.load_calls.append(key)
        if self.on_load is not None:
            self.on_load()
        self.loaded.add(key)
        return ModelStatus(
            identity=spec.identity,
            state=ModelLifecycleState.READY,
            backend=spec.backend_config.backend.value,
            device=spec.backend_config.device.value,
            precision="fp32",
            load_duration_ms=1.0,
            warmup_duration_ms=0.5,
        )

    def unload_model(self, ident: ModelIdentity) -> bool:
        self.unloaded.append(ident.key)
        if ident.key in self.loaded:
            self.loaded.remove(ident.key)
            return True
        return False


async def _seed_model_and_artifact(
    sf: object,
    store: LocalArtifactStore,
    tmp_path: Path,
    suffix: str,
    *,
    with_validation: bool = False,
) -> tuple[UUID, str, UUID, UUID, str]:
    async with session_scope(sf) as session:  # type: ignore[arg-type]
        reg = ModelRegistryService(SqlAlchemyRegistryRepository(session), store)
        model = await reg.register_model(
            name=f"p64-cas-{suffix}",
            description="Recovery CAS regression model",
            task_type="classification",
            architecture="tiny_conv",
        )
        ver = await reg.create_version(
            model_id=model.id,
            version="1.0.0",
            framework="pytorch",
            input_schema={"name": "input", "shape": [1, 3, 8, 8], "dtype": "float32"},
            output_schema={"name": "logits", "shape": [1, 10], "dtype": "float32"},
        )
        p = tmp_path / f"w-{suffix}.pt"
        p.write_bytes(b"weights")
        art = await reg.register_artifact(version_id=ver.id, source_path=p)
        if with_validation:
            await reg.record_validation_evidence(
                artifact=art,
                backend="pytorch",
                backend_version="2.15.0",
                device_type="cpu",
                device_hardware_identity="cpu",
                precision="fp32",
                batch_size=1,
                input_signature="(1,3,8,8):float32",
                validation_policy_version="combined_v1",
                numerical_metrics={"max_abs_err": 0.0},
                validation_status=ValidationOutcome.VALIDATED_PASS,
            )
            await reg.transition_version_status(version_id=ver.id, target=VersionStatus.VALIDATING)
            await reg.transition_version_status(version_id=ver.id, target=VersionStatus.READY)
        return model.id, model.normalized_name, ver.id, art.id, art.sha256_digest


async def _cleanup(
    eng: object, model_id: UUID | None, ver_id: UUID | None, art_id: UUID | None
) -> None:
    async with eng.begin() as conn:  # type: ignore[attr-defined]
        if model_id is not None:
            await conn.execute(
                text("DELETE FROM model_routing WHERE model_id = :mid"), {"mid": model_id}
            )
            await conn.execute(
                text("DELETE FROM deployments WHERE model_id = :mid"), {"mid": model_id}
            )
        if art_id is not None:
            await conn.execute(
                text("DELETE FROM validation_records WHERE artifact_id = :aid"), {"aid": art_id}
            )
        if ver_id is not None:
            await conn.execute(
                text("DELETE FROM model_artifacts WHERE model_version_id = :vid"), {"vid": ver_id}
            )
        if model_id is not None:
            await conn.execute(
                text("DELETE FROM model_versions WHERE model_id = :mid"), {"mid": model_id}
            )
            await conn.execute(text("DELETE FROM models WHERE id = :mid"), {"mid": model_id})


async def _create_deployment_row(
    sf: object,
    *,
    dep_id: UUID,
    model_id: UUID,
    model_name: str,
    ver_id: UUID,
    art_id: UUID,
    sha256: str,
    desired_state: DeploymentState,
    observed_state: DeploymentState | None = None,
    retry_count: int = 0,
    max_retries: int = 3,
    activate_route: bool = False,
) -> str:
    runtime_key = f"{model_name}:1.0.0#{dep_id}"
    async with session_scope(sf) as session:  # type: ignore[arg-type]
        repo = DeploymentRepository(session)
        await repo.create_deployment(
            deployment_id=dep_id,
            model_id=model_id,
            model_version_id=ver_id,
            artifact_id=art_id,
            artifact_sha256=sha256,
            backend="pytorch",
            backend_version="2.15.0",
            device_type="cpu",
            device_identity="cpu",
            precision="fp32",
            validated_batch_sizes=[1],
            validation_policy_version="combined_v1",
            max_batch_size=1,
            deployment_config={"max_retries": max_retries},
            runtime_instance_key=runtime_key,
            desired_state=desired_state,
            created_by_user_id=None,
            created_by_actor="test",
        )
        if observed_state in {
            DeploymentState.READY,
            DeploymentState.ACTIVE,
            DeploymentState.DEGRADED,
        }:
            for st in (
                DeploymentState.VALIDATING,
                DeploymentState.LOADING,
                DeploymentState.WARMING,
                DeploymentState.READY,
            ):
                await repo.transition_state(
                    dep_id, new_observed_state=st, event_type=f"deployment.{st.value}"
                )
            if observed_state is DeploymentState.DEGRADED:
                await repo.transition_state(
                    dep_id,
                    new_observed_state=DeploymentState.DEGRADED,
                    event_type="deployment.degraded",
                )
        elif observed_state is DeploymentState.FAILED:
            await repo.transition_state(
                dep_id,
                new_observed_state=DeploymentState.FAILED,
                event_type="deployment.failed",
            )
        if retry_count > 0:
            await session.execute(
                update(DeploymentORM)
                .where(DeploymentORM.id == dep_id)
                .values(retry_count=retry_count)
            )
        if activate_route:
            await repo.atomic_activate_route(
                model_id=model_id,
                new_deployment_id=dep_id,
                actor="test",
                reason="seed",
            )
    return runtime_key


async def test_recovery_aborts_when_v1_stopped_after_inventory_read(tmp_path: Path) -> None:
    """Scenario 1: V1 read as ACTIVE, paused, stopped explicitly, resumed -> stays STOPPED."""
    eng = create_engine_from_settings(DatabaseSettings())
    sf = create_session_factory(eng)
    store = LocalArtifactStore(tmp_path / "store")
    mid = vid = aid = None
    try:
        mid, mname, vid, aid, sha = await _seed_model_and_artifact(
            sf, store, tmp_path, uuid4().hex[:8]
        )
        v1 = uuid4()
        await _create_deployment_row(
            sf,
            dep_id=v1,
            model_id=mid,
            model_name=mname,
            ver_id=vid,
            art_id=aid,
            sha256=sha,
            desired_state=DeploymentState.ACTIVE,
            observed_state=DeploymentState.DEGRADED,
            activate_route=False,
        )
        rt = _StubRuntime()
        router = DeploymentRouter()
        ctrl = DeploymentController(
            session_factory=sf,
            store=store,
            gateway=InferenceGatewayService(rt),  # type: ignore[arg-type]
            router=router,
        )
        reconciler = DeploymentReconciler(session_factory=sf, controller=ctrl)

        inventory_done = asyncio.Event()
        resume = asyncio.Event()
        orig_list = DeploymentRepository.list_all_desired_deployments

        async def _paused_list(self_repo: DeploymentRepository, **kw: object) -> object:
            res = await orig_list(self_repo, **kw)  # type: ignore[arg-type]
            inventory_done.set()
            await resume.wait()
            return res

        with patch.object(DeploymentRepository, "list_all_desired_deployments", _paused_list):
            rec_task = asyncio.create_task(reconciler.reconcile(actor="r", startup=False))
            await asyncio.wait_for(inventory_done.wait(), timeout=3.0)
            stop_res = await ctrl.stop_deployment(deployment_id=v1, actor="op")
            assert stop_res["state"] == DeploymentState.STOPPED.value
            resume.set()
            rec = await asyncio.wait_for(rec_task, timeout=3.0)

        assert rec["recovered"] == 0
        assert rec["skipped_stale_snapshot"] >= 1
        assert rt.load_calls == []
        assert await router.get_active_deployment_id(mid) is None
        async with session_scope(sf) as session:
            row = await DeploymentRepository(session).get_deployment(v1)
        assert row is not None
        assert row.desired_state is DeploymentState.STOPPED
        assert row.observed_state is DeploymentState.STOPPED
    finally:
        await _cleanup(eng, mid, vid, aid)
        await eng.dispose()


async def test_recovery_aborts_when_stopped_during_retry_backoff(tmp_path: Path) -> None:
    """Scenario 2: operator stops V1 while reconciler sleeps in retry backoff -> stays STOPPED."""
    eng = create_engine_from_settings(DatabaseSettings())
    sf = create_session_factory(eng)
    store = LocalArtifactStore(tmp_path / "store")
    mid = vid = aid = None
    try:
        mid, mname, vid, aid, sha = await _seed_model_and_artifact(
            sf, store, tmp_path, uuid4().hex[:8]
        )
        v1 = uuid4()
        await _create_deployment_row(
            sf,
            dep_id=v1,
            model_id=mid,
            model_name=mname,
            ver_id=vid,
            art_id=aid,
            sha256=sha,
            desired_state=DeploymentState.ACTIVE,
            observed_state=DeploymentState.FAILED,
            retry_count=1,
            max_retries=3,
        )
        rt = _StubRuntime()
        router = DeploymentRouter()
        ctrl = DeploymentController(
            session_factory=sf,
            store=store,
            gateway=InferenceGatewayService(rt),  # type: ignore[arg-type]
            router=router,
        )
        reconciler = DeploymentReconciler(session_factory=sf, controller=ctrl, base_backoff_s=1.0)

        in_backoff = asyncio.Event()
        resume = asyncio.Event()
        orig_sleep = asyncio.sleep

        async def _paused_sleep(delay: float) -> None:
            if delay >= 0.5:
                in_backoff.set()
                await resume.wait()
                return
            await orig_sleep(delay)

        with patch("backend.deployments.reconciliation.asyncio.sleep", _paused_sleep):
            rec_task = asyncio.create_task(reconciler.reconcile(actor="r", startup=False))
            await asyncio.wait_for(in_backoff.wait(), timeout=3.0)
            await ctrl.stop_deployment(deployment_id=v1, actor="op")
            resume.set()
            rec = await asyncio.wait_for(rec_task, timeout=3.0)

        assert rec["recovered"] == 0
        assert rec["skipped_stale_snapshot"] >= 1
        assert rt.load_calls == []
        async with session_scope(sf) as session:
            row = await DeploymentRepository(session).get_deployment(v1)
        assert row is not None
        assert row.desired_state is DeploymentState.STOPPED
        assert row.observed_state is DeploymentState.STOPPED
    finally:
        await _cleanup(eng, mid, vid, aid)
        await eng.dispose()


async def test_recovery_aborts_when_replaced_by_newer_active_deployment(tmp_path: Path) -> None:
    """Scenario 3: V1 read as ACTIVE, paused, V2 replaces V1 in routing -> V2 remains active."""
    eng = create_engine_from_settings(DatabaseSettings())
    sf = create_session_factory(eng)
    store = LocalArtifactStore(tmp_path / "store")
    mid = vid = aid = None
    try:
        mid, mname, vid, aid, sha = await _seed_model_and_artifact(
            sf, store, tmp_path, uuid4().hex[:8]
        )
        v1 = uuid4()
        v2 = uuid4()
        await _create_deployment_row(
            sf,
            dep_id=v1,
            model_id=mid,
            model_name=mname,
            ver_id=vid,
            art_id=aid,
            sha256=sha,
            desired_state=DeploymentState.ACTIVE,
            observed_state=DeploymentState.DEGRADED,
        )
        v2_key = await _create_deployment_row(
            sf,
            dep_id=v2,
            model_id=mid,
            model_name=mname,
            ver_id=vid,
            art_id=aid,
            sha256=sha,
            desired_state=DeploymentState.ACTIVE,
            observed_state=DeploymentState.READY,
        )
        rt = _StubRuntime({v2_key})
        router = DeploymentRouter()
        await router.register_ready(
            deployment_id=v2,
            model_id=mid,
            version="1.0.0",
            runtime_instance_id=str(v2),
        )
        ctrl = DeploymentController(
            session_factory=sf,
            store=store,
            gateway=InferenceGatewayService(rt),  # type: ignore[arg-type]
            router=router,
        )
        reconciler = DeploymentReconciler(session_factory=sf, controller=ctrl)

        inventory_done = asyncio.Event()
        resume = asyncio.Event()
        orig_list = DeploymentRepository.list_all_desired_deployments

        async def _paused_list(self_repo: DeploymentRepository, **kw: object) -> object:
            res = await orig_list(self_repo, **kw)  # type: ignore[arg-type]
            inventory_done.set()
            await resume.wait()
            return res

        with patch.object(DeploymentRepository, "list_all_desired_deployments", _paused_list):
            rec_task = asyncio.create_task(reconciler.reconcile(actor="r", startup=False))
            await asyncio.wait_for(inventory_done.wait(), timeout=3.0)
            await ctrl.activate_deployment(deployment_id=v2, actor="op", unload_previous=False)
            resume.set()
            rec = await asyncio.wait_for(rec_task, timeout=3.0)

        assert rec["recovered"] == 0
        assert rec["skipped_stale_snapshot"] >= 1
        assert rt.load_calls == []
        assert await router.get_active_deployment_id(mid) == v2
        async with session_scope(sf) as session:
            route = await DeploymentRepository(session).get_route(mid)
            v1_row = await DeploymentRepository(session).get_deployment(v1)
        assert route is not None and route.active_deployment_id == v2
        assert v1_row is not None and v1_row.observed_state is DeploymentState.DEGRADED
    finally:
        await _cleanup(eng, mid, vid, aid)
        await eng.dispose()


async def test_concurrent_recovery_and_explicit_stop(tmp_path: Path) -> None:
    """Scenario 4: concurrent reconcile and stop_deployment never leave V1 active."""
    eng = create_engine_from_settings(DatabaseSettings())
    sf = create_session_factory(eng)
    store = LocalArtifactStore(tmp_path / "store")
    mid = vid = aid = None
    try:
        mid, mname, vid, aid, sha = await _seed_model_and_artifact(
            sf, store, tmp_path, uuid4().hex[:8]
        )
        v1 = uuid4()
        await _create_deployment_row(
            sf,
            dep_id=v1,
            model_id=mid,
            model_name=mname,
            ver_id=vid,
            art_id=aid,
            sha256=sha,
            desired_state=DeploymentState.ACTIVE,
            observed_state=DeploymentState.DEGRADED,
        )
        rt = _StubRuntime()
        router = DeploymentRouter()
        ctrl = DeploymentController(
            session_factory=sf,
            store=store,
            gateway=InferenceGatewayService(rt),  # type: ignore[arg-type]
            router=router,
        )
        reconciler = DeploymentReconciler(session_factory=sf, controller=ctrl)

        rec_res, stop_res = await asyncio.gather(
            reconciler.reconcile(actor="r", startup=False),
            ctrl.stop_deployment(deployment_id=v1, actor="op"),
        )
        assert stop_res["state"] == DeploymentState.STOPPED.value
        assert rec_res["recovered"] == 0
        assert await router.get_active_deployment_id(mid) is None
        async with session_scope(sf) as session:
            row = await DeploymentRepository(session).get_deployment(v1)
            route = await DeploymentRepository(session).get_route(mid)
        assert row is not None
        assert row.desired_state is DeploymentState.STOPPED
        assert row.observed_state is DeploymentState.STOPPED
        assert route is None or route.active_deployment_id != v1
    finally:
        await _cleanup(eng, mid, vid, aid)
        await eng.dispose()


async def test_recovery_aborts_on_changed_desired_state_generation(tmp_path: Path) -> None:
    """Scenario 5: generation bumped after inventory read -> claim_for_recovery returns None."""
    eng = create_engine_from_settings(DatabaseSettings())
    sf = create_session_factory(eng)
    store = LocalArtifactStore(tmp_path / "store")
    mid = vid = aid = None
    try:
        mid, mname, vid, aid, sha = await _seed_model_and_artifact(
            sf, store, tmp_path, uuid4().hex[:8]
        )
        v1 = uuid4()
        await _create_deployment_row(
            sf,
            dep_id=v1,
            model_id=mid,
            model_name=mname,
            ver_id=vid,
            art_id=aid,
            sha256=sha,
            desired_state=DeploymentState.ACTIVE,
            observed_state=DeploymentState.DEGRADED,
        )
        rt = _StubRuntime()
        router = DeploymentRouter()
        ctrl = DeploymentController(
            session_factory=sf,
            store=store,
            gateway=InferenceGatewayService(rt),  # type: ignore[arg-type]
            router=router,
        )
        reconciler = DeploymentReconciler(session_factory=sf, controller=ctrl)

        inventory_done = asyncio.Event()
        resume = asyncio.Event()
        orig_list = DeploymentRepository.list_all_desired_deployments

        async def _paused_list(self_repo: DeploymentRepository, **kw: object) -> object:
            res = await orig_list(self_repo, **kw)  # type: ignore[arg-type]
            inventory_done.set()
            await resume.wait()
            return res

        with patch.object(DeploymentRepository, "list_all_desired_deployments", _paused_list):
            rec_task = asyncio.create_task(reconciler.reconcile(actor="r", startup=False))
            await asyncio.wait_for(inventory_done.wait(), timeout=3.0)
            async with session_scope(sf) as session:
                await session.execute(
                    update(DeploymentORM)
                    .where(DeploymentORM.id == v1)
                    .values(generation=DeploymentORM.generation + 1)
                )
            resume.set()
            rec = await asyncio.wait_for(rec_task, timeout=3.0)

        assert rec["recovered"] == 0
        assert rec["skipped_stale_snapshot"] >= 1
        assert rt.load_calls == []
        async with session_scope(sf) as session:
            row = await DeploymentRepository(session).get_deployment(v1)
        assert row is not None
        assert row.observed_state is DeploymentState.DEGRADED
        assert row.generation == 2
    finally:
        await _cleanup(eng, mid, vid, aid)
        await eng.dispose()


async def test_loaded_branch_skips_when_stopped_or_generation_changed(tmp_path: Path) -> None:
    """Loaded runtime branch re-checks DB desired state and generation before swapping route."""
    eng = create_engine_from_settings(DatabaseSettings())
    sf = create_session_factory(eng)
    store = LocalArtifactStore(tmp_path / "store")
    mid = vid = aid = None
    try:
        mid, mname, vid, aid, sha = await _seed_model_and_artifact(
            sf, store, tmp_path, uuid4().hex[:8]
        )
        v1 = uuid4()
        v1_key = await _create_deployment_row(
            sf,
            dep_id=v1,
            model_id=mid,
            model_name=mname,
            ver_id=vid,
            art_id=aid,
            sha256=sha,
            desired_state=DeploymentState.ACTIVE,
            observed_state=DeploymentState.READY,
        )
        rt = _StubRuntime({v1_key})
        router = DeploymentRouter()
        ctrl = DeploymentController(
            session_factory=sf,
            store=store,
            gateway=InferenceGatewayService(rt),  # type: ignore[arg-type]
            router=router,
        )
        reconciler = DeploymentReconciler(session_factory=sf, controller=ctrl)

        inventory_done = asyncio.Event()
        resume = asyncio.Event()
        orig_list = DeploymentRepository.list_all_desired_deployments

        async def _paused_list(self_repo: DeploymentRepository, **kw: object) -> object:
            res = await orig_list(self_repo, **kw)  # type: ignore[arg-type]
            inventory_done.set()
            await resume.wait()
            return res

        with patch.object(DeploymentRepository, "list_all_desired_deployments", _paused_list):
            rec_task = asyncio.create_task(reconciler.reconcile(actor="r", startup=False))
            await asyncio.wait_for(inventory_done.wait(), timeout=3.0)
            await ctrl.stop_deployment(deployment_id=v1, actor="op")
            resume.set()
            rec = await asyncio.wait_for(rec_task, timeout=3.0)

        assert rec["skipped_stale_snapshot"] >= 1
        assert await router.get_active_deployment_id(mid) is None
    finally:
        await _cleanup(eng, mid, vid, aid)
        await eng.dispose()


async def test_mid_load_stop_fails_cas_without_overwriting_stopped(tmp_path: Path) -> None:
    """Operator stops V1 mid-load -> execute_deploy raises ACTIVATION_CONFLICT, keeps STOPPED."""
    eng = create_engine_from_settings(DatabaseSettings())
    sf = create_session_factory(eng)
    store = LocalArtifactStore(tmp_path / "store")
    mid = vid = aid = None
    try:
        mid, mname, vid, aid, sha = await _seed_model_and_artifact(
            sf, store, tmp_path, uuid4().hex[:8], with_validation=True
        )
        v1 = uuid4()
        await _create_deployment_row(
            sf,
            dep_id=v1,
            model_id=mid,
            model_name=mname,
            ver_id=vid,
            art_id=aid,
            sha256=sha,
            desired_state=DeploymentState.ACTIVE,
            observed_state=DeploymentState.DEGRADED,
        )
        rt = _StubRuntime()
        router = DeploymentRouter()
        ctrl = DeploymentController(
            session_factory=sf,
            store=store,
            gateway=InferenceGatewayService(rt),  # type: ignore[arg-type]
            router=router,
        )

        # Claim recovery just like reconciler does.
        async with session_scope(sf) as session:
            claimed = await DeploymentRepository(session).claim_for_recovery(
                v1,
                expected_desired_state=DeploymentState.ACTIVE,
                expected_generation=1,
                actor="reconciler",
            )
        assert claimed is not None

        # Simulate operator stop right after claim, before execute_deploy Step 1.
        await ctrl.stop_deployment(deployment_id=v1, actor="op")

        with pytest.raises(DeploymentError) as exc_info:
            await ctrl.execute_deploy(
                deployment_id=v1,
                actor="reconciler",
                auto_activate=True,
                expected_desired_states=frozenset({DeploymentState.ACTIVE}),
                expected_deployment_generation=claimed.generation,
                reason="reconciliation",
            )
        assert exc_info.value.code is DeploymentErrorCode.ACTIVATION_CONFLICT
        async with session_scope(sf) as session:
            row = await DeploymentRepository(session).get_deployment(v1)
        assert row is not None
        assert row.desired_state is DeploymentState.STOPPED
        assert row.observed_state is DeploymentState.STOPPED
    finally:
        await _cleanup(eng, mid, vid, aid)
        await eng.dispose()


async def test_mid_load_stop_during_worker_load_keeps_stopped(tmp_path: Path) -> None:
    """Stop races with in-progress worker load -> Step 5 CAS aborts, unloads, keeps STOPPED."""
    eng = create_engine_from_settings(DatabaseSettings())
    sf = create_session_factory(eng)
    store = LocalArtifactStore(tmp_path / "store")
    mid = vid = aid = None
    try:
        mid, mname, vid, aid, sha = await _seed_model_and_artifact(
            sf, store, tmp_path, uuid4().hex[:8], with_validation=True
        )
        v1 = uuid4()
        v1_key = await _create_deployment_row(
            sf,
            dep_id=v1,
            model_id=mid,
            model_name=mname,
            ver_id=vid,
            art_id=aid,
            sha256=sha,
            desired_state=DeploymentState.ACTIVE,
            observed_state=DeploymentState.DEGRADED,
        )
        rt = _StubRuntime()
        entered_load = ThreadEvent()
        release_load = ThreadEvent()

        def _blocked_load() -> None:
            entered_load.set()
            release_load.wait(timeout=5.0)

        rt.on_load = _blocked_load
        router = DeploymentRouter()
        ctrl = DeploymentController(
            session_factory=sf,
            store=store,
            gateway=InferenceGatewayService(rt),  # type: ignore[arg-type]
            router=router,
        )
        reconciler = DeploymentReconciler(session_factory=sf, controller=ctrl)

        rec_task = asyncio.create_task(reconciler.reconcile(actor="r", startup=False))
        # Wait until load_model is actively executing inside the worker thread.
        await asyncio.to_thread(entered_load.wait, 3.0)
        assert entered_load.is_set()

        # Issue operator stop while load_model holds runtime_ownership_lock; release load
        # shortly after stop_task is queued on the lock.
        stop_task = asyncio.create_task(ctrl.stop_deployment(deployment_id=v1, actor="op"))
        await asyncio.sleep(0.05)
        release_load.set()

        rec, stop_res = await asyncio.wait_for(asyncio.gather(rec_task, stop_task), timeout=5.0)
        assert stop_res["state"] == DeploymentState.STOPPED.value
        # Either stop won the Step 5/6 CAS (recovered==0, skipped_stale_snapshot>=1),
        # or recovery's warm DB connection committed first and stop immediately drained
        # and unloaded it. In ALL interleavings, V1 must end STOPPED and unrouted.
        if rec["recovered"] == 0:
            assert rec["skipped_stale_snapshot"] >= 1
        else:
            assert rec["recovered"] == 1
        assert v1_key not in rt.loaded
        assert await router.get_active_deployment_id(mid) is None
        async with session_scope(sf) as session:
            row = await DeploymentRepository(session).get_deployment(v1)
            route = await DeploymentRepository(session).get_route(mid)
        assert row is not None
        assert row.desired_state is DeploymentState.STOPPED
        assert row.observed_state is DeploymentState.STOPPED
        assert route is None or route.active_deployment_id != v1
    finally:
        await _cleanup(eng, mid, vid, aid)
        await eng.dispose()
