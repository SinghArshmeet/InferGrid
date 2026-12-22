"""Deterministic barrier tests for reconciliation stale-cleanup race synchronization."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from unittest.mock import patch
from uuid import UUID, uuid4

import pytest
from backend.database.configuration import DatabaseSettings
from backend.database.repositories.deployment_repo import DeploymentRepository
from backend.database.repositories.registry_repo import SqlAlchemyRegistryRepository
from backend.database.session import (
    create_engine_from_settings,
    create_session_factory,
    session_scope,
)
from backend.deployments.contracts import DeploymentState
from backend.deployments.controller import DeploymentController
from backend.deployments.reconciliation import DeploymentReconciler
from backend.deployments.routing import DeploymentRouter
from backend.registry.service import ModelRegistryService
from backend.services.inference import InferenceGatewayService
from backend.storage.local import LocalArtifactStore
from engine.contracts.configuration import ModelIdentity
from sqlalchemy import text

_RUN_PG = os.getenv("INFERGRID_RUN_POSTGRES_TESTS") == "1"

pytestmark = [
    pytest.mark.integration,
    pytest.mark.postgres,
    pytest.mark.skipif(not _RUN_PG, reason="Requires live PostgreSQL 16."),
]


class _StubRuntime:
    """Lightweight runtime tracking loaded keys, unloads, and optional in-flight counts."""

    def __init__(self, initial: set[str] | None = None) -> None:
        self.loaded: set[str] = set(initial or set())
        self.unloaded: list[str] = []
        self.in_flight: dict[str, int] = {}

    def loaded_keys(self) -> list[str]:
        return list(self.loaded)

    def is_loaded(self, ident: ModelIdentity) -> bool:
        return ident.key in self.loaded

    def get_in_flight_count(self, ident: ModelIdentity) -> int:
        return self.in_flight.get(ident.key, 0)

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
) -> tuple[UUID, str, UUID, UUID, str]:
    async with session_scope(sf) as session:  # type: ignore[arg-type]
        reg = ModelRegistryService(SqlAlchemyRegistryRepository(session), store)
        model = await reg.register_model(
            name=f"p63-race-{suffix}",
            description="Stale cleanup race regression model",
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
    observed_ready: bool = False,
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
            deployment_config={"max_retries": 0},
            runtime_instance_key=runtime_key,
            desired_state=desired_state,
            created_by_user_id=None,
            created_by_actor="test",
        )
        if observed_ready:
            for st in (
                DeploymentState.VALIDATING,
                DeploymentState.LOADING,
                DeploymentState.WARMING,
                DeploymentState.READY,
            ):
                await repo.transition_state(
                    dep_id, new_observed_state=st, event_type=f"deployment.{st.value}"
                )
    return runtime_key


async def test_deployment_starts_after_inventory_retrieval(tmp_path: Path) -> None:
    """Barrier 1: deployment begins & loads AFTER desired inventory read -> NOT unloaded."""
    db_url = DatabaseSettings().database_url
    eng = create_engine_from_settings(DatabaseSettings(database_url=db_url))
    sf = create_session_factory(eng)
    store = LocalArtifactStore(tmp_path / "store")
    mid = vid = aid = None
    try:
        mid, mname, vid, aid, _sha = await _seed_model_and_artifact(
            sf, store, tmp_path, uuid4().hex[:8]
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
        release_reconcile = asyncio.Event()
        orig_list = DeploymentRepository.list_all_desired_deployments

        async def _paused_list(self_repo: DeploymentRepository, **kw: object) -> object:
            res = await orig_list(self_repo, **kw)  # type: ignore[arg-type]
            inventory_done.set()
            await release_reconcile.wait()
            return res

        new_dep_id = uuid4()
        new_key = f"{mname}:1.0.0#{new_dep_id}"

        with patch.object(DeploymentRepository, "list_all_desired_deployments", _paused_list):
            rec_task = asyncio.create_task(reconciler.reconcile(actor="r", startup=False))
            await asyncio.wait_for(inventory_done.wait(), timeout=3.0)

            # New deployment starts & loads AFTER inventory snapshot was taken!
            ctrl._begin_direct_ownership(new_dep_id)
            rt.loaded.add(new_key)
            release_reconcile.set()
            rec = await asyncio.wait_for(rec_task, timeout=3.0)
            ctrl._end_direct_ownership(new_dep_id)

        assert new_key in rt.loaded
        assert new_key not in rt.unloaded
        assert rec["stale_instances_removed"] == 0
        assert rec["stale_skipped_live"] >= 1
    finally:
        await _cleanup(eng, mid, vid, aid)
        await eng.dispose()


async def test_deployment_becomes_active_before_stale_cleanup(tmp_path: Path) -> None:
    """Barrier 2: new deployment activates & exits task set before stale cleanup -> NOT unloaded."""
    db_url = DatabaseSettings().database_url
    eng = create_engine_from_settings(DatabaseSettings(database_url=db_url))
    sf = create_session_factory(eng)
    store = LocalArtifactStore(tmp_path / "store")
    mid = vid = aid = None
    try:
        mid, mname, vid, aid, sha = await _seed_model_and_artifact(
            sf, store, tmp_path, uuid4().hex[:8]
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
        release_reconcile = asyncio.Event()
        orig_list = DeploymentRepository.list_all_desired_deployments

        async def _paused_list(self_repo: DeploymentRepository, **kw: object) -> object:
            res = await orig_list(self_repo, **kw)  # type: ignore[arg-type]
            inventory_done.set()
            await release_reconcile.wait()
            return res

        new_dep_id = uuid4()
        with patch.object(DeploymentRepository, "list_all_desired_deployments", _paused_list):
            rec_task = asyncio.create_task(reconciler.reconcile(actor="r", startup=False))
            await asyncio.wait_for(inventory_done.wait(), timeout=3.0)

            # Deployment created, loaded, activated, AND completed (not in active_deployment_ids!).
            new_key = await _create_deployment_row(
                sf,
                dep_id=new_dep_id,
                model_id=mid,
                model_name=mname,
                ver_id=vid,
                art_id=aid,
                sha256=sha,
                desired_state=DeploymentState.ACTIVE,
                observed_ready=True,
            )
            rt.loaded.add(new_key)
            await router.register_ready(
                deployment_id=new_dep_id,
                model_id=mid,
                version="1.0.0",
                runtime_instance_id=str(new_dep_id),
            )
            await ctrl.activate_deployment(
                deployment_id=new_dep_id, actor="op", unload_previous=False
            )
            assert new_dep_id not in ctrl.active_deployment_ids

            release_reconcile.set()
            rec = await asyncio.wait_for(rec_task, timeout=3.0)

        assert new_key in rt.loaded
        assert new_key not in rt.unloaded
        assert rec["stale_instances_removed"] == 0
        assert rec["stale_skipped_live"] >= 1
    finally:
        await _cleanup(eng, mid, vid, aid)
        await eng.dispose()


async def test_activation_overlaps_reconciliation(tmp_path: Path) -> None:
    """Barrier 3: activate_deployment overlaps reconcile -> serialized by ownership lock."""
    db_url = DatabaseSettings().database_url
    eng = create_engine_from_settings(DatabaseSettings(database_url=db_url))
    sf = create_session_factory(eng)
    store = LocalArtifactStore(tmp_path / "store")
    mid = vid = aid = None
    try:
        mid, mname, vid, aid, sha = await _seed_model_and_artifact(
            sf, store, tmp_path, uuid4().hex[:8]
        )
        dep_id = uuid4()
        key = await _create_deployment_row(
            sf,
            dep_id=dep_id,
            model_id=mid,
            model_name=mname,
            ver_id=vid,
            art_id=aid,
            sha256=sha,
            desired_state=DeploymentState.ACTIVE,
            observed_ready=True,
        )
        rt = _StubRuntime({key})
        router = DeploymentRouter()
        await router.register_ready(
            deployment_id=dep_id,
            model_id=mid,
            version="1.0.0",
            runtime_instance_id=str(dep_id),
        )
        ctrl = DeploymentController(
            session_factory=sf,
            store=store,
            gateway=InferenceGatewayService(rt),  # type: ignore[arg-type]
            router=router,
        )
        reconciler = DeploymentReconciler(session_factory=sf, controller=ctrl)

        act_res, rec_res = await asyncio.gather(
            ctrl.activate_deployment(deployment_id=dep_id, actor="op", unload_previous=False),
            reconciler.reconcile(actor="r", startup=False),
        )
        assert act_res["state"] == DeploymentState.ACTIVE.value
        assert key in rt.loaded
        assert key not in rt.unloaded
        assert rec_res["stale_instances_removed"] == 0
        assert await router.get_active_deployment_id(mid) == dep_id
    finally:
        await _cleanup(eng, mid, vid, aid)
        await eng.dispose()


async def test_genuine_stale_instance_is_still_cleaned_up(tmp_path: Path) -> None:
    """Barrier 4: stopped, unowned, zero-exec instance IS verified-unloaded cleanly."""
    db_url = DatabaseSettings().database_url
    eng = create_engine_from_settings(DatabaseSettings(database_url=db_url))
    sf = create_session_factory(eng)
    store = LocalArtifactStore(tmp_path / "store")
    mid = vid = aid = None
    try:
        mid, mname, vid, aid, sha = await _seed_model_and_artifact(
            sf, store, tmp_path, uuid4().hex[:8]
        )
        stale_dep_id = uuid4()
        stale_key = await _create_deployment_row(
            sf,
            dep_id=stale_dep_id,
            model_id=mid,
            model_name=mname,
            ver_id=vid,
            art_id=aid,
            sha256=sha,
            desired_state=DeploymentState.STOPPED,
        )
        rt = _StubRuntime({stale_key})
        ctrl = DeploymentController(
            session_factory=sf,
            store=store,
            gateway=InferenceGatewayService(rt),  # type: ignore[arg-type]
            router=DeploymentRouter(),
        )
        reconciler = DeploymentReconciler(session_factory=sf, controller=ctrl)
        rec = await reconciler.reconcile(actor="r", startup=False)
        assert rec["stale_instances_removed"] == 1
        assert stale_key not in rt.loaded
        assert stale_key in rt.unloaded
    finally:
        await _cleanup(eng, mid, vid, aid)
        await eng.dispose()


async def test_active_execution_prevents_stale_cleanup(tmp_path: Path) -> None:
    """Barrier 5: stale (STOPPED) instance with active ExecutionLease MUST NOT be unloaded."""
    db_url = DatabaseSettings().database_url
    eng = create_engine_from_settings(DatabaseSettings(database_url=db_url))
    sf = create_session_factory(eng)
    store = LocalArtifactStore(tmp_path / "store")
    mid = vid = aid = None
    try:
        mid, mname, vid, aid, sha = await _seed_model_and_artifact(
            sf, store, tmp_path, uuid4().hex[:8]
        )
        dep_id = uuid4()
        key = await _create_deployment_row(
            sf,
            dep_id=dep_id,
            model_id=mid,
            model_name=mname,
            ver_id=vid,
            art_id=aid,
            sha256=sha,
            desired_state=DeploymentState.STOPPED,
        )
        rt = _StubRuntime({key})
        router = DeploymentRouter()
        await router.register_ready(
            deployment_id=dep_id,
            model_id=mid,
            version="1.0.0",
            runtime_instance_id=str(dep_id),
        )
        lease = await router.acquire_lease(dep_id)
        await lease.release_caller(succeeded=False)  # caller timed out; exec still active!
        await router.begin_drain(dep_id)

        ctrl = DeploymentController(
            session_factory=sf,
            store=store,
            gateway=InferenceGatewayService(rt),  # type: ignore[arg-type]
            router=router,
        )
        reconciler = DeploymentReconciler(session_factory=sf, controller=ctrl)

        rec_busy = await reconciler.reconcile(actor="r", startup=False)
        assert rec_busy["stale_instances_removed"] == 0
        assert rec_busy["stale_skipped_live"] == 1
        assert key in rt.loaded

        # Once worker execution completes, next reconciliation cleans it up safely!
        await lease.release_execution()
        rec_free = await reconciler.reconcile(actor="r", startup=False)
        assert rec_free["stale_instances_removed"] == 1
        assert key not in rt.loaded
    finally:
        await _cleanup(eng, mid, vid, aid)
        await eng.dispose()
