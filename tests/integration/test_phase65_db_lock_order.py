"""Live PostgreSQL concurrency tests verifying global row-lock order (no AB-BA deadlocks)."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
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
from backend.deployments.exceptions import DeploymentError, DeploymentErrorCode
from backend.registry.service import ModelRegistryService
from backend.storage.local import LocalArtifactStore
from sqlalchemy import text

_RUN_PG = os.getenv("INFERGRID_RUN_POSTGRES_TESTS") == "1"

pytestmark = [
    pytest.mark.integration,
    pytest.mark.postgres,
    pytest.mark.skipif(not _RUN_PG, reason="Requires live PostgreSQL 16."),
]


async def _seed_model_and_artifact(
    sf: object, store: LocalArtifactStore, tmp_path: Path, suffix: str
) -> tuple[UUID, str, UUID, UUID, str]:
    async with session_scope(sf) as session:  # type: ignore[arg-type]
        reg = ModelRegistryService(SqlAlchemyRegistryRepository(session), store)
        model = await reg.register_model(
            name=f"p65-lock-{suffix}",
            description="DB lock ordering test model",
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


async def _create_dep(
    sf: object,
    *,
    dep_id: UUID,
    model_id: UUID,
    model_name: str,
    ver_id: UUID,
    art_id: UUID,
    sha256: str,
    desired_state: DeploymentState,
    observed_state: DeploymentState,
    activate_route: bool = False,
) -> None:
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
            deployment_config={"max_retries": 3},
            runtime_instance_key=f"{model_name}:1.0.0#{dep_id}",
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
        if activate_route:
            await repo.atomic_activate_route(
                model_id=model_id,
                new_deployment_id=dep_id,
                actor="seed",
                reason="seed",
            )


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


async def test_activation_vs_stop_independent_sessions_no_deadlock(tmp_path: Path) -> None:
    """Simultaneous atomic_activate_route and stop transaction (no app lock) never deadlocks."""
    eng = create_engine_from_settings(DatabaseSettings())
    sf = create_session_factory(eng)
    store = LocalArtifactStore(tmp_path / "store")
    mid = vid = aid = None
    try:
        mid, mname, vid, aid, sha = await _seed_model_and_artifact(
            sf, store, tmp_path, uuid4().hex[:8]
        )
        v1 = uuid4()
        await _create_dep(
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

        # Missing routing row initially — both sessions contend on models(mid) anchor first.
        for _round in range(5):

            async def _activate() -> str:
                async with session_scope(sf) as session:
                    repo = DeploymentRepository(session)
                    await repo.atomic_activate_route(
                        model_id=mid,
                        new_deployment_id=v1,
                        actor="act",
                        reason="race",
                    )
                return "activated"

            async def _stop() -> str:
                async with session_scope(sf) as session:
                    repo = DeploymentRepository(session)
                    await repo.lock_model_routing_scope(mid)
                    dep = await repo.get_deployment(v1, for_update=True)
                    assert dep is not None
                    await repo.clear_route_if_matches(mid, v1)
                    if dep.observed_state in {DeploymentState.READY, DeploymentState.ACTIVE}:
                        await repo.transition_state(
                            v1,
                            new_observed_state=DeploymentState.DRAINING,
                            desired_state=DeploymentState.STOPPED,
                            event_type="deployment.draining",
                            actor="stop",
                        )
                return "stopped"

            # Reset v1 to READY before each round (no routing row on round 0).
            async with session_scope(sf) as session:
                await session.execute(
                    text("DELETE FROM model_routing WHERE model_id = :mid"), {"mid": mid}
                )
                await session.execute(
                    text(
                        "UPDATE deployments SET observed_state='ready', desired_state='active' "
                        "WHERE id=:id"
                    ),
                    {"id": v1},
                )

            results = await asyncio.wait_for(
                asyncio.gather(_activate(), _stop(), return_exceptions=True),
                timeout=5.0,
            )
            act_res, stop_res = results
            assert not isinstance(stop_res, Exception), f"Stop failed unexpectedly: {stop_res!r}"
            if isinstance(act_res, Exception):
                # Valid serialization outcome when _stop() acquires models(mid) first:
                # activation sees draining state and rejects cleanly (no deadlock!).
                assert isinstance(act_res, DeploymentError)
                assert act_res.code is DeploymentErrorCode.INVALID_STATE_TRANSITION

            async with session_scope(sf) as session:
                repo = DeploymentRepository(session)
                route = await repo.get_route(mid)
                dep = await repo.get_deployment(v1)
            assert dep is not None
            # Consistent final state: either active+routed or draining/stopped+unrouted.
            if route is not None and route.active_deployment_id == v1:
                assert dep.observed_state is DeploymentState.ACTIVE
                assert dep.desired_state is DeploymentState.ACTIVE
            else:
                assert dep.desired_state is DeploymentState.STOPPED
                assert dep.observed_state is DeploymentState.DRAINING
    finally:
        await _cleanup(eng, mid, vid, aid)
        await eng.dispose()


async def test_activation_vs_recovery_independent_sessions_no_deadlock(tmp_path: Path) -> None:
    """Simultaneous replacement activation (V2) and recovery claim (V1) never deadlocks."""
    eng = create_engine_from_settings(DatabaseSettings())
    sf = create_session_factory(eng)
    store = LocalArtifactStore(tmp_path / "store")
    mid = vid = aid = None
    try:
        mid, mname, vid, aid, sha = await _seed_model_and_artifact(
            sf, store, tmp_path, uuid4().hex[:8]
        )
        v1, v2 = uuid4(), uuid4()
        await _create_dep(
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
        await _create_dep(
            sf,
            dep_id=v2,
            model_id=mid,
            model_name=mname,
            ver_id=vid,
            art_id=aid,
            sha256=sha,
            desired_state=DeploymentState.ACTIVE,
            observed_state=DeploymentState.READY,
            activate_route=False,
        )

        # Deterministic barrier: hold recovery lock on models(mid) -> release concurrently.
        barrier = asyncio.Barrier(2)

        async def _activate_v2() -> str:
            await barrier.wait()
            async with session_scope(sf) as session:
                await DeploymentRepository(session).atomic_activate_route(
                    model_id=mid,
                    new_deployment_id=v2,
                    actor="op",
                    reason="upgrade",
                )
            return "v2_activated"

        async def _claim_v1() -> str:
            await barrier.wait()
            async with session_scope(sf) as session:
                claimed = await DeploymentRepository(session).claim_for_recovery(
                    v1,
                    expected_desired_state=DeploymentState.ACTIVE,
                    expected_generation=1,
                    actor="reconciler",
                )
            return "v1_claimed" if claimed is not None else "v1_skipped"

        res_act, res_rec = await asyncio.wait_for(
            asyncio.gather(_activate_v2(), _claim_v1()),
            timeout=5.0,
        )
        assert res_act == "v2_activated"
        assert res_rec in {"v1_claimed", "v1_skipped"}

        async with session_scope(sf) as session:
            repo = DeploymentRepository(session)
            route = await repo.get_route(mid)
            v1_row = await repo.get_deployment(v1)
            v2_row = await repo.get_deployment(v2)
        assert route is not None and route.active_deployment_id == v2
        assert v2_row is not None and v2_row.observed_state is DeploymentState.ACTIVE
        assert v1_row is not None
        # If V1 was claimed first, a subsequent guarded activation of V1 MUST reject.
        if res_rec == "v1_claimed":
            async with session_scope(sf) as session:
                with pytest.raises(DeploymentError):
                    await DeploymentRepository(session).atomic_activate_route(
                        model_id=mid,
                        new_deployment_id=v1,
                        actor="reconciler",
                        expected_deployment_generation=1,
                        require_desired_state=DeploymentState.ACTIVE,
                        reason="recovery",
                    )
    finally:
        await _cleanup(eng, mid, vid, aid)
        await eng.dispose()


async def test_concurrent_replacement_vs_stop_no_deadlock_or_stale_route(tmp_path: Path) -> None:
    """Simultaneous V2 replacing V1, V1 replacing V2, and stop(V1) never deadlocks."""
    eng = create_engine_from_settings(DatabaseSettings())
    sf = create_session_factory(eng)
    store = LocalArtifactStore(tmp_path / "store")
    mid = vid = aid = None
    try:
        mid, mname, vid, aid, sha = await _seed_model_and_artifact(
            sf, store, tmp_path, uuid4().hex[:8]
        )
        v1, v2 = uuid4(), uuid4()
        await _create_dep(
            sf,
            dep_id=v1,
            model_id=mid,
            model_name=mname,
            ver_id=vid,
            art_id=aid,
            sha256=sha,
            desired_state=DeploymentState.ACTIVE,
            observed_state=DeploymentState.READY,
            activate_route=True,
        )
        await _create_dep(
            sf,
            dep_id=v2,
            model_id=mid,
            model_name=mname,
            ver_id=vid,
            art_id=aid,
            sha256=sha,
            desired_state=DeploymentState.ACTIVE,
            observed_state=DeploymentState.READY,
            activate_route=False,
        )

        barrier = asyncio.Barrier(3)

        async def _replace_with_v2() -> str:
            await barrier.wait()
            async with session_scope(sf) as session:
                await DeploymentRepository(session).atomic_activate_route(
                    model_id=mid,
                    new_deployment_id=v2,
                    actor="op_v2",
                    reason="upgrade",
                )
            return "v2"

        async def _re_activate_v1() -> str:
            await barrier.wait()
            async with session_scope(sf) as session:
                try:
                    await DeploymentRepository(session).atomic_activate_route(
                        model_id=mid,
                        new_deployment_id=v1,
                        actor="op_v1",
                        reason="rollback",
                    )
                    return "v1"
                except DeploymentError:
                    return "v1_rejected"

        async def _stop_v1() -> str:
            await barrier.wait()
            async with session_scope(sf) as session:
                repo = DeploymentRepository(session)
                await repo.lock_model_routing_scope(mid)
                dep = await repo.get_deployment(v1, for_update=True)
                assert dep is not None
                await repo.clear_route_if_matches(mid, v1)
                if dep.observed_state in {DeploymentState.READY, DeploymentState.ACTIVE}:
                    await repo.transition_state(
                        v1,
                        new_observed_state=DeploymentState.DRAINING,
                        desired_state=DeploymentState.STOPPED,
                        event_type="deployment.draining",
                        actor="stop_v1",
                    )
            return "stopped_v1"

        results = await asyncio.wait_for(
            asyncio.gather(
                _replace_with_v2(), _re_activate_v1(), _stop_v1(), return_exceptions=True
            ),
            timeout=5.0,
        )
        for res in results:
            assert not isinstance(res, Exception), f"Unexpected deadlock/error: {res!r}"

        async with session_scope(sf) as session:
            repo = DeploymentRepository(session)
            route = await repo.get_route(mid)
            v1_row = await repo.get_deployment(v1)
            v2_row = await repo.get_deployment(v2)
        assert v1_row is not None and v2_row is not None
        # Route, if present, must exactly agree with that deployment's ACTIVE state.
        if route is not None:
            active_row = v1_row if route.active_deployment_id == v1 else v2_row
            assert active_row.observed_state is DeploymentState.ACTIVE
            assert active_row.desired_state is DeploymentState.ACTIVE
        else:
            assert v1_row.desired_state is DeploymentState.STOPPED
    finally:
        await _cleanup(eng, mid, vid, aid)
        await eng.dispose()
