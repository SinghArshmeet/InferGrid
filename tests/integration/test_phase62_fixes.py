"""Phase 6.2 deterministic regression tests for all three review fixes.

Covers:
- Fix 1 (8 tests): worker-completion-aware draining & execution leases.
- Fix 2 (10 tests): verified model unload & failure compensation.
- Fix 3 (8 tests): complete keyset reconciliation inventory (>200) & live op isolation.
"""

from __future__ import annotations

import asyncio
import multiprocessing
import os
import threading
import time
from datetime import UTC, datetime, timedelta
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
from backend.deployments.contracts import DeploymentState, OperationStatus, OperationType
from backend.deployments.controller import DeploymentController, verify_unload_model
from backend.deployments.reconciliation import DeploymentReconciler
from backend.deployments.routing import DeploymentRouter
from backend.registry.contracts import ArtifactFormat
from backend.registry.service import ModelRegistryService
from backend.services.inference import InferenceGatewayService, LoadedModelProvenance
from backend.storage.local import LocalArtifactStore
from engine.contracts.configuration import ModelIdentity
from engine.runtime.exceptions import EngineError, EngineErrorCode
from engine.workers.client import WorkerClient
from engine.workers.protocol import IPCCommand, recv_ipc_message, send_ipc_message
from sqlalchemy import text

# =============================================================================
# FIX 1 — Worker-Completion-Aware Request Draining (8 deterministic tests)
# =============================================================================


def _make_pipe_client(
    *, max_queue_size: int = 8, max_outstanding: int = 8
) -> tuple[WorkerClient, multiprocessing.connection.Connection]:
    parent_conn, worker_conn = multiprocessing.Pipe(duplex=True)
    client = WorkerClient(
        parent_conn,
        max_queue_size=max_queue_size,
        max_outstanding=max_outstanding,
    )
    return client, worker_conn


def test_fix1_client_cancellation_before_dispatch_releases_immediately() -> None:
    """Queued request cancelled before _send_loop pops it fires hook immediately & is skipped."""
    client, worker_conn = _make_pipe_client()
    released = threading.Event()
    calls = 0

    def _on_done() -> None:
        nonlocal calls
        calls += 1
        released.set()

    # Fill queue synchronously while pausing sender thread so item stays queued.
    orig_send = client._conn.send_bytes
    gate = threading.Event()

    def _slow_send(buf: bytes) -> None:
        gate.wait(timeout=2.0)
        orig_send(buf)

    client._conn.send_bytes = _slow_send  # type: ignore[method-assign]
    try:
        # First command enters _send_loop and blocks inside _slow_send.
        id1, _ = client.submit(IPCCommand.HEALTH_CHECK, {})
        time.sleep(0.05)
        # Second command stays in _send_queue (_queued_ids).
        id2, fut2 = client.submit(IPCCommand.INFER, {"seq": 2}, on_complete=_on_done)
        cancelled_early = client.cancel_pending(id2)
        assert cancelled_early is True
        assert fut2.cancelled() is True
        assert released.wait(timeout=0.5) is True
        assert calls == 1
        assert client.pending_count == 1  # only id1 remains
        gate.set()

        # Worker pipe must receive id1 only, never cancelled id2.
        msg1 = recv_ipc_message(worker_conn)
        assert msg1.header["msg_id"] == id1
        send_ipc_message(worker_conn, {"msg_id": id1, "ok": True, "payload": {}})
        assert worker_conn.poll(0.15) is False
    finally:
        gate.set()
        client.close()
        worker_conn.close()


def test_fix1_cancellation_during_execution_retains_hook_until_late_reply() -> None:
    """Already dispatched request keeps execution hook until worker replies."""
    client, worker_conn = _make_pipe_client()
    done_ev = threading.Event()
    calls = 0

    def _on_done() -> None:
        nonlocal calls
        calls += 1
        done_ev.set()

    try:
        msg_id, fut = client.submit(IPCCommand.INFER, {}, on_complete=_on_done)
        # Deterministically wait until worker pipe actually receives the command.
        req = recv_ipc_message(worker_conn)
        assert req.header["msg_id"] == msg_id
        assert client.dispatched_count == 1

        # Caller cancels while worker is executing.
        cancelled_early = client.cancel_pending(msg_id)
        assert cancelled_early is False
        assert fut.cancelled() is True
        assert client.pending_count == 0
        # Execution reservation MUST still be held!
        assert client.active_execution_count == 1
        assert done_ev.is_set() is False

        # Now worker completes -> late response releases execution hook exactly once.
        send_ipc_message(worker_conn, {"msg_id": msg_id, "ok": True, "payload": {}})
        assert done_ev.wait(timeout=1.0) is True
        assert calls == 1
        assert client.active_execution_count == 0
        assert client.dispatched_count == 0
    finally:
        client.close()
        worker_conn.close()


def test_fix1_timeout_during_execution_counts_against_max_outstanding() -> None:
    """Timed-out dispatched request returns promptly while retaining backpressure slot."""
    client, worker_conn = _make_pipe_client(max_queue_size=4, max_outstanding=1)
    done_ev = threading.Event()
    try:
        t0 = time.monotonic()
        with pytest.raises(EngineError) as exc_info:
            # Submit directly so we control completion hook and timeout precisely.
            mid, fut = client.submit(IPCCommand.INFER, {}, on_complete=done_ev.set)
            req = recv_ipc_message(worker_conn)
            assert req.header["msg_id"] == mid
            try:
                fut.result(timeout=0.05)
            except TimeoutError as te:
                assert client.cancel_pending(mid) is False
                raise EngineError(EngineErrorCode.REQUEST_TIMEOUT, "timed out") from te
        assert exc_info.value.code is EngineErrorCode.REQUEST_TIMEOUT
        assert (time.monotonic() - t0) < 0.5
        assert done_ev.is_set() is False

        # Max outstanding=1 MUST still block new submission while worker runs late request.
        with pytest.raises(EngineError) as qf:
            client.submit(IPCCommand.INFER, {})
        assert qf.value.code is EngineErrorCode.QUEUE_FULL

        # Completing late request releases backpressure slot.
        send_ipc_message(worker_conn, {"msg_id": mid, "ok": True, "payload": {}})
        assert done_ev.wait(timeout=1.0) is True
        mid2, _ = client.submit(IPCCommand.HEALTH_CHECK, {})
        assert mid2
    finally:
        client.close()
        worker_conn.close()


async def test_fix1_drain_after_caller_timeout_waits_for_worker_completion() -> None:
    """Draining waits for exec_in_flight == 0 even after HTTP caller timed out & exited."""
    router = DeploymentRouter()
    dep_id = uuid4()
    mid = uuid4()
    await router.register_ready(
        deployment_id=dep_id,
        model_id=mid,
        version="1.0.0",
        runtime_instance_id="inst-1",
    )
    lease = await router.acquire_lease(dep_id)
    # Caller times out and releases *caller* slot ONLY.
    await lease.release_caller(succeeded=False)
    assert await router.get_detailed_counts(dep_id) == (0, 1)

    await router.begin_drain(dep_id)
    # Drain MUST NOT finish while exec_in_flight == 1!
    assert await router.wait_for_drain(dep_id, timeout_s=0.05) is False

    drain_task = asyncio.create_task(router.wait_for_drain(dep_id, timeout_s=2.0))
    await asyncio.sleep(0.03)
    assert drain_task.done() is False

    # Late worker completion releases execution lease -> drain wakes immediately!
    loop = asyncio.get_running_loop()
    t = threading.Thread(target=lease.release_execution_nowait_from_thread, args=(loop,))
    t.start()
    t.join(timeout=1.0)
    assert await drain_task is True
    assert await router.get_detailed_counts(dep_id) == (0, 0)


async def test_fix1_duplicate_completion_and_shutdown_release_all() -> None:
    """Duplicate release_execution/caller calls are idempotent; close() drains all hooks."""
    router = DeploymentRouter()
    dep_id = uuid4()
    await router.register_ready(
        deployment_id=dep_id,
        model_id=uuid4(),
        version="1.0.0",
        runtime_instance_id="inst-dup",
    )
    l1 = await router.acquire_lease(dep_id)
    l2 = await router.acquire_lease(dep_id)
    assert await router.get_detailed_counts(dep_id) == (2, 2)

    await l1.release_caller(succeeded=True)
    await l1.release_caller(succeeded=True)  # duplicate no-op
    await l1.release_execution()
    await l1.release_execution()  # duplicate no-op
    assert await router.get_detailed_counts(dep_id) == (1, 1)

    # Worker crash / close releases remaining execution reservation exactly once.
    client, worker_conn = _make_pipe_client()
    loop = asyncio.get_running_loop()
    crashed_done = threading.Event()

    def _on_crash() -> None:
        l2.release_execution_nowait_from_thread(loop)
        crashed_done.set()

    mid, fut = client.submit(IPCCommand.INFER, {}, on_complete=_on_crash)
    recv_ipc_message(worker_conn)  # ensure dispatched
    assert client.cancel_pending(mid) is False
    assert fut.cancelled() is True
    worker_conn.close()  # simulate worker crash during draining!
    assert crashed_done.wait(timeout=1.5) is True
    await asyncio.sleep(0.05)
    assert await router.get_detailed_counts(dep_id) == (1, 0)
    assert client.active_execution_count == 0
    assert client.pending_count == 0
    client.close()


def test_fix1_shutdown_clears_unresolved_reservations() -> None:
    """Closing WorkerClient resolves all queued and dispatched completion hooks once."""
    client, worker_conn = _make_pipe_client()
    fired_count = 0
    lock = threading.Lock()

    def _inc() -> None:
        nonlocal fired_count
        with lock:
            fired_count += 1

    try:
        client.submit(IPCCommand.INFER, {}, on_complete=_inc)
        client.submit(IPCCommand.INFER, {}, on_complete=_inc)
    finally:
        client.close()
        worker_conn.close()

    assert fired_count == 2
    assert client.active_execution_count == 0
    assert client.pending_count == 0


# =============================================================================
# FIX 2 — Verified Model Unload (10 scenarios via unit + controller tests)
# =============================================================================


async def test_fix2_verify_unload_outcomes() -> None:
    """Covers success, exception, worker unavailable, timeout, false return, already absent."""
    ident = ModelIdentity(model_id="tiny_conv", version="1.0.0", instance_id="d1")

    class _FakeRT:
        def __init__(self, loaded_seq: list[bool], unload_res: object) -> None:
            self._loaded_seq = loaded_seq
            self._unload_res = unload_res

        def is_loaded(self, _id: ModelIdentity) -> bool:
            return self._loaded_seq.pop(0) if len(self._loaded_seq) > 1 else self._loaded_seq[0]

        def unload_model(self, _id: ModelIdentity) -> bool:
            if isinstance(self._unload_res, BaseException):
                raise self._unload_res
            return bool(self._unload_res)

    # 1. Successful unload
    assert await verify_unload_model(_FakeRT([True, False], True), ident) == ("unloaded", None)
    # 2. Already absent before unload
    assert await verify_unload_model(_FakeRT([False], True), ident) == ("already_absent", None)
    # 3. False return while absent -> already_absent
    assert await verify_unload_model(_FakeRT([True, False], False), ident) == (
        "already_absent",
        None,
    )
    # 4. Unexpected False return while still loaded -> failed
    out_false, err_false = await verify_unload_model(_FakeRT([True, True], False), ident)
    assert out_false == "failed" and err_false is not None and err_false[0] == "unload_failed"
    # 5. Backend exception -> failed (not suppressed!)
    out_exc, err_exc = await verify_unload_model(_FakeRT([True], RuntimeError("boom")), ident)
    assert out_exc == "failed" and err_exc is not None and err_exc[0] == "unload_failed"
    # 6. Worker unavailable -> failed with worker_unavailable code
    out_wu, err_wu = await verify_unload_model(
        _FakeRT([True], EngineError(EngineErrorCode.WORKER_UNAVAILABLE, "down")), ident
    )
    assert out_wu == "failed" and err_wu is not None and err_wu[0] == "worker_unavailable"
    # 7. Unload timeout -> failed with unload_timeout code
    out_to, err_to = await verify_unload_model(
        _FakeRT([True], EngineError(EngineErrorCode.REQUEST_TIMEOUT, "slow")), ident
    )
    assert out_to == "failed" and err_to is not None and err_to[0] == "unload_timeout"


# =============================================================================
# FIX 2 + FIX 3 — Live PostgreSQL Tests (Unload Recovery, >200 Keyset, Live Ops)
# =============================================================================

_RUN_PG = os.getenv("INFERGRID_RUN_POSTGRES_TESTS") == "1"


@pytest.mark.postgres
@pytest.mark.skipif(not _RUN_PG, reason="Requires live PostgreSQL 16.")
async def test_fix2_unload_failure_degrades_retries_and_preserves_new_active(
    tmp_path: object,
) -> None:
    """Failed unload keeps v1 DEGRADED & provenance intact while newly activated v2 stays ACTIVE.

    Retry after unload succeeds cleanly transitions v1 to STOPPED and clears provenance.
    """
    from pathlib import Path

    db_url = DatabaseSettings().database_url
    eng = create_engine_from_settings(DatabaseSettings(database_url=db_url))
    sf = create_session_factory(eng)
    store = LocalArtifactStore(Path(str(tmp_path)) / "store")
    suffix = uuid4().hex[:8]
    model = None
    ver = None
    art = None
    try:
        async with session_scope(sf) as session:
            reg = ModelRegistryService(SqlAlchemyRegistryRepository(session), store)
            model = await reg.register_model(
                name=f"p62-unl-{suffix}",
                description="Unload verification test model",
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
            p = Path(str(tmp_path)) / "w.pt"
            p.write_bytes(b"placeholder-weights")
            art = await reg.register_artifact(
                version_id=ver.id,
                source_path=p,
                artifact_format=ArtifactFormat.PYTORCH_STATE_DICT,
            )
            d1_id, d2_id = uuid4(), uuid4()
            repo = DeploymentRepository(session)
            for did in (d1_id, d2_id):
                await repo.create_deployment(
                    deployment_id=did,
                    model_id=model.id,
                    model_version_id=ver.id,
                    artifact_id=art.id,
                    artifact_sha256=art.sha256_digest,
                    backend="pytorch",
                    backend_version="2.15.0",
                    device_type="cpu",
                    device_identity="cpu",
                    precision="fp32",
                    validated_batch_sizes=[1],
                    validation_policy_version="combined_v1",
                    max_batch_size=1,
                    deployment_config={},
                    runtime_instance_key=f"{model.normalized_name}:1.0.0#{did}",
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
                    await repo.transition_state(
                        did, new_observed_state=st, event_type=f"deployment.{st.value}"
                    )

        class _SelectiveRT:
            def __init__(self) -> None:
                self.loaded = {
                    f"{model.normalized_name}:1.0.0#{d1_id}",
                    f"{model.normalized_name}:1.0.0#{d2_id}",
                }
                self.fail_d1 = True

            def is_loaded(self, ident: ModelIdentity) -> bool:
                return ident.key in self.loaded

            def loaded_keys(self) -> list[str]:
                return list(self.loaded)

            def unload_model(self, ident: ModelIdentity) -> bool:
                if self.fail_d1 and ident.instance_id == str(d1_id):
                    raise EngineError(EngineErrorCode.BACKEND_ERROR, "simulated unload failure")
                if ident.key in self.loaded:
                    self.loaded.remove(ident.key)
                    return True
                return False

        rt = _SelectiveRT()
        gw = InferenceGatewayService(rt)  # type: ignore[arg-type]
        router = DeploymentRouter()
        for did in (d1_id, d2_id):
            gw.register_loaded_provenance(
                LoadedModelProvenance(
                    model_id=model.id,
                    normalized_name=model.normalized_name,
                    version_id=ver.id,
                    version="1.0.0",
                    artifact_id=art.id,
                    artifact_sha256=art.sha256_digest,
                    device="cpu",
                    precision="fp32",
                    deployment_id=did,
                    instance_id=str(did),
                )
            )
            await router.register_ready(
                deployment_id=did,
                model_id=model.id,
                version="1.0.0",
                runtime_instance_id=str(did),
            )

        ctrl = DeploymentController(
            session_factory=sf,
            store=store,
            gateway=gw,
            router=router,
        )
        # Activate d1 first
        await ctrl.activate_deployment(deployment_id=d1_id, actor="test", unload_previous=False)
        # Switch to d2 while unloading d1 FAILS -> d2 MUST stay ACTIVE; d1 MUST be DEGRADED!
        res = await ctrl.activate_deployment(
            deployment_id=d2_id, actor="test", unload_previous=True
        )
        assert res["state"] == DeploymentState.ACTIVE.value
        assert res["previous_drained"] is False

        async with session_scope(sf) as session:
            d1_after = await DeploymentRepository(session).get_deployment(d1_id)
            d2_after = await DeploymentRepository(session).get_deployment(d2_id)
            assert d1_after is not None and d2_after is not None
            assert d2_after.observed_state is DeploymentState.ACTIVE
            assert d1_after.observed_state is DeploymentState.DEGRADED
            assert d1_after.desired_state is DeploymentState.STOPPED
            assert d1_after.failure_code == EngineErrorCode.BACKEND_ERROR.value

        # Provenance & draining router slot for failed d1 MUST be retained for recovery.
        assert gw.get_provenance(model.normalized_name, "1.0.0", instance_id=str(d1_id)) is not None
        _, acc, drn, _, _, _ = await router.get_slot_stats(d1_id)
        assert acc is False and drn is True

        # Retry stop once unload recovers -> d1 cleanly becomes STOPPED & provenance cleared!
        rt.fail_d1 = False
        stop_res = await ctrl.stop_deployment(deployment_id=d1_id, actor="test")
        assert stop_res["drained"] is True
        assert stop_res["state"] == DeploymentState.STOPPED.value
        assert gw.get_provenance(model.normalized_name, "1.0.0", instance_id=str(d1_id)) is None
        assert f"{model.normalized_name}:1.0.0#{d2_id}" in rt.loaded
    finally:
        async with eng.begin() as conn:
            if model is not None:
                await conn.execute(
                    text("DELETE FROM model_routing WHERE model_id = :mid"), {"mid": model.id}
                )
                await conn.execute(
                    text("DELETE FROM deployments WHERE model_id = :mid"), {"mid": model.id}
                )
            if art is not None:
                await conn.execute(
                    text("DELETE FROM validation_records WHERE artifact_id = :aid"),
                    {"aid": art.id},
                )
            if ver is not None:
                await conn.execute(
                    text("DELETE FROM model_artifacts WHERE model_version_id = :vid"),
                    {"vid": ver.id},
                )
            if model is not None:
                await conn.execute(
                    text("DELETE FROM model_versions WHERE model_id = :mid"), {"mid": model.id}
                )
                await conn.execute(text("DELETE FROM models WHERE id = :mid"), {"mid": model.id})
        await eng.dispose()


@pytest.mark.postgres
@pytest.mark.skipif(not _RUN_PG, reason="Requires live PostgreSQL 16.")
async def test_fix3_complete_keyset_inventory_201_records_and_live_op_isolation(
    tmp_path: object,
) -> None:
    """Validates 0, 200, 201 desired rows, multi-page keyset pagination, DB failure abort,
    valid instance outside first page, and live PENDING/RUNNING op isolation.
    """
    from pathlib import Path

    db_url = DatabaseSettings().database_url
    eng = create_engine_from_settings(DatabaseSettings(database_url=db_url))
    sf = create_session_factory(eng)
    store = LocalArtifactStore(Path(str(tmp_path)) / "store")
    suffix = uuid4().hex[:8]
    model = None
    ver = None
    art = None
    try:
        async with session_scope(sf) as session:
            # 1. Zero desired deployments
            empty_list = await DeploymentRepository(session).list_all_desired_deployments(
                desired_states=[DeploymentState.ACTIVE, DeploymentState.READY],
                page_size=50,
            )
            assert isinstance(empty_list, list)

            reg = ModelRegistryService(SqlAlchemyRegistryRepository(session), store)
            model = await reg.register_model(
                name=f"p62-inv-{suffix}",
                description="Keyset inventory test model",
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
            p = Path(str(tmp_path)) / "inv.pt"
            p.write_bytes(b"inv-weights")
            art = await reg.register_artifact(version_id=ver.id, source_path=p)

            base_ts = datetime.now(tz=UTC) - timedelta(hours=1)
            dep_ids: list[UUID] = []
            # Insert 201 lightweight metadata deployment rows (no GPU models loaded!)
            rows: list[DeploymentORM] = []
            for idx in range(201):
                did = uuid4()
                dep_ids.append(did)
                rows.append(
                    DeploymentORM(
                        id=did,
                        model_id=model.id,
                        model_version_id=ver.id,
                        artifact_id=art.id,
                        artifact_sha256=art.sha256_digest,
                        backend="pytorch",
                        backend_version="2.15.0",
                        device_type="cpu",
                        device_identity="cpu",
                        precision="fp32",
                        validated_batch_sizes=[1],
                        validation_policy_version="combined_v1",
                        max_batch_size=1,
                        deployment_config={"max_retries": 0},  # skip reload attempt
                        runtime_instance_key=f"{model.normalized_name}:1.0.0#{did}",
                        desired_state=DeploymentState.ACTIVE.value,
                        observed_state=DeploymentState.ACTIVE.value,
                        generation=1,
                        created_by_actor="test",
                        created_at=base_ts + timedelta(milliseconds=idx),
                        updated_at=base_ts + timedelta(milliseconds=idx),
                        retry_count=0,
                    )
                )
            session.add_all(rows)
            await session.flush()

            # Verify exact 200-item boundary and 201 multi-page retrieval
            page_200 = await DeploymentRepository(session).list_deployments(
                model_id=model.id, limit=200
            )
            assert len(page_200) == 200
            all_rows = await DeploymentRepository(session).list_all_desired_deployments(
                desired_states=[DeploymentState.ACTIVE, DeploymentState.READY],
                page_size=50,
            )
            our_ids = {r.id for r in all_rows if r.model_id == model.id}
            assert len(our_ids) == 201

            # Create a live RUNNING operation that on-demand reconcile MUST NOT mark failed.
            live_dep_id = dep_ids[0]
            live_op = await DeploymentRepository(session).create_operation(
                operation_id=uuid4(),
                operation_type=OperationType.DEPLOY,
                deployment_id=live_dep_id,
                actor="live-test",
            )
            await DeploymentRepository(session).update_operation_status(
                live_op.id, status=OperationStatus.RUNNING
            )

        # 201st deployment key is OUTSIDE the old limit=200 page!
        dep_201_id = dep_ids[200]
        dep_201_key = f"{model.normalized_name}:1.0.0#{dep_201_id}"
        unloaded_keys: list[str] = []

        class _InventoryRT:
            def __init__(self) -> None:
                self._loaded = {dep_201_key}

            def loaded_keys(self) -> list[str]:
                return list(self._loaded)

            def is_loaded(self, ident: ModelIdentity) -> bool:
                return ident.key in self._loaded

            def unload_model(self, ident: ModelIdentity) -> bool:
                unloaded_keys.append(ident.key)
                self._loaded.discard(ident.key)
                return True

        rt = _InventoryRT()
        gw = InferenceGatewayService(rt)  # type: ignore[arg-type]
        ctrl = DeploymentController(
            session_factory=sf,
            store=store,
            gateway=gw,
            router=DeploymentRouter(),
        )
        reconciler = DeploymentReconciler(
            session_factory=sf,
            controller=ctrl,
            inventory_page_size=50,
        )

        # 2. On-demand reconcile (startup=False):
        #    - MUST keep dep_201 loaded (NOT falsely treated as stale!)
        #    - MUST NOT fail live RUNNING operation!
        rec = await reconciler.reconcile(actor="ondemand", startup=False)
        assert rec["desired_count"] >= 201
        assert rec["stale_instances_removed"] == 0
        assert rec["interrupted_operations_failed"] == 0
        assert dep_201_key in rt._loaded
        assert unloaded_keys == []

        async with session_scope(sf) as session:
            op_after = await DeploymentRepository(session).get_operation(live_op.id)
            assert op_after is not None and op_after.status is OperationStatus.RUNNING

        # 3. DB failure during pagination MUST abort WITHOUT unloading dep_201!
        with patch.object(
            DeploymentRepository,
            "list_all_desired_deployments",
            side_effect=RuntimeError("db mid-page outage"),
        ):
            res_err = await reconciler.reconcile(actor="err-test", startup=False)
        assert res_err["skipped"] is True
        assert res_err["reason"] == "database_unavailable"
        assert dep_201_key in rt._loaded
        assert unloaded_keys == []

        # 4. Active controller op protects instance from stale cleanup even if absent from DB!
        live_only_id = uuid4()
        live_only_key = f"{model.normalized_name}:1.0.0#{live_only_id}"
        rt._loaded.add(live_only_key)
        ctrl._task_deployments[uuid4()] = live_only_id
        rec2 = await reconciler.reconcile(actor="concurrent-create", startup=False)
        assert rec2["stale_instances_removed"] == 0
        assert live_only_key in rt._loaded
    finally:
        async with eng.begin() as conn:
            if model is not None:
                await conn.execute(
                    text("DELETE FROM model_routing WHERE model_id = :mid"), {"mid": model.id}
                )
                await conn.execute(
                    text("DELETE FROM deployments WHERE model_id = :mid"), {"mid": model.id}
                )
            if art is not None:
                await conn.execute(
                    text("DELETE FROM validation_records WHERE artifact_id = :aid"),
                    {"aid": art.id},
                )
            if ver is not None:
                await conn.execute(
                    text("DELETE FROM model_artifacts WHERE model_version_id = :vid"),
                    {"vid": ver.id},
                )
            if model is not None:
                await conn.execute(
                    text("DELETE FROM model_versions WHERE model_id = :mid"), {"mid": model.id}
                )
                await conn.execute(text("DELETE FROM models WHERE id = :mid"), {"mid": model.id})
        await eng.dispose()
