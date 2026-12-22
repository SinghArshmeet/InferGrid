"""End-to-end PostgreSQL 16 + Redis 7 + real worker integration tests for Phase 6."""

from __future__ import annotations

import asyncio
import io
import os
import tempfile
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from backend.api.app import create_app
from backend.auth.passwords import hash_password
from backend.auth.permissions import Role
from backend.core.config import Settings
from backend.database.configuration import DatabaseSettings
from backend.database.models.auth import UserORM
from backend.database.repositories.deployment_repo import DeploymentRepository
from backend.database.repositories.registry_repo import SqlAlchemyRegistryRepository
from backend.database.session import (
    create_engine_from_settings,
    create_session_factory,
    session_scope,
)
from backend.deployments.contracts import DeploymentState, OperationStatus
from backend.deployments.reconciliation import DeploymentReconciler
from backend.registry.contracts import (
    ArtifactFormat,
    ValidationOutcome,
    VersionStatus,
)
from backend.registry.service import ModelRegistryService
from backend.services.inference import InferenceGatewayService
from backend.storage.local import LocalArtifactStore
from engine.runtime.manager import RuntimeManager
from sqlalchemy import text

_RUN_LIVE = (
    os.getenv("INFERGRID_RUN_POSTGRES_TESTS") == "1"
    and os.getenv("INFERGRID_RUN_REDIS_TESTS") == "1"
)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.postgres,
    pytest.mark.skipif(
        not _RUN_LIVE,
        reason="Requires live PostgreSQL 16 and Redis 7.",
    ),
]


def _make_state_dict_bytes(seed: int) -> bytes:
    import torch
    from engine.backends.pytorch import _build_tiny_conv_net

    net, _, _ = _build_tiny_conv_net(seed=seed)
    buf = io.BytesIO()
    torch.save(net.state_dict(), buf)
    return buf.getvalue()


async def _wait_for_op(
    client: httpx.AsyncClient,
    headers: dict[str, str],
    op_id: str,
    timeout_s: float = 30.0,
) -> dict[str, object]:
    deadline = asyncio.get_running_loop().time() + timeout_s
    while asyncio.get_running_loop().time() < deadline:
        resp = await client.get(f"/api/v1/deployments/operations/{op_id}", headers=headers)
        assert resp.status_code == 200, resp.text
        data: dict[str, object] = resp.json()
        if data["status"] in {"succeeded", "failed", "cancelled"}:
            return data
        await asyncio.sleep(0.05)
    raise AssertionError(f"Operation {op_id} did not finish within {timeout_s}s")


@pytest.mark.asyncio
async def test_phase6_full_lifecycle_upgrade_rollback_isolation_and_restart() -> None:
    """Covers create, idempotency, RBAC, upgrade v1->v2, rollback, artifact isolation & recovery."""
    import torch

    db_url = DatabaseSettings().database_url
    redis_url = os.getenv("INFERGRID_REDIS_URL", "redis://127.0.0.1:6379/0")
    jwt_secret = "phase6-test-secret-key-at-least-32-chars-long"
    suffix = uuid4().hex[:8]
    torch_ver = str(torch.__version__)

    with tempfile.TemporaryDirectory() as tmpdir:
        store_root = Path(tmpdir) / "store"
        store = LocalArtifactStore(store_root)
        engine = create_engine_from_settings(DatabaseSettings(database_url=db_url))
        sf = create_session_factory(engine)

        admin_email = f"admin-{suffix}@infergrid.test"
        dev_email = f"dev-{suffix}@infergrid.test"
        viewer_email = f"viewer-{suffix}@infergrid.test"
        pw = "StrongTestPass!123"

        async with session_scope(sf) as session:
            pw_hash = hash_password(pw)
            admin_u = UserORM(
                email=admin_email,
                password_hash=pw_hash,
                display_name="Admin",
                role=Role.ADMIN.value,
                is_active=True,
            )
            dev_u = UserORM(
                email=dev_email,
                password_hash=pw_hash,
                display_name="Dev",
                role=Role.DEVELOPER.value,
                is_active=True,
            )
            viewer_u = UserORM(
                email=viewer_email,
                password_hash=pw_hash,
                display_name="Viewer",
                role=Role.VIEWER.value,
                is_active=True,
            )
            session.add_all([admin_u, dev_u, viewer_u])
            await session.flush()

            # Register model owned by admin (private) + versions 1.0.0 and 2.0.0
            reg = ModelRegistryService(SqlAlchemyRegistryRepository(session), store)
            model = await reg.register_model(
                name=f"p6-tiny-{suffix}",
                description="Phase 6 E2E test model",
                task_type="classification",
                architecture="tiny_conv",
                owner_user_id=admin_u.id,
                visibility="private",
            )
            v1 = await reg.create_version(
                model_id=model.id,
                version="1.0.0",
                framework="pytorch",
                input_schema={"name": "input", "shape": [1, 3, 8, 8], "dtype": "float32"},
                output_schema={"name": "logits", "shape": [1, 10], "dtype": "float32"},
            )
            v2 = await reg.create_version(
                model_id=model.id,
                version="2.0.0",
                framework="pytorch",
                input_schema={"name": "input", "shape": [1, 3, 8, 8], "dtype": "float32"},
                output_schema={"name": "logits", "shape": [1, 10], "dtype": "float32"},
            )
            p1 = Path(tmpdir) / "v1.pt"
            p2 = Path(tmpdir) / "v2.pt"
            p1_alt = Path(tmpdir) / "v1_alt.pt"
            p1.write_bytes(_make_state_dict_bytes(11))
            p2.write_bytes(_make_state_dict_bytes(22))
            p1_alt.write_bytes(_make_state_dict_bytes(33))
            a1 = await reg.register_artifact(
                version_id=v1.id,
                source_path=p1,
                artifact_format=ArtifactFormat.PYTORCH_STATE_DICT,
            )
            a2 = await reg.register_artifact(
                version_id=v2.id,
                source_path=p2,
                artifact_format=ArtifactFormat.PYTORCH_STATE_DICT,
            )
            a1_alt = await reg.register_artifact(
                version_id=v1.id,
                source_path=p1_alt,
                artifact_format=ArtifactFormat.PYTORCH_STATE_DICT,
            )
            await reg.transition_version_status(version_id=v1.id, target=VersionStatus.VALIDATING)
            await reg.transition_version_status(version_id=v1.id, target=VersionStatus.READY)
            await reg.transition_version_status(version_id=v2.id, target=VersionStatus.VALIDATING)
            await reg.transition_version_status(version_id=v2.id, target=VersionStatus.READY)

            for art in (a1, a2, a1_alt):
                await reg.record_validation_evidence(
                    artifact=art,
                    backend="pytorch",
                    backend_version=torch_ver,
                    device_type="cpu",
                    device_hardware_identity="cpu",
                    precision="fp32",
                    batch_size=1,
                    input_signature="(1,3,8,8):float32",
                    validation_policy_version="combined_v1",
                    numerical_metrics={"max_abs_error": 0.0},
                    validation_status=ValidationOutcome.VALIDATED_PASS,
                )

        # Clean DB teardown helper reference
        await engine.dispose()

        settings = Settings(
            environment="testing",
            database_url=db_url,
            redis_url=redis_url,
            jwt_secret=jwt_secret,
            artifact_store_root=str(store_root),
            inference_enabled=True,
            deployment_manager_enabled=True,
            deployment_reconcile_on_startup=True,
            rate_limit_login_per_min=100,
            rate_limit_api_per_min=500,
            rate_limit_inference_per_min=500,
        )

        # --- App Run 1 ---
        app1 = create_app(settings)
        async with (
            app1.router.lifespan_context(app1),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app1), base_url="http://test"
            ) as client,
        ):
            # Login as admin, dev, viewer
            async def _login(email: str) -> dict[str, str]:
                r = await client.post(
                    "/api/v1/auth/login",
                    json={"email": email, "password": pw},
                )
                assert r.status_code == 200, r.text
                return {"Authorization": f"Bearer {r.json()['access_token']}"}

            admin_h = await _login(admin_email)
            dev_h = await _login(dev_email)
            viewer_h = await _login(viewer_email)

            # Viewer cannot create deployments (403)
            r_viewer = await client.post(
                "/api/v1/deployments",
                headers=viewer_h,
                json={"model_id": str(model.id), "version": "1.0.0", "artifact_id": str(a1.id)},
            )
            assert r_viewer.status_code == 403

            # Cross-user developer cannot deploy admin's private model (403)
            r_dev = await client.post(
                "/api/v1/deployments",
                headers=dev_h,
                json={"model_id": str(model.id), "version": "1.0.0", "artifact_id": str(a1.id)},
            )
            assert r_dev.status_code == 403

            # Deploy v1 (with Idempotency-Key)
            idem_key = f"deploy-v1-{suffix}"
            payload_v1 = {
                "model_id": str(model.id),
                "version": "1.0.0",
                "artifact_id": str(a1.id),
                "device_type": "cpu",
                "precision": "fp32",
                "max_batch_size": 1,
                "auto_activate": True,
            }
            r1 = await client.post(
                "/api/v1/deployments",
                headers={**admin_h, "Idempotency-Key": idem_key},
                json=payload_v1,
            )
            assert r1.status_code == 202, r1.text
            dep1_id = r1.json()["deployment_id"]
            op1_id = r1.json()["operation_id"]

            # Exact idempotency replay returns same operation & replayed=True
            r1_dup = await client.post(
                "/api/v1/deployments",
                headers={**admin_h, "Idempotency-Key": idem_key},
                json=payload_v1,
            )
            assert r1_dup.status_code == 202
            assert r1_dup.json()["operation_id"] == op1_id
            assert r1_dup.json()["replayed"] is True

            # Idempotency conflict with different payload returns 409
            r1_conflict = await client.post(
                "/api/v1/deployments",
                headers={**admin_h, "Idempotency-Key": idem_key},
                json={**payload_v1, "version": "2.0.0", "artifact_id": str(a2.id)},
            )
            assert r1_conflict.status_code == 409

            op1_done = await _wait_for_op(client, admin_h, op1_id)
            assert op1_done["status"] == OperationStatus.SUCCEEDED.value, op1_done

            # Check active deployment endpoint & health endpoint
            r_act = await client.get(
                f"/api/v1/models/{model.id}/active-deployment", headers=admin_h
            )
            assert r_act.status_code == 200
            assert r_act.json()["active_deployment_id"] == dep1_id

            r_hp = await client.get(f"/api/v1/deployments/{dep1_id}/health", headers=admin_h)
            assert r_hp.status_code == 200
            assert r_hp.json()["model_ready"] is True
            assert r_hp.json()["is_routed_active"] is True

            # Default active routing inference (version OMITTED!)
            sample_input = [0.25] * (3 * 8 * 8)
            inf1 = await client.post(
                f"/api/v1/inference/{model.id}",
                headers=admin_h,
                json={"shape": [1, 3, 8, 8], "dtype": "float32", "data": sample_input},
            )
            assert inf1.status_code == 200, inf1.text
            assert inf1.json()["deployment_id"] == dep1_id
            assert inf1.json()["version"] == "1.0.0"
            out_v1 = inf1.json()["output_data"]

            # Same-version DIFFERENT artifact deployed side-by-side (auto_activate=False)
            r1_alt = await client.post(
                "/api/v1/deployments",
                headers=admin_h,
                json={
                    "model_id": str(model.id),
                    "version": "1.0.0",
                    "artifact_id": str(a1_alt.id),
                    "device_type": "cpu",
                    "precision": "fp32",
                    "max_batch_size": 1,
                    "auto_activate": False,
                },
            )
            assert r1_alt.status_code == 202
            dep1_alt_id = r1_alt.json()["deployment_id"]
            assert (await _wait_for_op(client, admin_h, r1_alt.json()["operation_id"]))[
                "status"
            ] == "succeeded"

            inf_alt = await client.post(
                f"/api/v1/inference/{model.id}",
                headers=admin_h,
                json={
                    "deployment_id": dep1_alt_id,
                    "shape": [1, 3, 8, 8],
                    "dtype": "float32",
                    "data": sample_input,
                },
            )
            assert inf_alt.status_code == 200, inf_alt.text
            assert inf_alt.json()["artifact_id"] == str(a1_alt.id)
            assert inf_alt.json()["output_data"] != out_v1

            # Active route must still be dep1!
            inf1_still = await client.post(
                f"/api/v1/inference/{model.id}",
                headers=admin_h,
                json={"shape": [1, 3, 8, 8], "dtype": "float32", "data": sample_input},
            )
            assert inf1_still.json()["deployment_id"] == dep1_id
            assert inf1_still.json()["output_data"] == out_v1

            # Upgrade to v2 -> atomically replaces dep1 and drains/stops dep1
            r2 = await client.post(
                "/api/v1/deployments",
                headers=admin_h,
                json={
                    "model_id": str(model.id),
                    "version": "2.0.0",
                    "artifact_id": str(a2.id),
                    "device_type": "cpu",
                    "precision": "fp32",
                    "max_batch_size": 1,
                    "auto_activate": True,
                },
            )
            assert r2.status_code == 202
            dep2_id = r2.json()["deployment_id"]
            op2_done = await _wait_for_op(client, admin_h, r2.json()["operation_id"])
            assert op2_done["status"] == "succeeded", op2_done

            inf2 = await client.post(
                f"/api/v1/inference/{model.id}",
                headers=admin_h,
                json={"shape": [1, 3, 8, 8], "dtype": "float32", "data": sample_input},
            )
            assert inf2.status_code == 200, inf2.text
            assert inf2.json()["deployment_id"] == dep2_id
            assert inf2.json()["version"] == "2.0.0"
            out_v2 = inf2.json()["output_data"]
            assert out_v2 != out_v1

            # dep1 should now be STOPPED cleanly after drain
            dep1_state = (
                await client.get(f"/api/v1/deployments/{dep1_id}", headers=admin_h)
            ).json()["observed_state"]
            assert dep1_state == DeploymentState.STOPPED.value

            # Rollback from v2 back to v1
            rb = await client.post(
                f"/api/v1/deployments/{dep2_id}/rollback",
                headers=admin_h,
                json={"target_deployment_id": dep1_id, "reason": "regression detected"},
            )
            assert rb.status_code == 202
            rb_done = await _wait_for_op(client, admin_h, rb.json()["operation_id"])
            assert rb_done["status"] == "succeeded", rb_done

            inf_rb = await client.post(
                f"/api/v1/inference/{model.id}",
                headers=admin_h,
                json={"shape": [1, 3, 8, 8], "dtype": "float32", "data": sample_input},
            )
            assert inf_rb.status_code == 200
            assert inf_rb.json()["deployment_id"] == dep1_id
            assert inf_rb.json()["output_data"] == out_v1

            # Verify events audit trail exists
            evs = await client.get(f"/api/v1/deployments/{dep1_id}/events", headers=admin_h)
            assert evs.status_code == 200
            ev_types = {e["event_type"] for e in evs.json()}
            assert "deployment.activated" in ev_types
            assert "deployment.rollback_requested" in ev_types

        # --- App Run 2: Clean Restart Recovery (Reconciliation restores dep1!) ---
        app2 = create_app(settings)
        async with (
            app2.router.lifespan_context(app2),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app2), base_url="http://test"
            ) as client2,
        ):
            r_login = await client2.post(
                "/api/v1/auth/login",
                json={"email": admin_email, "password": pw},
            )
            admin_h2 = {"Authorization": f"Bearer {r_login.json()['access_token']}"}

            inf_rec = await client2.post(
                f"/api/v1/inference/{model.id}",
                headers=admin_h2,
                json={"shape": [1, 3, 8, 8], "dtype": "float32", "data": sample_input},
            )
            assert inf_rec.status_code == 200, inf_rec.text
            assert inf_rec.json()["deployment_id"] == dep1_id
            assert inf_rec.json()["output_data"] == out_v1

            # Stop dep1 and verify inference is rejected
            r_stop = await client2.post(
                f"/api/v1/deployments/{dep1_id}/stop",
                headers=admin_h2,
            )
            assert r_stop.status_code == 202
            assert (await _wait_for_op(client2, admin_h2, r_stop.json()["operation_id"]))[
                "status"
            ] == "succeeded"

            inf_after_stop = await client2.post(
                f"/api/v1/inference/{model.id}",
                headers=admin_h2,
                json={"shape": [1, 3, 8, 8], "dtype": "float32", "data": sample_input},
            )
            assert inf_after_stop.status_code in {404, 503}

        # Clean up test DB rows
        eng_clean = create_engine_from_settings(DatabaseSettings(database_url=db_url))
        async with eng_clean.begin() as conn:
            await conn.execute(
                text("DELETE FROM model_routing WHERE model_id = :mid"),
                {"mid": model.id},
            )
            await conn.execute(
                text("DELETE FROM deployments WHERE model_id = :mid"),
                {"mid": model.id},
            )
            await conn.execute(
                text("DELETE FROM validation_records WHERE artifact_id IN (:a1, :a2, :a3)"),
                {"a1": a1.id, "a2": a2.id, "a3": a1_alt.id},
            )
            await conn.execute(
                text("DELETE FROM model_artifacts WHERE model_version_id IN (:v1, :v2)"),
                {"v1": v1.id, "v2": v2.id},
            )
            await conn.execute(
                text("DELETE FROM model_versions WHERE model_id = :mid"),
                {"mid": model.id},
            )
            await conn.execute(text("DELETE FROM models WHERE id = :mid"), {"mid": model.id})
            await conn.execute(
                text("DELETE FROM users WHERE email IN (:e1, :e2, :e3)"),
                {"e1": admin_email, "e2": dev_email, "e3": viewer_email},
            )
        await eng_clean.dispose()


@pytest.mark.asyncio
async def test_phase6_concurrent_reconciliation_and_cas_activation() -> None:
    """Verify CAS activation rejects stale generation and reconciler prevents duplicates."""
    import torch

    db_url = DatabaseSettings().database_url
    suffix = uuid4().hex[:8]
    torch_ver = str(torch.__version__)

    with tempfile.TemporaryDirectory() as tmpdir:
        store = LocalArtifactStore(Path(tmpdir) / "store")
        eng = create_engine_from_settings(DatabaseSettings(database_url=db_url))
        sf = create_session_factory(eng)
        rt = RuntimeManager()
        rt.start()
        model = None
        ver = None
        art = None
        try:
            async with session_scope(sf) as session:
                reg = ModelRegistryService(SqlAlchemyRegistryRepository(session), store)
                model = await reg.register_model(
                    name=f"p6-cas-{suffix}",
                    description="Phase 6 CAS & reconciler test model",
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
                p_cas = Path(tmpdir) / "cas.pt"
                p_cas.write_bytes(_make_state_dict_bytes(5))
                art = await reg.register_artifact(
                    version_id=ver.id,
                    source_path=p_cas,
                    artifact_format=ArtifactFormat.PYTORCH_STATE_DICT,
                )
                await reg.transition_version_status(
                    version_id=ver.id, target=VersionStatus.VALIDATING
                )
                await reg.transition_version_status(version_id=ver.id, target=VersionStatus.READY)
                await reg.record_validation_evidence(
                    artifact=art,
                    backend="pytorch",
                    backend_version=torch_ver,
                    device_type="cpu",
                    device_hardware_identity="cpu",
                    precision="fp32",
                    batch_size=1,
                    input_signature="(1,3,8,8):float32",
                    validation_policy_version="combined_v1",
                    numerical_metrics={},
                    validation_status=ValidationOutcome.VALIDATED_PASS,
                )

                dep_repo = DeploymentRepository(session)
                d1_id = uuid4()
                d1 = await dep_repo.create_deployment(
                    deployment_id=d1_id,
                    model_id=model.id,
                    model_version_id=ver.id,
                    artifact_id=art.id,
                    artifact_sha256=art.sha256_digest,
                    backend="pytorch",
                    backend_version=torch_ver,
                    device_type="cpu",
                    device_identity="cpu",
                    precision="fp32",
                    validated_batch_sizes=[1],
                    validation_policy_version="combined_v1",
                    max_batch_size=1,
                    deployment_config={"warmup_iterations": 0, "auto_activate": True},
                    runtime_instance_key=f"{model.normalized_name}:{ver.version}#{d1_id}",
                    desired_state=DeploymentState.ACTIVE,
                    created_by_user_id=None,
                    created_by_actor="test",
                )

            from backend.deployments.controller import DeploymentController
            from backend.deployments.routing import DeploymentRouter

            ctrl = DeploymentController(
                session_factory=sf,
                store=store,
                gateway=InferenceGatewayService(rt),
                router=DeploymentRouter(),
            )
            reconciler = DeploymentReconciler(session_factory=sf, controller=ctrl)
            res_a, res_b = await asyncio.gather(
                reconciler.reconcile(actor="r1"),
                reconciler.reconcile(actor="r2"),
            )
            assert res_a["recovered"] + res_b["recovered"] == 1
            assert len(rt.loaded_keys()) == 1

            # Verify stale expected_generation fails CAS activation
            async with session_scope(sf) as session:
                with pytest.raises(Exception, match="Activation conflict"):
                    await DeploymentRepository(session).atomic_activate_route(
                        model_id=model.id,
                        new_deployment_id=d1.id,
                        actor="test",
                        expected_generation=999,
                    )

            await ctrl.shutdown()
        finally:
            rt.shutdown()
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
                    await conn.execute(
                        text("DELETE FROM models WHERE id = :mid"), {"mid": model.id}
                    )
            await eng.dispose()
