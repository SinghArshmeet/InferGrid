"""Critical reliability validation tests for Phase 6.1 deployment orchestration."""

from __future__ import annotations

import asyncio
import io
import os
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import patch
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
from backend.deployments.admission import ResourceAdmissionController
from backend.deployments.contracts import DeploymentState, OperationStatus
from backend.deployments.controller import DeploymentController
from backend.deployments.exceptions import DeploymentError, DeploymentErrorCode
from backend.deployments.reconciliation import DeploymentReconciler
from backend.deployments.routing import DeploymentRouter
from backend.registry.contracts import ValidationOutcome, VersionStatus
from backend.registry.service import ModelRegistryService
from backend.services.inference import InferenceGatewayService
from backend.storage.local import LocalArtifactStore
from engine.contracts.metadata import HardwareCapabilities
from engine.runtime.manager import RuntimeManager
from sqlalchemy import text

_RUN_LIVE = (
    os.getenv("INFERGRID_RUN_POSTGRES_TESTS") == "1"
    and os.getenv("INFERGRID_RUN_REDIS_TESTS") == "1"
)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.postgres,
    pytest.mark.skipif(not _RUN_LIVE, reason="Requires live PostgreSQL 16 and Redis 7."),
]


def _tiny_bytes(seed: int) -> bytes:
    import torch
    from engine.backends.pytorch import _build_tiny_conv_net

    net, _, _ = _build_tiny_conv_net(seed=seed)
    buf = io.BytesIO()
    torch.save(net.state_dict(), buf)
    return buf.getvalue()


async def _wait_op(
    client: httpx.AsyncClient,
    headers: dict[str, str],
    op_id: str,
    timeout_s: float = 30.0,
) -> dict[str, object]:
    deadline = asyncio.get_running_loop().time() + timeout_s
    while asyncio.get_running_loop().time() < deadline:
        r = await client.get(f"/api/v1/deployments/operations/{op_id}", headers=headers)
        assert r.status_code == 200
        body: dict[str, object] = r.json()
        if body["status"] in {"succeeded", "failed", "cancelled"}:
            return body
        await asyncio.sleep(0.05)
    raise AssertionError(f"Operation {op_id} timed out")


@pytest.mark.asyncio
async def test_phase61_failed_upgrade_preserves_v1_and_revoked_evidence_blocks() -> None:
    """Failed v2 upgrade (insufficient VRAM / corrupt artifact) keeps v1 ACTIVE and serving.

    Also verifies recording a VALIDATED_FAIL row immediately blocks subsequent
    HTTP inference via live validation snapshot refresh.
    """
    import torch

    db_url = DatabaseSettings().database_url
    redis_url = os.getenv("INFERGRID_REDIS_URL", "redis://127.0.0.1:6379/15")
    jwt_secret = "phase61-test-secret-key-at-least-32-chars-long"
    suffix = uuid4().hex[:8]
    torch_ver = str(torch.__version__)
    email = f"rel-{suffix}@infergrid.test"
    pw = "StrongPass!1234"

    with tempfile.TemporaryDirectory() as tmpdir:
        store_root = Path(tmpdir) / "store"
        store = LocalArtifactStore(store_root)
        eng = create_engine_from_settings(DatabaseSettings(database_url=db_url))
        sf = create_session_factory(eng)
        model = None
        v1 = None
        v2 = None
        a1 = None
        a2 = None
        try:
            async with session_scope(sf) as session:
                user = UserORM(
                    email=email,
                    password_hash=hash_password(pw),
                    display_name="Rel Admin",
                    role=Role.ADMIN.value,
                    is_active=True,
                )
                session.add(user)
                await session.flush()
                reg = ModelRegistryService(SqlAlchemyRegistryRepository(session), store)
                model = await reg.register_model(
                    name=f"p61-rel-{suffix}",
                    description="Reliability test model",
                    task_type="classification",
                    architecture="tiny_conv",
                    owner_user_id=user.id,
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
                p1.write_bytes(_tiny_bytes(11))
                p2.write_bytes(_tiny_bytes(22))
                a1 = await reg.register_artifact(version_id=v1.id, source_path=p1)
                a2 = await reg.register_artifact(version_id=v2.id, source_path=p2)
                for ver in (v1, v2):
                    await reg.transition_version_status(
                        version_id=ver.id, target=VersionStatus.VALIDATING
                    )
                    await reg.transition_version_status(
                        version_id=ver.id, target=VersionStatus.READY
                    )
                for art in (a1, a2):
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
            sample = [0.1] * (3 * 8 * 8)

            app = create_app(settings)
            async with (
                app.router.lifespan_context(app),
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://rel"
                ) as client,
            ):
                tok = (
                    await client.post("/api/v1/auth/login", json={"email": email, "password": pw})
                ).json()["access_token"]
                hdr = {"Authorization": f"Bearer {tok}"}

                # Deploy v1
                r1 = await client.post(
                    "/api/v1/deployments",
                    headers=hdr,
                    json={
                        "model_id": str(model.id),
                        "version": "1.0.0",
                        "artifact_id": str(a1.id),
                        "device_type": "cpu",
                        "precision": "fp32",
                        "auto_activate": True,
                    },
                )
                dep1 = r1.json()["deployment_id"]
                assert (await _wait_op(client, hdr, r1.json()["operation_id"]))[
                    "status"
                ] == "succeeded"

                out1 = (
                    await client.post(
                        f"/api/v1/inference/{model.id}",
                        headers=hdr,
                        json={"shape": [1, 3, 8, 8], "dtype": "float32", "data": sample},
                    )
                ).json()

                # Attempt upgrade to v2 with absurdly huge estimated_vram_mib -> fails admission
                r2_oom = await client.post(
                    "/api/v1/deployments",
                    headers=hdr,
                    json={
                        "model_id": str(model.id),
                        "version": "2.0.0",
                        "artifact_id": str(a2.id),
                        "device_type": "cpu",
                        "precision": "fp32",
                        "estimated_vram_mib": 9999999.0,
                        "auto_activate": True,
                    },
                )
                op2 = await _wait_op(client, hdr, r2_oom.json()["operation_id"])
                assert op2["status"] == OperationStatus.FAILED.value
                assert op2["failure_code"] == DeploymentErrorCode.INSUFFICIENT_RESOURCES.value

                # Reservation must be released & v1 must STILL serve identically!
                assert app.state.deployment_controller.admission.reserved_cpu_mib == 0.0
                out1_after = await client.post(
                    f"/api/v1/inference/{model.id}",
                    headers=hdr,
                    json={"shape": [1, 3, 8, 8], "dtype": "float32", "data": sample},
                )
                assert out1_after.status_code == 200
                assert out1_after.json()["deployment_id"] == dep1
                assert out1_after.json()["output_data"] == out1["output_data"]

                # Corrupt v2 file -> upgrade fails ARTIFACT_INVALID & preserves v1
                corrupt_path = store.get(a2.storage_key)
                corrupt_path.write_bytes(b"corrupted-bytes")
                r2_bad = await client.post(
                    "/api/v1/deployments",
                    headers=hdr,
                    json={
                        "model_id": str(model.id),
                        "version": "2.0.0",
                        "artifact_id": str(a2.id),
                        "device_type": "cpu",
                        "precision": "fp32",
                        "auto_activate": True,
                    },
                )
                op2_bad = await _wait_op(client, hdr, r2_bad.json()["operation_id"])
                assert op2_bad["status"] == "failed"
                assert op2_bad["failure_code"] == DeploymentErrorCode.ARTIFACT_INVALID.value
                assert (
                    await client.get(f"/api/v1/models/{model.id}/active-deployment", headers=hdr)
                ).json()["active_deployment_id"] == dep1

                # Record VALIDATED_FAIL for v1 batch=1 -> live refresh blocks next inference!
                async with session_scope(sf) as session:
                    reg2 = ModelRegistryService(SqlAlchemyRegistryRepository(session), store)
                    await reg2.record_validation_evidence(
                        artifact=a1,
                        backend="pytorch",
                        backend_version=torch_ver,
                        device_type="cpu",
                        device_hardware_identity="cpu",
                        precision="fp32",
                        batch_size=1,
                        input_signature="(1,3,8,8):float32",
                        validation_policy_version="combined_v1",
                        numerical_metrics={"revoked": True},
                        validation_status=ValidationOutcome.VALIDATED_FAIL,
                    )

                blocked = await client.post(
                    f"/api/v1/inference/{model.id}",
                    headers=hdr,
                    json={"shape": [1, 3, 8, 8], "dtype": "float32", "data": sample},
                )
                assert blocked.status_code == 409
        finally:
            async with eng.begin() as conn:
                if model is not None:
                    await conn.execute(
                        text("DELETE FROM model_routing WHERE model_id = :mid"), {"mid": model.id}
                    )
                    await conn.execute(
                        text("DELETE FROM deployments WHERE model_id = :mid"), {"mid": model.id}
                    )
                for art in (a1, a2):
                    if art is not None:
                        await conn.execute(
                            text("DELETE FROM validation_records WHERE artifact_id = :aid"),
                            {"aid": art.id},
                        )
                for ver in (v1, v2):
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
                await conn.execute(text("DELETE FROM users WHERE email = :e"), {"e": email})
            await eng.dispose()


@pytest.mark.asyncio
async def test_phase61_router_sync_failure_compensation_and_concurrent_cas() -> None:
    """Verify DB/memory divergence marks DEGRADED, concurrent CAS yields 1 winner,
    and worker hardware mismatch blocks CUDA deployment cleanly.
    """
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
                    name=f"p61-cas-{suffix}",
                    description="CAS & compensation test model",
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
                p = Path(tmpdir) / "m.pt"
                p.write_bytes(_tiny_bytes(44))
                art = await reg.register_artifact(version_id=ver.id, source_path=p)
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
                d1_id, d2_id, d_cuda_id = uuid4(), uuid4(), uuid4()
                for did, dev in ((d1_id, "cpu"), (d2_id, "cpu"), (d_cuda_id, "cuda")):
                    await dep_repo.create_deployment(
                        deployment_id=did,
                        model_id=model.id,
                        model_version_id=ver.id,
                        artifact_id=art.id,
                        artifact_sha256=art.sha256_digest,
                        backend="pytorch",
                        backend_version=torch_ver,
                        device_type=dev,
                        device_identity="NVIDIA RTX 4060" if dev == "cuda" else "cpu",
                        precision="fp32",
                        validated_batch_sizes=[1],
                        validation_policy_version="combined_v1",
                        max_batch_size=1,
                        deployment_config={"warmup_iterations": 0, "auto_activate": False},
                        runtime_instance_key=f"{model.normalized_name}:{ver.version}#{did}",
                        desired_state=DeploymentState.READY,
                        created_by_user_id=None,
                        created_by_actor="test",
                    )

            router = DeploymentRouter()
            ctrl = DeploymentController(
                session_factory=sf,
                store=store,
                gateway=InferenceGatewayService(rt),
                router=router,
                admission=ResourceAdmissionController(),
            )

            # Hardware mismatch check (worker reports A100, deployment expects RTX 4060)
            a100_caps = HardwareCapabilities(
                backend_version=torch_ver,
                cuda_available=True,
                device_hardware_identity="NVIDIA A100",
                gpu_total_mib=40960.0,
                gpu_free_mib=30000.0,
            )
            with (
                patch.object(ctrl, "probe_capabilities", return_value=a100_caps),
                pytest.raises(DeploymentError) as exc_hw,
            ):
                await ctrl.execute_deploy(
                    deployment_id=d_cuda_id, actor="test", auto_activate=False
                )
            assert exc_hw.value.code is DeploymentErrorCode.HARDWARE_MISMATCH

            # Deploy d1 and d2 READY
            await ctrl.execute_deploy(deployment_id=d1_id, actor="test", auto_activate=False)
            await ctrl.execute_deploy(deployment_id=d2_id, actor="test", auto_activate=False)

            # Concurrent CAS activation with identical expected_generation=0 -> 1 wins, 1 conflicts
            act_res = await asyncio.gather(
                ctrl.activate_deployment(
                    deployment_id=d1_id,
                    actor="op1",
                    expected_generation=0,
                    unload_previous=False,
                ),
                ctrl.activate_deployment(
                    deployment_id=d2_id,
                    actor="op2",
                    expected_generation=0,
                    unload_previous=False,
                ),
                return_exceptions=True,
            )
            wins = [r for r in act_res if isinstance(r, dict)]
            errs = [r for r in act_res if isinstance(r, DeploymentError)]
            assert len(wins) == 1
            assert len(errs) == 1
            assert errs[0].code is DeploymentErrorCode.ACTIVATION_CONFLICT

            winner_id = d1_id if wins[0]["deployment_id"] == str(d1_id) else d2_id
            other_id = d2_id if winner_id == d1_id else d1_id

            # Simulate failure between DB activation commit and in-memory router swap -> DEGRADED
            async def _boom(**_kw: Any) -> None:
                raise RuntimeError("simulated router swap failure")

            with (
                patch.object(router, "swap_active_route", side_effect=_boom),
                pytest.raises(RuntimeError, match="simulated router swap failure"),
            ):
                await ctrl.activate_deployment(
                    deployment_id=other_id,
                    actor="op3",
                    unload_previous=False,
                )

            async with session_scope(sf) as session:
                other_after = await DeploymentRepository(session).get_deployment(other_id)
                assert other_after is not None
                assert other_after.observed_state is DeploymentState.DEGRADED
                assert other_after.failure_code == "routing_sync_failed"

            # Reconciler fails interrupted operation & respects missing-file cleanup safely
            async with session_scope(sf) as session:
                repo = DeploymentRepository(session)
                from backend.deployments.contracts import OperationType

                op = await repo.create_operation(
                    operation_id=uuid4(),
                    operation_type=OperationType.DEPLOY,
                    deployment_id=other_id,
                    actor="crash_sim",
                )
            rec = await DeploymentReconciler(session_factory=sf, controller=ctrl).reconcile(
                startup=True
            )
            assert rec["interrupted_operations_failed"] >= 1
            async with session_scope(sf) as session:
                op_after = await DeploymentRepository(session).get_operation(op.id)
                assert op_after is not None
                assert op_after.status is OperationStatus.FAILED
                assert op_after.failure_code == "interrupted_by_restart"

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
