"""Live PostgreSQL 16 + Redis 7 E2E tests for Phase 7.3 binary inference & mixed batching."""

from __future__ import annotations

import asyncio
import os
import struct
from pathlib import Path
from uuid import UUID, uuid4

import httpx
import pytest
from backend.api.app import create_app
from backend.auth.passwords import hash_password
from backend.core.config import AppEnvironment, Settings
from backend.database.configuration import DatabaseSettings
from backend.database.models.auth import UserORM
from backend.database.repositories.registry_repo import SqlAlchemyRegistryRepository
from backend.database.session import (
    create_engine_from_settings,
    create_session_factory,
    session_scope,
)
from backend.registry.contracts import (
    ArtifactFormat,
    ValidationOutcome,
    VersionStatus,
)
from backend.registry.service import ModelRegistryService
from backend.storage.local import LocalArtifactStore
from engine.runtime.manager import RuntimeManager

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

_RUN_PG = os.environ.get("INFERGRID_RUN_POSTGRES_TESTS") == "1"
_RUN_REDIS = os.environ.get("INFERGRID_RUN_REDIS_TESTS") == "1"


@pytest.mark.postgres
@pytest.mark.skipif(not (_RUN_PG and _RUN_REDIS), reason="Requires live PostgreSQL 16 and Redis 7.")
async def test_binary_inference_parity_security_and_mixed_dynamic_batching(
    tmp_path: Path,
) -> None:
    """Validates auth, RBAC, validation errors, JSON==binary parity, mixed batching & leases."""
    db_url = DatabaseSettings().database_url
    redis_url = os.environ.get("INFERGRID_REDIS_URL", "redis://127.0.0.1:6379/15")
    eng = create_engine_from_settings(DatabaseSettings(database_url=db_url))
    sf = create_session_factory(eng)
    store_root = tmp_path / "artifacts"
    store = LocalArtifactStore(store_root)
    suffix = uuid4().hex[:8]
    admin_email = f"bin-admin-{suffix}@infergrid.local"
    viewer_email = f"bin-viewer-{suffix}@infergrid.local"
    pw = "BinTestPassword123!"

    from engine.backends.pytorch import _build_tiny_conv_net

    model_obj, _wid, _pre = _build_tiny_conv_net(seed=42, num_classes=10)
    model_obj.eval()
    ckpt = tmp_path / "tiny.pt"
    torch.save(model_obj.state_dict(), ckpt)

    rt_probe = RuntimeManager()
    rt_probe.start()
    try:
        caps = rt_probe.get_hardware_capabilities(probe_cuda=False)
        backend_ver = caps.backend_version
    finally:
        rt_probe.shutdown()

    model_id: UUID
    art_id: UUID
    art_sha: str
    admin_id: UUID
    viewer_id: UUID
    try:
        async with session_scope(sf) as session:
            admin = UserORM(
                email=admin_email,
                display_name="Bin Admin",
                password_hash=hash_password(pw),
                role="admin",
                is_active=True,
            )
            viewer = UserORM(
                email=viewer_email,
                display_name="Bin Viewer",
                password_hash=hash_password(pw),
                role="viewer",
                is_active=True,
            )
            session.add_all([admin, viewer])
            await session.flush()
            admin_id, viewer_id = admin.id, viewer.id

            reg = ModelRegistryService(SqlAlchemyRegistryRepository(session), store)
            model = await reg.register_model(
                name=f"p73-bin-{suffix}",
                description="Binary transport test model",
                task_type="classification",
                architecture="tiny_conv",
                owner_user_id=admin.id,
                visibility="private",
            )
            ver = await reg.create_version(
                model_id=model.id,
                version="1.0.0",
                framework="pytorch",
                input_schema={"name": "input", "shape": [-1, 3, 16, 16], "dtype": "float32"},
                output_schema={"name": "output", "shape": [-1, 10], "dtype": "float32"},
            )
            art = await reg.register_artifact(
                version_id=ver.id,
                source_path=ckpt,
                artifact_format=ArtifactFormat.PYTORCH_STATE_DICT,
            )
            for bs in (1, 2, 4):
                await reg.record_validation_evidence(
                    artifact=art,
                    backend="pytorch",
                    backend_version=backend_ver,
                    device_type="cpu",
                    device_hardware_identity="cpu",
                    precision="fp32",
                    batch_size=bs,
                    input_signature="(-1,3,16,16):float32",
                    validation_policy_version="combined_v1",
                    numerical_metrics={"source": "p73_test"},
                    validation_status=ValidationOutcome.VALIDATED_PASS,
                )
            await reg.transition_version_status(version_id=ver.id, target=VersionStatus.VALIDATING)
            await reg.transition_version_status(version_id=ver.id, target=VersionStatus.READY)
            model_id, art_id, art_sha = model.id, art.id, art.sha256_digest

        settings = Settings(
            environment=AppEnvironment.TESTING,
            database_url=db_url,
            redis_url=redis_url,
            jwt_secret="test-binary-secret-key-at-least-32-chars!",
            artifact_store_root=str(store_root),
            inference_enabled=True,
            deployment_manager_enabled=True,
            deployment_reconcile_on_startup=False,
            max_inference_bytes=1024 * 1024,
            rate_limit_login_per_min=100,
            rate_limit_inference_per_min=100,
            batching_enabled=True,
            batching_max_batch_size=4,
            batching_preferred_batch_sizes=[2, 4],
            batching_max_queue_delay_ms=40.0,
        )
        app = create_app(settings=settings)
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # Login admin & viewer
                al = await client.post(
                    "/api/v1/auth/login", json={"email": admin_email, "password": pw}
                )
                assert al.status_code == 200
                admin_hdr = {"Authorization": f"Bearer {al.json()['access_token']}"}
                vl = await client.post(
                    "/api/v1/auth/login", json={"email": viewer_email, "password": pw}
                )
                assert vl.status_code == 200
                viewer_hdr = {"Authorization": f"Bearer {vl.json()['access_token']}"}

                # Deploy model via API
                dr = await client.post(
                    "/api/v1/deployments",
                    headers=admin_hdr,
                    json={
                        "model_id": str(model_id),
                        "version": "1.0.0",
                        "artifact_id": str(art_id),
                        "artifact_sha256": art_sha,
                        "device_type": "cpu",
                        "precision": "fp32",
                        "max_batch_size": 4,
                        "warmup_iterations": 1,
                        "auto_activate": True,
                    },
                )
                assert dr.status_code == 202
                op_id = dr.json()["operation_id"]
                dep_id = dr.json()["deployment_id"]
                for _ in range(100):
                    opr = await client.get(
                        f"/api/v1/deployments/operations/{op_id}", headers=admin_hdr
                    )
                    if opr.json()["status"] == "succeeded":
                        break
                    await asyncio.sleep(0.05)
                assert opr.json()["status"] == "succeeded"

                # Prepare deterministic inputs
                g = torch.Generator().manual_seed(7)
                t0 = torch.randn((1, 3, 16, 16), generator=g, dtype=torch.float32).numpy()
                t1 = torch.randn((1, 3, 16, 16), generator=g, dtype=torch.float32).numpy()
                b0 = np.ascontiguousarray(t0, dtype="<f4").tobytes()
                bin_hdr = {
                    **admin_hdr,
                    "Content-Type": "application/octet-stream",
                    "X-Tensor-Shape": "1,3,16,16",
                    "X-Tensor-DType": "float32",
                    "X-Deployment-Id": dep_id,
                }

                # 1. Unauthenticated -> 401
                u_resp = await client.post(
                    f"/api/v1/inference/{model_id}/binary",
                    headers={
                        "Content-Type": "application/octet-stream",
                        "X-Tensor-Shape": "1,3,16,16",
                        "X-Tensor-DType": "float32",
                    },
                    content=b0,
                )
                assert u_resp.status_code == 401

                # 2. Private model access denied for viewer -> 403
                f_resp = await client.post(
                    f"/api/v1/inference/{model_id}/binary",
                    headers={
                        **viewer_hdr,
                        "Content-Type": "application/octet-stream",
                        "X-Tensor-Shape": "1,3,16,16",
                        "X-Tensor-DType": "float32",
                        "X-Deployment-Id": dep_id,
                    },
                    content=b0,
                )
                assert f_resp.status_code == 403

                # 3. Invalid content-type -> 415, truncated -> 400, NaN -> 400
                ct_resp = await client.post(
                    f"/api/v1/inference/{model_id}/binary",
                    headers={**admin_hdr, "Content-Type": "application/json"},
                    content=b"{}",
                )
                assert ct_resp.status_code == 415

                tr_resp = await client.post(
                    f"/api/v1/inference/{model_id}/binary",
                    headers=bin_hdr,
                    content=b0[:-4],
                )
                assert tr_resp.status_code == 400

                nan_arr = t0.copy()
                nan_arr[0, 0, 0, 0] = float("nan")
                nan_resp = await client.post(
                    f"/api/v1/inference/{model_id}/binary",
                    headers=bin_hdr,
                    content=np.ascontiguousarray(nan_arr, dtype="<f4").tobytes(),
                )
                assert nan_resp.status_code == 400

                # 4. Valid JSON vs Binary (both JSON output and binary output) exact parity!
                jr = await client.post(
                    f"/api/v1/inference/{model_id}",
                    headers=admin_hdr,
                    json={
                        "deployment_id": dep_id,
                        "tensor_name": "input",
                        "shape": [1, 3, 16, 16],
                        "dtype": "float32",
                        "data": t0.reshape(-1).tolist(),
                    },
                )
                assert jr.status_code == 200
                j_out = np.asarray(jr.json()["output_data"], dtype=np.float32)

                bj_resp = await client.post(
                    f"/api/v1/inference/{model_id}/binary",
                    headers={**bin_hdr, "Accept": "application/json"},
                    content=b0,
                )
                assert bj_resp.status_code == 200
                assert np.allclose(
                    np.asarray(bj_resp.json()["output_data"], dtype=np.float32), j_out, atol=1e-6
                )

                bb_resp = await client.post(
                    f"/api/v1/inference/{model_id}/binary",
                    headers={**bin_hdr, "Accept": "application/octet-stream"},
                    content=b0,
                )
                assert bb_resp.status_code == 200
                assert bb_resp.headers["content-type"] == "application/octet-stream"
                assert bb_resp.headers["x-output-shape"] == "1,10"
                assert bb_resp.headers["x-output-dtype"] == "float32"
                assert bb_resp.headers["x-deployment-id"] == dep_id
                bb_out = np.frombuffer(bb_resp.content, dtype="<f4")
                assert np.allclose(bb_out, j_out, atol=1e-6)

                # 5. Mixed compatible JSON + binary requests share ONE dynamic batch!
                t_json = asyncio.create_task(
                    client.post(
                        f"/api/v1/inference/{model_id}",
                        headers=admin_hdr,
                        json={
                            "deployment_id": dep_id,
                            "tensor_name": "input",
                            "shape": [1, 3, 16, 16],
                            "dtype": "float32",
                            "data": t1.reshape(-1).tolist(),
                        },
                    )
                )
                t_bin = asyncio.create_task(
                    client.post(
                        f"/api/v1/inference/{model_id}/binary",
                        headers={**bin_hdr, "Accept": "application/octet-stream"},
                        content=b0,
                    )
                )
                rj, rb = await asyncio.gather(t_json, t_bin)
                assert rj.status_code == 200 and rb.status_code == 200
                assert rj.json()["timing"]["batch_size"] == 2
                assert int(rb.headers["x-batch-size"]) == 2
                assert rb.headers["x-is-batched"] == "true"
                assert rj.json()["timing"]["batch_id"] == rb.headers["x-batch-id"]
                assert np.allclose(np.frombuffer(rb.content, dtype="<f4"), j_out, atol=1e-5)

                # 6. Exact lease conservation: drain completes cleanly.
                dep_router = app.state.deployment_router
                assert await dep_router.wait_for_drain(UUID(dep_id), timeout_s=2.0) is True
                st = await client.get("/api/v1/runtime/status", headers=admin_hdr)
                assert st.status_code == 200
                assert st.json()["batch_scheduler"]["outstanding_requests"] == 0

                # Silence unused struct import guard
                assert len(struct.unpack("<10f", rb.content)) == 10
    finally:
        # Clean disposable records
        async with session_scope(sf) as session:
            from backend.database.models.auth import SecurityAuditEventORM
            from backend.database.models.deployments import DeploymentORM, ModelRoutingORM
            from backend.database.models.registry import (
                ModelArtifactORM,
                ModelORM,
                ModelVersionORM,
                RegistryEventORM,
                ValidationRecordORM,
            )
            from sqlalchemy import delete, select

            ver_ids_q = select(ModelVersionORM.id).where(ModelVersionORM.model_id == model_id)
            art_ids_q = select(ModelArtifactORM.id).where(
                ModelArtifactORM.model_version_id.in_(ver_ids_q)
            )
            await session.execute(
                delete(ModelRoutingORM).where(ModelRoutingORM.model_id == model_id)
            )
            await session.execute(delete(DeploymentORM).where(DeploymentORM.model_id == model_id))
            await session.execute(
                delete(ValidationRecordORM).where(ValidationRecordORM.artifact_id.in_(art_ids_q))
            )
            await session.execute(
                delete(ModelArtifactORM).where(ModelArtifactORM.model_version_id.in_(ver_ids_q))
            )
            await session.execute(
                delete(RegistryEventORM).where(RegistryEventORM.model_id == model_id)
            )
            await session.execute(
                delete(ModelVersionORM).where(ModelVersionORM.model_id == model_id)
            )
            await session.execute(delete(ModelORM).where(ModelORM.id == model_id))
            await session.execute(
                delete(SecurityAuditEventORM).where(
                    SecurityAuditEventORM.actor.in_([admin_email, viewer_email])
                )
            )
            await session.execute(delete(UserORM).where(UserORM.id.in_([admin_id, viewer_id])))
        await eng.dispose()
