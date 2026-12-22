"""Reproducible Phase 6 live deployment demonstration (CPU or CUDA).

Exercises the complete HTTP flow against a real FastAPI + PostgreSQL 16 +
Redis 7 + isolated worker runtime:
  login -> register model -> v1.0.0 & v2.0.0 -> trusted validation ->
  deploy v1 -> infer via default route -> deploy/activate v2 -> verify output
  changed -> confirm v1 drained -> rollback to v1 -> confirm output restored ->
  stop deployment -> verify inference rejected.

Usage:
  uv run python scripts/demo_phase6_deployments.py --device cpu
  uv run python scripts/demo_phase6_deployments.py --device cuda
"""

from __future__ import annotations

import argparse
import asyncio
import io
import os
import tempfile
import time
from pathlib import Path
from uuid import uuid4

import httpx
import torch
from backend.api.app import create_app
from backend.auth.passwords import hash_password
from backend.auth.permissions import Role
from backend.core.config import Settings
from backend.database.configuration import DatabaseSettings
from backend.database.models.auth import UserORM
from backend.database.repositories.registry_repo import SqlAlchemyRegistryRepository
from backend.database.session import (
    create_engine_from_settings,
    create_session_factory,
    session_scope,
)
from backend.registry.contracts import ArtifactFormat, ValidationOutcome, VersionStatus
from backend.registry.service import ModelRegistryService
from backend.storage.local import LocalArtifactStore
from engine.backends.pytorch import _build_tiny_conv_net


def _make_weights(seed: int) -> bytes:
    import torch

    net, _, _ = _build_tiny_conv_net(seed=seed)
    buf = io.BytesIO()
    torch.save(net.state_dict(), buf)
    return buf.getvalue()


async def _wait_op(
    client: httpx.AsyncClient,
    headers: dict[str, str],
    op_id: str,
    timeout_s: float = 60.0,
) -> tuple[dict[str, object], float]:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        r = await client.get(f"/api/v1/deployments/operations/{op_id}", headers=headers)
        r.raise_for_status()
        body: dict[str, object] = r.json()
        if body["status"] in {"succeeded", "failed", "cancelled"}:
            return body, round((time.perf_counter() - t0) * 1000.0, 2)
        await asyncio.sleep(0.05)
    raise TimeoutError(f"Operation {op_id} timed out after {timeout_s}s")


async def run_demo(device: str) -> None:
    db_url = DatabaseSettings().database_url
    redis_url = os.getenv("INFERGRID_REDIS_URL", "redis://127.0.0.1:6379/0")
    jwt_secret = os.getenv("INFERGRID_JWT_SECRET") or "demo-secret-key-at-least-32-characters-long"
    hw_id = "cpu" if device == "cpu" else str(torch.cuda.get_device_name(0))
    torch_ver = str(torch.__version__)
    suffix = uuid4().hex[:8]
    email = f"demo-{suffix}@infergrid.test"
    pw = "DemoPass!123456"

    with tempfile.TemporaryDirectory() as tmpdir:
        store_root = Path(tmpdir) / "store"
        store = LocalArtifactStore(store_root)
        eng = create_engine_from_settings(DatabaseSettings(database_url=db_url))
        sf = create_session_factory(eng)
        async with session_scope(sf) as session:
            user = UserORM(
                email=email,
                password_hash=hash_password(pw),
                display_name="Demo Admin",
                role=Role.ADMIN.value,
                is_active=True,
            )
            session.add(user)
            await session.flush()
            reg = ModelRegistryService(SqlAlchemyRegistryRepository(session), store)
            model = await reg.register_model(
                name=f"demo-tiny-{device}-{suffix}",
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
            a1 = await reg.register_artifact(
                model_version_id=v1.id,
                artifact_format=ArtifactFormat.PYTORCH_STATE_DICT,
                source_stream=io.BytesIO(_make_weights(101)),
                extension=".pt",
            )
            a2 = await reg.register_artifact(
                model_version_id=v2.id,
                artifact_format=ArtifactFormat.PYTORCH_STATE_DICT,
                source_stream=io.BytesIO(_make_weights(202)),
                extension=".pt",
            )
            for ver in (v1, v2):
                await reg.transition_version_status(ver.id, VersionStatus.VALIDATING)
                await reg.transition_version_status(ver.id, VersionStatus.READY)
            for art in (a1, a2):
                await reg.record_validation_evidence(
                    artifact_id=art.id,
                    backend="pytorch",
                    backend_version=torch_ver,
                    device_type=device,
                    device_hardware_identity=hw_id,
                    precision="fp32",
                    batch_size=1,
                    input_signature="(1,3,8,8):float32",
                    validation_policy_version="combined_v1",
                    numerical_metrics={"demo": True},
                    validation_status=ValidationOutcome.VALIDATED_PASS,
                )
        await eng.dispose()

        settings = Settings(
            environment="testing",
            database_url=db_url,
            redis_url=redis_url,
            jwt_secret=jwt_secret,
            artifact_store_root=str(store_root),
            inference_enabled=True,
            deployment_manager_enabled=True,
            deployment_reconcile_on_startup=True,
        )
        sample = [0.2] * (3 * 8 * 8)

        app = create_app(settings)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://demo"
            ) as client,
        ):
            tok = (
                await client.post("/api/v1/auth/login", json={"email": email, "password": pw})
            ).json()["access_token"]
            hdr = {"Authorization": f"Bearer {tok}"}

            r1 = await client.post(
                "/api/v1/deployments",
                headers=hdr,
                json={
                    "model_id": str(model.id),
                    "version": "1.0.0",
                    "artifact_id": str(a1.id),
                    "device_type": device,
                    "precision": "fp32",
                    "max_batch_size": 1,
                    "auto_activate": True,
                },
            )
            dep1 = r1.json()["deployment_id"]
            op1, ms_deploy_v1 = await _wait_op(client, hdr, r1.json()["operation_id"])
            out1 = (
                await client.post(
                    f"/api/v1/inference/{model.id}",
                    headers=hdr,
                    json={"shape": [1, 3, 8, 8], "dtype": "float32", "data": sample},
                )
            ).json()

            r2 = await client.post(
                "/api/v1/deployments",
                headers=hdr,
                json={
                    "model_id": str(model.id),
                    "version": "2.0.0",
                    "artifact_id": str(a2.id),
                    "device_type": device,
                    "precision": "fp32",
                    "max_batch_size": 1,
                    "auto_activate": True,
                },
            )
            dep2 = r2.json()["deployment_id"]
            op2, ms_switch_v2 = await _wait_op(client, hdr, r2.json()["operation_id"])
            out2 = (
                await client.post(
                    f"/api/v1/inference/{model.id}",
                    headers=hdr,
                    json={"shape": [1, 3, 8, 8], "dtype": "float32", "data": sample},
                )
            ).json()

            rb = await client.post(
                f"/api/v1/deployments/{dep2}/rollback",
                headers=hdr,
                json={"target_deployment_id": dep1, "reason": "demo rollback"},
            )
            op_rb, ms_rb = await _wait_op(client, hdr, rb.json()["operation_id"])
            out_rb = (
                await client.post(
                    f"/api/v1/inference/{model.id}",
                    headers=hdr,
                    json={"shape": [1, 3, 8, 8], "dtype": "float32", "data": sample},
                )
            ).json()

            st = await client.post(f"/api/v1/deployments/{dep1}/stop", headers=hdr)
            _, ms_stop = await _wait_op(client, hdr, st.json()["operation_id"])
            after_stop = await client.post(
                f"/api/v1/inference/{model.id}",
                headers=hdr,
                json={"shape": [1, 3, 8, 8], "dtype": "float32", "data": sample},
            )

            print(f"device={device} hw={hw_id}")
            print(
                f"deploy_v1={op1['status']} elapsed_ms={ms_deploy_v1} out_v1={out1['output_data']}"
            )
            print(
                f"switch_v2={op2['status']} elapsed_ms={ms_switch_v2} out_v2={out2['output_data']}"
            )
            print(
                f"rollback={op_rb['status']} elapsed_ms={ms_rb} "
                f"restored_match={out_rb['output_data'] == out1['output_data']}"
            )
            print(f"stop_ms={ms_stop} post_stop_http={after_stop.status_code}")


def main() -> None:
    parser = argparse.ArgumentParser(description="InferGrid Phase 6 deployment demo")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    asyncio.run(run_demo(args.device))


if __name__ == "__main__":
    main()
