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
                description="Phase 6 live deployment demonstration model",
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
            p1.write_bytes(_make_weights(101))
            p2.write_bytes(_make_weights(202))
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
            for ver in (v1, v2):
                await reg.transition_version_status(
                    version_id=ver.id, target=VersionStatus.VALIDATING
                )
                await reg.transition_version_status(version_id=ver.id, target=VersionStatus.READY)
            for art in (a1, a2):
                await reg.record_validation_evidence(
                    artifact=art,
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
            rate_limit_login_per_min=100,
            rate_limit_api_per_min=500,
            rate_limit_inference_per_min=500,
        )
        sample = [0.2] * (3 * 8 * 8)

        app = create_app(settings)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://demo"
            ) as client,
        ):
            r_tok = await client.post("/api/v1/auth/login", json={"email": email, "password": pw})
            r_tok.raise_for_status()
            tok = r_tok.json()["access_token"]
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
            r1.raise_for_status()
            dep1 = r1.json()["deployment_id"]
            op1, ms_deploy_v1 = await _wait_op(client, hdr, r1.json()["operation_id"])
            evs1 = (await client.get(f"/api/v1/deployments/{dep1}/events", headers=hdr)).json()
            ready_ev = next((e for e in evs1 if e["event_type"] == "deployment.ready"), None)
            out1_r = await client.post(
                f"/api/v1/inference/{model.id}",
                headers=hdr,
                json={"shape": [1, 3, 8, 8], "dtype": "float32", "data": sample},
            )
            out1_r.raise_for_status()
            out1 = out1_r.json()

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
            r2.raise_for_status()
            dep2 = r2.json()["deployment_id"]
            op2, ms_switch_v2 = await _wait_op(client, hdr, r2.json()["operation_id"])
            out2 = (
                await client.post(
                    f"/api/v1/inference/{model.id}",
                    headers=hdr,
                    json={"shape": [1, 3, 8, 8], "dtype": "float32", "data": sample},
                )
            ).json()

            dep1_after_switch = (
                await client.get(f"/api/v1/deployments/{dep1}", headers=hdr)
            ).json()["observed_state"]

            rb = await client.post(
                f"/api/v1/deployments/{dep2}/rollback",
                headers=hdr,
                json={"target_deployment_id": dep1, "reason": "demo rollback"},
            )
            rb.raise_for_status()
            op_rb, ms_rb = await _wait_op(client, hdr, rb.json()["operation_id"])
            out_rb = (
                await client.post(
                    f"/api/v1/inference/{model.id}",
                    headers=hdr,
                    json={"shape": [1, 3, 8, 8], "dtype": "float32", "data": sample},
                )
            ).json()

        # Measure real restart recovery of desired ACTIVE dep1 across fresh app + worker
        t_rec0 = time.perf_counter()
        app2 = create_app(settings)
        async with (
            app2.router.lifespan_context(app2),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app2), base_url="http://demo"
            ) as client2,
        ):
            ms_rec = round((time.perf_counter() - t_rec0) * 1000.0, 2)
            tok2 = (
                await client2.post("/api/v1/auth/login", json={"email": email, "password": pw})
            ).json()["access_token"]
            hdr2 = {"Authorization": f"Bearer {tok2}"}
            out_rec = (
                await client2.post(
                    f"/api/v1/inference/{model.id}",
                    headers=hdr2,
                    json={"shape": [1, 3, 8, 8], "dtype": "float32", "data": sample},
                )
            ).json()

            st = await client2.post(f"/api/v1/deployments/{dep1}/stop", headers=hdr2)
            st.raise_for_status()
            _, ms_stop = await _wait_op(client2, hdr2, st.json()["operation_id"])
            after_stop = await client2.post(
                f"/api/v1/inference/{model.id}",
                headers=hdr2,
                json={"shape": [1, 3, 8, 8], "dtype": "float32", "data": sample},
            )

        # Clean up disposable demo DB rows
        from sqlalchemy import text

        eng_clean = create_engine_from_settings(DatabaseSettings(database_url=db_url))
        async with eng_clean.begin() as conn:
            await conn.execute(
                text("DELETE FROM model_routing WHERE model_id = :mid"), {"mid": model.id}
            )
            await conn.execute(
                text("DELETE FROM deployments WHERE model_id = :mid"), {"mid": model.id}
            )
            await conn.execute(
                text("DELETE FROM validation_records WHERE artifact_id IN (:a1, :a2)"),
                {"a1": a1.id, "a2": a2.id},
            )
            await conn.execute(
                text("DELETE FROM model_artifacts WHERE model_version_id IN (:v1, :v2)"),
                {"v1": v1.id, "v2": v2.id},
            )
            await conn.execute(
                text("DELETE FROM model_versions WHERE model_id = :mid"), {"mid": model.id}
            )
            await conn.execute(text("DELETE FROM models WHERE id = :mid"), {"mid": model.id})
            await conn.execute(text("DELETE FROM users WHERE email = :e"), {"e": email})
        await eng_clean.dispose()

        ready_meta = ready_ev["metadata"] if ready_ev else {}
        print(f"=== DEMO SUMMARY ({device}) ===")
        print(f"device={device} hw={hw_id} torch={torch_ver}")
        print(
            f"deploy_v1={op1['status']} elapsed_ms={ms_deploy_v1} "
            f"load_ms={ready_meta.get('load_duration_ms')} "
            f"warmup_ms={ready_meta.get('warmup_duration_ms')} "
            f"infer_ms={out1['timing']['runtime_total_ms']}"
        )
        print(
            f"switch_v2={op2['status']} elapsed_ms={ms_switch_v2} "
            f"v1_state_after={dep1_after_switch} "
            f"output_changed={out2['output_data'] != out1['output_data']} "
            f"infer_v2_ms={out2['timing']['runtime_total_ms']}"
        )
        print(
            f"rollback={op_rb['status']} elapsed_ms={ms_rb} "
            f"restored_match={out_rb['output_data'] == out1['output_data']}"
        )
        print(
            f"restart_recovery_ms={ms_rec} "
            f"recovered_match={out_rec['output_data'] == out1['output_data']}"
        )
        print(f"stop_ms={ms_stop} post_stop_http={after_stop.status_code}")


def main() -> None:
    parser = argparse.ArgumentParser(description="InferGrid Phase 6 deployment demo")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    asyncio.run(run_demo(args.device))


if __name__ == "__main__":
    main()
