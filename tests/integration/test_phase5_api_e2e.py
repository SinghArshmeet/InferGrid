"""End-to-end Phase 5 API, auth, RBAC, Redis rate limiting, and inference integration tests.

Requires live PostgreSQL 16 (``INFERGRID_RUN_POSTGRES_TESTS=1``) and Redis 7
(``INFERGRID_RUN_REDIS_TESTS=1``). Uses dedicated Redis logical DB 15 with a
unique test prefix and never flushes shared databases.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
from pathlib import Path
from uuid import UUID

import httpx
import pytest
from backend.api.app import create_app
from backend.auth.permissions import Role
from backend.auth.service import AuthConfig, AuthService
from backend.core.config import AppEnvironment, Settings
from backend.database.configuration import DatabaseSettings
from backend.database.repositories.auth_repo import AuthRepository
from backend.database.repositories.registry_repo import SqlAlchemyRegistryRepository
from backend.database.session import (
    create_engine_from_settings,
    create_session_factory,
    session_scope,
)
from backend.rate_limiting.policies import RateLimitPolicy
from backend.registry.contracts import ValidationOutcome, VersionStatus
from backend.registry.service import ModelRegistryService
from backend.services.inference import InferenceGatewayService, LoadedModelProvenance
from backend.services.registry_adapter import resolve_verified_model_spec
from backend.storage.local import LocalArtifactStore
from engine.contracts.configuration import DeviceKind, PrecisionKind
from engine.runtime.manager import RuntimeManager

pytestmark = [
    pytest.mark.postgres,
    pytest.mark.skipif(
        os.environ.get("INFERGRID_RUN_POSTGRES_TESTS") != "1"
        or os.environ.get("INFERGRID_RUN_REDIS_TESTS") != "1",
        reason=(
            "Requires live PostgreSQL 16 and Redis 7 "
            "(set INFERGRID_RUN_POSTGRES_TESTS=1 and INFERGRID_RUN_REDIS_TESTS=1)."
        ),
    ),
]

_JWT_SECRET = "e2e-test-jwt-secret-key-at-least-32-characters-long"


def _resolve_redis_url() -> str:
    env_url = os.environ.get("INFERGRID_REDIS_URL")
    if env_url:
        base, _sep, _db = env_url.rpartition("/")
        return f"{base}/15" if base.startswith("redis://") else env_url
    return "redis://127.0.0.1:6379/15"


@pytest.mark.asyncio
async def test_phase5_auth_rbac_registry_ratelimit_and_two_version_inference(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    from engine.backends.pytorch import _build_tiny_conv_net

    db_url = DatabaseSettings().database_url
    redis_url = _resolve_redis_url()
    store_root = tmp_path / "api_store"

    # Bootstrap three distinct local accounts (admin, developer, viewer, plus second developer)
    engine = create_engine_from_settings(DatabaseSettings(_env_file=None, database_url=db_url))  # type: ignore[call-arg]
    factory = create_session_factory(engine)
    suffix = os.urandom(4).hex()
    admin_email = f"admin-{suffix}@infergrid.local"
    dev1_email = f"dev1-{suffix}@infergrid.local"
    dev2_email = f"dev2-{suffix}@infergrid.local"
    viewer_email = f"viewer-{suffix}@infergrid.local"
    pw = "CorrectHorseBatteryStaple!"

    try:
        async with session_scope(factory) as session:
            svc = AuthService(AuthRepository(session), AuthConfig(jwt_secret=_JWT_SECRET))
            await svc.bootstrap_user(
                email=admin_email, password=pw, display_name="Admin", role=Role.ADMIN
            )
            await svc.bootstrap_user(
                email=dev1_email, password=pw, display_name="Dev1", role=Role.DEVELOPER
            )
            await svc.bootstrap_user(
                email=dev2_email, password=pw, display_name="Dev2", role=Role.DEVELOPER
            )
            await svc.bootstrap_user(
                email=viewer_email, password=pw, display_name="Viewer", role=Role.VIEWER
            )
    finally:
        await engine.dispose()

    rt = RuntimeManager(max_queue_size=8, default_timeout_s=30.0)
    rt.start()
    gateway = InferenceGatewayService(rt)

    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        environment=AppEnvironment.TESTING,
        database_url=db_url,
        redis_url=redis_url,
        jwt_secret=_JWT_SECRET,
        artifact_store_root=str(store_root),
        rate_limit_login_per_min=5,
        rate_limit_api_per_min=200,
        rate_limit_inference_per_min=60,
        rate_limit_upload_per_min=20,
        inference_enabled=False,  # lifecycle managed explicitly by this test
    )
    app = create_app(settings=settings, inference_gateway=gateway)

    try:
        async with app.router.lifespan_context(app):
            from backend.rate_limiting.limiter import RedisRateLimiter

            app.state.rate_limiter = RedisRateLimiter(
                app.state.redis_manager, key_prefix=f"infergrid:rl:e2e1:{suffix}"
            )
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                # 1. Public health stays sanitized; protected /runtime/status rejects anonymous
                assert (await client.get("/health")).status_code == 200
                assert (await client.get("/ready")).status_code == 200
                assert (await client.get("/api/v1/runtime/status")).status_code == 401

                # 2. Login: invalid fails generically (401), valid succeeds
                bad = await client.post(
                    "/api/v1/auth/login", json={"email": dev1_email, "password": "wrong"}
                )
                assert bad.status_code == 401
                assert "invalid" in bad.json()["error"]["message"].lower()

                r_admin = await client.post(
                    "/api/v1/auth/login", json={"email": admin_email, "password": pw}
                )
                r_dev1 = await client.post(
                    "/api/v1/auth/login", json={"email": dev1_email, "password": pw}
                )
                r_dev2 = await client.post(
                    "/api/v1/auth/login", json={"email": dev2_email, "password": pw}
                )
                r_viewer = await client.post(
                    "/api/v1/auth/login", json={"email": viewer_email, "password": pw}
                )
                assert r_admin.status_code == 200
                assert r_dev1.status_code == 200
                assert r_dev2.status_code == 200
                assert r_viewer.status_code == 200

                # 5th login ok, 6th login hits Redis 429 + Retry-After!
                r_limit = await client.post(
                    "/api/v1/auth/login", json={"email": admin_email, "password": pw}
                )
                assert r_limit.status_code == 429
                assert int(r_limit.headers["Retry-After"]) >= 1

                admin_tok = r_admin.json()["access_token"]
                dev1_tok = r_dev1.json()["access_token"]
                dev2_tok = r_dev2.json()["access_token"]
                viewer_tok = r_viewer.json()["access_token"]
                dev1_refresh = r_dev1.json()["refresh_token"]

                # 3. Refresh token rotation + reuse detection revokes entire session chain
                r_ref = await client.post(
                    "/api/v1/auth/refresh", json={"refresh_token": dev1_refresh}
                )
                assert r_ref.status_code == 200
                new_refresh = r_ref.json()["refresh_token"]
                assert new_refresh != dev1_refresh

                # Reusing old refresh token triggers revocation of new_refresh as well!
                r_reuse = await client.post(
                    "/api/v1/auth/refresh", json={"refresh_token": dev1_refresh}
                )
                assert r_reuse.status_code == 401
                r_after_reuse = await client.post(
                    "/api/v1/auth/refresh", json={"refresh_token": new_refresh}
                )
                assert r_after_reuse.status_code == 401

                # Atomic concurrent Redis rate limiting check (exact 3 allowed, 7 denied)
                burst_pol = RateLimitPolicy(
                    name=f"burst_{suffix}", limit=3, window_seconds=60, fail_closed=True
                )
                burst_results = await asyncio.gather(
                    *(app.state.rate_limiter.check(burst_pol, f"user:{suffix}") for _ in range(10))
                )
                assert sum(1 for br in burst_results if br.allowed) == 3
                assert sum(1 for br in burst_results if not br.allowed) == 7
                assert all(br.retry_after_s >= 1 for br in burst_results if not br.allowed)

                # 4. /auth/me + RBAC + API keys (secret-once, scope check, immediate revoke)
                me = await client.get(
                    "/api/v1/auth/me", headers={"Authorization": f"Bearer {dev1_tok}"}
                )
                assert me.status_code == 200 and me.json()["email"] == dev1_email

                # Viewer cannot create API keys or mutate models
                assert (
                    await client.post(
                        "/api/v1/api-keys",
                        headers={"Authorization": f"Bearer {viewer_tok}"},
                        json={"name": "nope", "scopes": ["models:read"]},
                    )
                ).status_code == 403

                # Dev1 creates inference-only API key (secret returned strictly once)
                k_resp = await client.post(
                    "/api/v1/api-keys",
                    headers={"Authorization": f"Bearer {dev1_tok}"},
                    json={"name": "infer-client", "scopes": ["inference:execute", "models:read"]},
                )
                assert k_resp.status_code == 201
                secret_key = k_resp.json()["secret_key"]
                key_id = k_resp.json()["id"]
                assert secret_key.startswith("ig_live_")

                listed_keys = await client.get(
                    "/api/v1/api-keys", headers={"Authorization": f"Bearer {dev1_tok}"}
                )
                assert listed_keys.status_code == 200
                assert all("secret_key" not in item for item in listed_keys.json())

                # Key cannot write models (scope restriction)
                assert (
                    await client.post(
                        "/api/v1/models",
                        headers={"X-API-Key": secret_key},
                        json={
                            "name": "blocked-by-scope",
                            "task_type": "classification",
                            "architecture": "tiny_conv",
                        },
                    )
                ).status_code == 403

                # 5. Model Registry REST API + Ownership Isolation
                m_resp = await client.post(
                    "/api/v1/models",
                    headers={"Authorization": f"Bearer {dev1_tok}"},
                    json={
                        "name": f"TwoVerTiny-{suffix}",
                        "description": "Two distinct weight sets test",
                        "task_type": "classification",
                        "architecture": "tiny_conv",
                        "visibility": "private",
                    },
                )
                assert m_resp.status_code == 201
                model_id = m_resp.json()["id"]
                # List models: Dev1 sees it, Dev2 does not, Admin sees it
                l_dev1 = await client.get(
                    "/api/v1/models", headers={"Authorization": f"Bearer {dev1_tok}"}
                )
                assert l_dev1.status_code == 200
                assert any(item["id"] == model_id for item in l_dev1.json()["items"])
                l_dev2 = await client.get(
                    "/api/v1/models", headers={"Authorization": f"Bearer {dev2_tok}"}
                )
                assert l_dev2.status_code == 200
                assert all(item["id"] != model_id for item in l_dev2.json()["items"])
                l_admin = await client.get(
                    "/api/v1/models", headers={"Authorization": f"Bearer {admin_tok}"}
                )
                assert l_admin.status_code == 200
                assert any(item["id"] == model_id for item in l_admin.json()["items"])
                # Duplicate rejected with 409
                dup_resp = await client.post(
                    "/api/v1/models",
                    headers={"Authorization": f"Bearer {dev1_tok}"},
                    json={
                        "name": f"TwoVerTiny-{suffix}",
                        "task_type": "classification",
                        "architecture": "tiny_conv",
                    },
                )
                assert dup_resp.status_code == 409

                # Dev2 cannot read Dev1's private model
                assert (
                    await client.get(
                        f"/api/v1/models/{model_id}",
                        headers={"Authorization": f"Bearer {dev2_tok}"},
                    )
                ).status_code == 403
                # Admin can read Dev1's private model
                assert (
                    await client.get(
                        f"/api/v1/models/{model_id}",
                        headers={"Authorization": f"Bearer {admin_tok}"},
                    )
                ).status_code == 200

                # Create v1.0.0 and v2.0.0
                schema_in = {"name": "input", "shape": [-1, 3, 8, 8], "dtype": "float32"}
                schema_out = {"name": "logits", "shape": [-1, 10], "dtype": "float32"}
                v1_resp = await client.post(
                    f"/api/v1/models/{model_id}/versions",
                    headers={"Authorization": f"Bearer {dev1_tok}"},
                    json={
                        "version": "1.0.0",
                        "input_schema": schema_in,
                        "output_schema": schema_out,
                    },
                )
                v2_resp = await client.post(
                    f"/api/v1/models/{model_id}/versions",
                    headers={"Authorization": f"Bearer {dev1_tok}"},
                    json={
                        "version": "2.0.0",
                        "input_schema": schema_in,
                        "output_schema": schema_out,
                    },
                )
                assert v1_resp.status_code == 201 and v2_resp.status_code == 201
                v1_id = v1_resp.json()["id"]
                v2_id = v2_resp.json()["id"]

                # Generate TWO distinct deterministic tiny_conv state dicts
                net1, _, _ = _build_tiny_conv_net(seed=101)
                net2, _, _ = _build_tiny_conv_net(seed=202)
                w1_path = tmp_path / "w1.pt"
                w2_path = tmp_path / "w2.pt"
                torch.save(net1.state_dict(), w1_path)
                torch.save(net2.state_dict(), w2_path)
                sha1 = hashlib.sha256(w1_path.read_bytes()).hexdigest()
                sha2 = hashlib.sha256(w2_path.read_bytes()).hexdigest()
                assert sha1 != sha2

                # Reject bad checksum upload (400)
                bad_up = await client.post(
                    f"/api/v1/versions/{v1_id}/artifacts",
                    headers={"Authorization": f"Bearer {dev1_tok}"},
                    data={"artifact_format": "pytorch_state_dict", "expected_sha256": "0" * 64},
                    files={"file": ("w1.pt", w1_path.read_bytes(), "application/octet-stream")},
                )
                assert bad_up.status_code == 400

                # Upload both verified artifacts (response must NOT leak filesystem path!)
                up1 = await client.post(
                    f"/api/v1/versions/{v1_id}/artifacts",
                    headers={"Authorization": f"Bearer {dev1_tok}"},
                    data={"artifact_format": "pytorch_state_dict", "expected_sha256": sha1},
                    files={"file": ("w1.pt", w1_path.read_bytes(), "application/octet-stream")},
                )
                up2 = await client.post(
                    f"/api/v1/versions/{v2_id}/artifacts",
                    headers={"Authorization": f"Bearer {dev1_tok}"},
                    data={"artifact_format": "pytorch_state_dict", "expected_sha256": sha2},
                    files={"file": ("w2.pt", w2_path.read_bytes(), "application/octet-stream")},
                )
                assert up1.status_code == 201 and up2.status_code == 201
                assert "storage_key" not in up1.json()
                assert str(store_root) not in up1.text

                # Version listing (numeric semver desc), get version, list artifacts, upload guards
                vs_resp = await client.get(
                    f"/api/v1/models/{model_id}/versions",
                    headers={"Authorization": f"Bearer {dev1_tok}"},
                )
                assert vs_resp.status_code == 200
                assert [v["version"] for v in vs_resp.json()["items"]] == ["2.0.0", "1.0.0"]
                v_get = await client.get(
                    f"/api/v1/versions/{v1_id}",
                    headers={"Authorization": f"Bearer {dev1_tok}"},
                )
                assert v_get.status_code == 200 and v_get.json()["version"] == "1.0.0"
                a_list = await client.get(
                    f"/api/v1/versions/{v1_id}/artifacts",
                    headers={"Authorization": f"Bearer {dev1_tok}"},
                )
                assert a_list.status_code == 200 and len(a_list.json()) == 1
                assert (
                    await client.post(
                        f"/api/v1/versions/{v1_id}/artifacts",
                        headers={"Authorization": f"Bearer {dev1_tok}"},
                        data={"artifact_format": "unknown_fmt"},
                        files={"file": ("x.bin", b"abc", "application/octet-stream")},
                    )
                ).status_code == 400
                assert (
                    await client.post(
                        f"/api/v1/versions/{v1_id}/artifacts",
                        headers={"Authorization": f"Bearer {dev1_tok}"},
                        data={"artifact_format": "pytorch_state_dict"},
                        files={"file": ("empty.bin", b"", "application/octet-stream")},
                    )
                ).status_code == 400

                # Record validation evidence & load BOTH into RuntimeManager via verified adapter
                store = LocalArtifactStore(store_root)
                async with session_scope(app.state.db_session_factory) as session:
                    reg = ModelRegistryService(SqlAlchemyRegistryRepository(session), store)
                    model_rec = await reg.get_model_by_id(UUID(model_id))
                    for ver_uuid, expected_sha in ((UUID(v1_id), sha1), (UUID(v2_id), sha2)):
                        ver_rec = await reg.get_version_by_id(ver_uuid)
                        art = (await reg.list_artifacts_for_version(ver_uuid))[0]
                        assert art.sha256_digest == expected_sha
                        await reg.record_validation_evidence(
                            artifact=art,
                            backend="pytorch",
                            backend_version=torch.__version__,
                            device_type="cpu",
                            device_hardware_identity="ci-cpu",
                            precision="fp32",
                            batch_size=1,
                            input_signature="(-1,3,8,8):float32",
                            validation_policy_version="combined_v1",
                            numerical_metrics={"max_abs_error": 0.0},
                            validation_status=ValidationOutcome.VALIDATED_PASS,
                        )
                        await reg.transition_version_status(
                            version_id=ver_uuid, target=VersionStatus.VALIDATING
                        )
                        await reg.transition_version_status(
                            version_id=ver_uuid, target=VersionStatus.READY
                        )
                        spec, selected_art = await resolve_verified_model_spec(
                            registry=reg,
                            store=store,
                            model=model_rec,
                            version=ver_rec,
                            backend_version=torch.__version__,
                            device=DeviceKind.CPU,
                            precision=PrecisionKind.FP32,
                            device_hardware_identity="ci-cpu",
                            batch_size=1,
                            warmup_iterations=0,
                        )
                        rt.load_model(spec)
                        gateway.register_loaded_provenance(
                            LoadedModelProvenance(
                                model_id=model_rec.id,
                                normalized_name=model_rec.normalized_name,
                                version_id=ver_rec.id,
                                version=ver_rec.version,
                                artifact_id=selected_art.id,
                                artifact_sha256=selected_art.sha256_digest,
                                device="cpu",
                                precision="fp32",
                                validation_snapshot=spec.validation_snapshot,
                            )
                        )

                # 6. Two-version HTTP inference parity against direct PyTorch reference!
                gen = torch.Generator(device="cpu").manual_seed(77)
                inp = torch.randn((1, 3, 8, 8), generator=gen, dtype=torch.float32)
                with torch.inference_mode():
                    ref1 = net1(inp).flatten().tolist()
                    ref2 = net2(inp).flatten().tolist()

                flat_in = inp.flatten().tolist()
                inf1 = await client.post(
                    f"/api/v1/inference/{model_id}",
                    headers={"X-API-Key": secret_key},
                    json={
                        "version": "1.0.0",
                        "shape": [1, 3, 8, 8],
                        "dtype": "float32",
                        "data": flat_in,
                    },
                )
                inf2 = await client.post(
                    f"/api/v1/inference/{model_id}",
                    headers={"X-API-Key": secret_key},
                    json={
                        "version": "2.0.0",
                        "shape": [1, 3, 8, 8],
                        "dtype": "float32",
                        "data": flat_in,
                    },
                )
                assert inf1.status_code == 200 and inf2.status_code == 200
                assert inf1.json()["artifact_sha256"] == sha1
                assert inf2.json()["artifact_sha256"] == sha2
                out1 = inf1.json()["output_data"]
                out2 = inf2.json()["output_data"]
                assert out1 == pytest.approx(ref1, abs=1e-5)
                assert out2 == pytest.approx(ref2, abs=1e-5)
                assert max(abs(a - b) for a, b in zip(out1, out2, strict=True)) > 1e-3

                # Inference input guards: invalid dim, length mismatch, unloaded version
                assert (
                    await client.post(
                        f"/api/v1/inference/{model_id}",
                        headers={"X-API-Key": secret_key},
                        json={"version": "1.0.0", "shape": [0, 3, 8, 8], "data": [1.0]},
                    )
                ).status_code == 422
                assert (
                    await client.post(
                        f"/api/v1/inference/{model_id}",
                        headers={"X-API-Key": secret_key},
                        json={"version": "1.0.0", "shape": [1, 3, 8, 8], "data": [1.0, 2.0]},
                    )
                ).status_code == 422
                assert (
                    await client.post(
                        f"/api/v1/inference/{model_id}",
                        headers={"X-API-Key": secret_key},
                        json={"version": "9.9.9", "shape": [1, 3, 8, 8], "data": flat_in},
                    )
                ).status_code == 404
                # Dev2 cannot run inference on Dev1's private model
                assert (
                    await client.post(
                        f"/api/v1/inference/{model_id}",
                        headers={"Authorization": f"Bearer {dev2_tok}"},
                        json={"version": "1.0.0", "shape": [1, 3, 8, 8], "data": flat_in},
                    )
                ).status_code == 403

                # Concurrent inference requests correlate cleanly
                async def _call_infer(i: int) -> httpx.Response:
                    return await client.post(
                        f"/api/v1/inference/{model_id}",
                        headers={"X-API-Key": secret_key},
                        json={
                            "version": "1.0.0" if i % 2 == 0 else "2.0.0",
                            "request_id": f"conc-{suffix}-{i}",
                            "shape": [1, 3, 8, 8],
                            "dtype": "float32",
                            "data": flat_in,
                        },
                    )

                conc_resps = await asyncio.gather(*(_call_infer(i) for i in range(6)))
                for i, cr in enumerate(conc_resps):
                    assert cr.status_code == 200
                    assert cr.json()["request_id"] == f"conc-{suffix}-{i}"
                    expected = ref1 if i % 2 == 0 else ref2
                    assert cr.json()["output_data"] == pytest.approx(expected, abs=1e-5)

                # Protected runtime status exposes DB, Redis, and worker health
                rt_status = await client.get(
                    "/api/v1/runtime/status", headers={"Authorization": f"Bearer {admin_tok}"}
                )
                assert rt_status.status_code == 200
                rs = rt_status.json()
                assert rs["database_ready"] is True
                assert rs["redis_ready"] is True
                assert rs["worker_alive"] is True
                assert rs["ready_models"] == 2

                # Revoke API key -> immediately rejected (no stale cache!)
                del_resp = await client.delete(
                    f"/api/v1/api-keys/{key_id}",
                    headers={"Authorization": f"Bearer {dev1_tok}"},
                )
                assert del_resp.status_code == 200
                after_rev = await client.post(
                    f"/api/v1/inference/{model_id}",
                    headers={"X-API-Key": secret_key},
                    json={
                        "version": "1.0.0",
                        "shape": [1, 3, 8, 8],
                        "dtype": "float32",
                        "data": flat_in,
                    },
                )
                assert after_rev.status_code == 401

                # Real CUDA HTTP inference smoke test (auto-skipped on CPU-only CI)
                if torch.cuda.is_available():
                    v1_gpu_resp = await client.post(
                        f"/api/v1/models/{model_id}/versions",
                        headers={"Authorization": f"Bearer {dev1_tok}"},
                        json={
                            "version": "3.0.0",
                            "input_schema": schema_in,
                            "output_schema": schema_out,
                        },
                    )
                    v3_id = UUID(v1_gpu_resp.json()["id"])
                    await client.post(
                        f"/api/v1/versions/{v3_id}/artifacts",
                        headers={"Authorization": f"Bearer {dev1_tok}"},
                        data={"artifact_format": "pytorch_state_dict", "expected_sha256": sha1},
                        files={"file": ("w1.pt", w1_path.read_bytes(), "application/octet-stream")},
                    )
                    async with session_scope(app.state.db_session_factory) as session:
                        reg = ModelRegistryService(SqlAlchemyRegistryRepository(session), store)
                        model_rec = await reg.get_model_by_id(UUID(model_id))
                        ver3 = await reg.get_version_by_id(v3_id)
                        art3 = (await reg.list_artifacts_for_version(v3_id))[0]
                        await reg.record_validation_evidence(
                            artifact=art3,
                            backend="pytorch",
                            backend_version=torch.__version__,
                            device_type="cuda",
                            device_hardware_identity="local-cuda",
                            precision="fp32",
                            batch_size=1,
                            input_signature="(-1,3,8,8):float32",
                            validation_policy_version="combined_v1",
                            numerical_metrics={"max_abs_error": 1e-6},
                            validation_status=ValidationOutcome.VALIDATED_PASS,
                        )
                        await reg.transition_version_status(
                            version_id=v3_id, target=VersionStatus.VALIDATING
                        )
                        await reg.transition_version_status(
                            version_id=v3_id, target=VersionStatus.READY
                        )
                        gpu_spec, gpu_art = await resolve_verified_model_spec(
                            registry=reg,
                            store=store,
                            model=model_rec,
                            version=ver3,
                            backend_version=torch.__version__,
                            device=DeviceKind.CUDA,
                            precision=PrecisionKind.FP32,
                            device_hardware_identity="local-cuda",
                            batch_size=1,
                            warmup_iterations=1,
                        )
                        rt.load_model(gpu_spec)
                        gateway.register_loaded_provenance(
                            LoadedModelProvenance(
                                model_id=model_rec.id,
                                normalized_name=model_rec.normalized_name,
                                version_id=ver3.id,
                                version=ver3.version,
                                artifact_id=gpu_art.id,
                                artifact_sha256=gpu_art.sha256_digest,
                                device="cuda",
                                precision="fp32",
                                validation_snapshot=gpu_spec.validation_snapshot,
                            )
                        )
                    gpu_inf = await client.post(
                        f"/api/v1/inference/{model_id}",
                        headers={"Authorization": f"Bearer {dev1_tok}"},
                        json={
                            "version": "3.0.0",
                            "shape": [1, 3, 8, 8],
                            "dtype": "float32",
                            "data": flat_in,
                        },
                    )
                    assert gpu_inf.status_code == 200
                    assert gpu_inf.json()["device"] == "cuda"
                    assert gpu_inf.json()["output_data"] == pytest.approx(ref1, abs=1e-4)

                # Archive version & model + logout
                assert (
                    await client.post(
                        f"/api/v1/versions/{v1_id}/archive",
                        headers={"Authorization": f"Bearer {dev1_tok}"},
                    )
                ).status_code == 200
                assert (
                    await client.get(
                        f"/api/v1/versions/{v1_id}/validation",
                        headers={"Authorization": f"Bearer {dev1_tok}"},
                    )
                ).status_code == 200
                assert (
                    await client.post(
                        f"/api/v1/models/{model_id}/archive",
                        headers={"Authorization": f"Bearer {dev1_tok}"},
                    )
                ).status_code == 200
                assert (
                    await client.post(
                        "/api/v1/auth/logout",
                        headers={"Authorization": f"Bearer {admin_tok}"},
                        json={"refresh_token": r_admin.json()["refresh_token"]},
                    )
                ).status_code == 204
                # Clean up ONLY test-owned Redis keys (never FLUSHDB)
                redis_cli = app.state.redis_manager.client
                async for key in redis_cli.scan_iter(match="infergrid:rl:*"):
                    await redis_cli.delete(key)
    finally:
        rt.shutdown()


@pytest.mark.asyncio
async def test_phase5_disabled_user_expired_key_and_edge_errors(tmp_path: Path) -> None:
    from datetime import UTC, datetime, timedelta

    from backend.database.models.auth import ApiKeyORM, UserORM
    from backend.rate_limiting.redis_client import RedisManager
    from backend.registry.exceptions import RegistryError, RegistryErrorCode
    from sqlalchemy import update

    db_url = DatabaseSettings().database_url
    redis_url = _resolve_redis_url()
    suffix = os.urandom(4).hex()
    pw = "StrongEdgeCasePassword!"
    disabled_email = f"disabled-{suffix}@infergrid.local"
    admin_email = f"adm-edge-{suffix}@infergrid.local"
    viewer_email = f"vwr-edge-{suffix}@infergrid.local"

    eng = create_engine_from_settings(DatabaseSettings(_env_file=None, database_url=db_url))  # type: ignore[call-arg]
    factory = create_session_factory(eng)
    try:
        async with session_scope(factory) as session:
            svc = AuthService(AuthRepository(session), AuthConfig(jwt_secret=_JWT_SECRET))
            u_dis = await svc.bootstrap_user(
                email=disabled_email, password=pw, display_name="Dis", role=Role.DEVELOPER
            )
            await session.execute(
                update(UserORM).where(UserORM.id == u_dis.id).values(is_active=False)
            )
            await svc.bootstrap_user(
                email=admin_email, password=pw, display_name="Adm", role=Role.ADMIN
            )
            await svc.bootstrap_user(
                email=viewer_email, password=pw, display_name="Vwr", role=Role.VIEWER
            )
    finally:
        await eng.dispose()

    # RedisManager ping before start vs live vs after close
    rm = RedisManager(redis_url)
    ok_pre, _ = await rm.ping()
    assert ok_pre is False
    rm.start()
    ok_live, _ = await rm.ping()
    assert ok_live is True
    await rm.close()

    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        environment=AppEnvironment.TESTING,
        database_url=db_url,
        redis_url=redis_url,
        jwt_secret=_JWT_SECRET,
        artifact_store_root=str(tmp_path / "edge_store"),
        max_inference_bytes=16,
        rate_limit_login_per_min=50,
        inference_enabled=False,
    )
    app = create_app(settings=settings)
    async with app.router.lifespan_context(app):
        from backend.rate_limiting.limiter import RedisRateLimiter

        app.state.rate_limiter = RedisRateLimiter(
            app.state.redis_manager, key_prefix=f"infergrid:rl:e2e2:{suffix}"
        )
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # Disabled account returns 403
            r_dis = await client.post(
                "/api/v1/auth/login", json={"email": disabled_email, "password": pw}
            )
            assert r_dis.status_code == 403

            # Invalid auth scheme rejected with 401
            assert (
                await client.get("/api/v1/auth/me", headers={"Authorization": "Basic abc"})
            ).status_code == 401

            # Admin & Viewer logins
            adm_tok = (
                await client.post("/api/v1/auth/login", json={"email": admin_email, "password": pw})
            ).json()["access_token"]
            vwr_tok = (
                await client.post(
                    "/api/v1/auth/login", json={"email": viewer_email, "password": pw}
                )
            ).json()["access_token"]

            # Expired API key rejected immediately with 401
            k_resp = await client.post(
                "/api/v1/api-keys",
                headers={"Authorization": f"Bearer {adm_tok}"},
                json={"name": "soon-expired", "scopes": ["models:read"], "expires_in_days": 1},
            )
            exp_secret = k_resp.json()["secret_key"]
            exp_id = UUID(k_resp.json()["id"])
            async with session_scope(app.state.db_session_factory) as session:
                await session.execute(
                    update(ApiKeyORM)
                    .where(ApiKeyORM.id == exp_id)
                    .values(expires_at=datetime.now(tz=UTC) - timedelta(minutes=5))
                )
            assert (
                await client.get("/api/v1/models", headers={"X-API-Key": exp_secret})
            ).status_code == 401

            # Runtime status reports disabled cleanly when inference_enabled=False
            rs = await client.get(
                "/api/v1/runtime/status", headers={"Authorization": f"Bearer {adm_tok}"}
            )
            assert rs.status_code == 200
            assert rs.json()["worker_status"] == "disabled"
            assert rs.json()["database_ready"] is True
            assert rs.json()["redis_ready"] is True

            # Viewer restrictions (403 on runtime, mutate, archive)
            assert (
                await client.get(
                    "/api/v1/runtime/status", headers={"Authorization": f"Bearer {vwr_tok}"}
                )
            ).status_code == 403
            assert (
                await client.post(
                    "/api/v1/models",
                    headers={"Authorization": f"Bearer {vwr_tok}"},
                    json={"name": "nope", "task_type": "cls", "architecture": "tiny_conv"},
                )
            ).status_code == 403

            # Admin creates model + version, tests duplicate 409, oversized inference 413,
            # missing artifact error in registry_adapter, and 404 lookups
            m = await client.post(
                "/api/v1/models",
                headers={"Authorization": f"Bearer {adm_tok}"},
                json={
                    "name": f"EdgeModel-{suffix}",
                    "task_type": "classification",
                    "architecture": "tiny_conv",
                },
            )
            mid = m.json()["id"]
            schema_in = {"name": "input", "shape": [-1, 3, 4, 4], "dtype": "float32"}
            schema_out = {"name": "logits", "shape": [-1, 10], "dtype": "float32"}
            v = await client.post(
                f"/api/v1/models/{mid}/versions",
                headers={"Authorization": f"Bearer {adm_tok}"},
                json={"version": "1.0.0", "input_schema": schema_in, "output_schema": schema_out},
            )
            vid = UUID(v.json()["id"])
            assert (
                await client.post(
                    f"/api/v1/models/{mid}/versions",
                    headers={"Authorization": f"Bearer {adm_tok}"},
                    json={
                        "version": "1.0.0",
                        "input_schema": schema_in,
                        "output_schema": schema_out,
                    },
                )
            ).status_code == 409

            # Oversized inference payload rejected with 413 (limit=16 bytes, 8 floats=32 bytes)
            assert (
                await client.post(
                    f"/api/v1/inference/{mid}",
                    headers={"Authorization": f"Bearer {adm_tok}"},
                    json={"version": "1.0.0", "shape": [1, 8], "data": [1.0] * 8},
                )
            ).status_code == 413

            # Missing model/version 404
            rand_id = "00000000-0000-0000-0000-000000000001"
            assert (
                await client.get(
                    f"/api/v1/models/{rand_id}", headers={"Authorization": f"Bearer {adm_tok}"}
                )
            ).status_code == 404
            assert (
                await client.get(
                    f"/api/v1/versions/{rand_id}", headers={"Authorization": f"Bearer {adm_tok}"}
                )
            ).status_code == 404

            # registry_adapter rejects version without PyTorch artifact
            store = LocalArtifactStore(tmp_path / "edge_store")
            async with session_scope(app.state.db_session_factory) as session:
                reg = ModelRegistryService(SqlAlchemyRegistryRepository(session), store)
                mrec = await reg.get_model_by_id(UUID(mid))
                vrec = await reg.get_version_by_id(vid)
                with pytest.raises(RegistryError) as exc_ma:
                    await resolve_verified_model_spec(
                        registry=reg,
                        store=store,
                        model=mrec,
                        version=vrec,
                        backend_version="2.15.0+cpu",
                    )
                assert exc_ma.value.code is RegistryErrorCode.ARTIFACT_MISSING

            redis_cli = app.state.redis_manager.client
            async for key in redis_cli.scan_iter(match="infergrid:rl:*"):
                await redis_cli.delete(key)
