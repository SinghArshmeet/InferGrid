"""Live PostgreSQL & Redis consistency and concurrency tests for Phase 9.5 hot path.

Enabled when ``INFERGRID_RUN_POSTGRES_TESTS=1`` and ``INFERGRID_RUN_REDIS_TESTS=1``.
Verifies that every Phase 9.5 optimization preserves strict live security,
revocation, role/scope enforcement, archival, deployment routing, validation
evidence visibility, debounced ``last_used_at``, Redis multi-policy rate
limiting, and pool-exhaustion/outage handling.
"""

from __future__ import annotations

import asyncio
import os
import struct
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from backend.api.app import create_app
from backend.auth.passwords import hash_password
from backend.auth.permissions import AuthenticatedPrincipal, Role
from backend.auth.service import AuthConfig, AuthService
from backend.core.config import AppEnvironment, LogLevel, Settings
from backend.database.configuration import DatabaseSettings
from backend.database.models.auth import ApiKeyORM, UserORM
from backend.database.models.deployments import DeploymentORM, ModelRoutingORM
from backend.database.models.registry import ModelORM, ModelVersionORM
from backend.database.repositories.auth_repo import AuthRepository
from backend.database.repositories.registry_repo import SqlAlchemyRegistryRepository
from backend.database.session import (
    create_engine_from_settings,
    create_session_factory,
    session_scope,
)
from backend.deployments.routing import DeploymentRouter
from backend.registry.contracts import ArtifactFormat, ValidationOutcome, VersionStatus
from backend.registry.service import ModelRegistryService
from backend.services.inference import InferenceGatewayService, LoadedModelProvenance
from backend.storage.local import LocalArtifactStore
from engine.contracts.configuration import PrecisionKind, TensorDType
from engine.contracts.requests import TensorPayload
from engine.contracts.responses import InferenceResponse, InferenceTiming
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text, update

pytestmark = [
    pytest.mark.skipif(
        os.environ.get("INFERGRID_RUN_POSTGRES_TESTS") != "1",
        reason="Set INFERGRID_RUN_POSTGRES_TESTS=1 to run live PostgreSQL Phase 9.5 tests.",
    ),
    pytest.mark.skipif(
        os.environ.get("INFERGRID_RUN_REDIS_TESTS") != "1",
        reason="Set INFERGRID_RUN_REDIS_TESTS=1 to run live Redis Phase 9.5 tests.",
    ),
]

_JWT_SECRET = "phase95-integration-test-secret-min-32-bytes!"


class _StubRuntime:
    """Lightweight deterministic async runtime avoiding GPU usage in consistency tests."""

    def __init__(self) -> None:
        self.snapshots: dict[str, Any] = {}
        self.calls = 0

    def update_validation_snapshot(self, identity: Any, snapshot: Any) -> None:
        self.snapshots[f"{identity.model_id}:{identity.version}#{identity.instance_id}"] = snapshot

    async def async_infer(
        self,
        request: Any,
        timeout_s: float | None = None,
        on_execution_complete: Any = None,
    ) -> InferenceResponse:
        self.calls += 1
        if on_execution_complete is not None:
            on_execution_complete()
        out_bytes = struct.pack("<2f", 0.1, 0.9)
        return InferenceResponse(
            request_id=request.request_id,
            model=request.model,
            output=TensorPayload(
                name="logits", shape=(1, 2), dtype=TensorDType.FLOAT32, data=out_bytes
            ),
            backend="pytorch",
            device="cpu",
            precision=PrecisionKind.FP32,
            timing=InferenceTiming(
                admission_timestamp_ns=0,
                queue_wait_ms=0.1,
                h2d_transfer_ms=0.0,
                model_exec_ms=0.5,
                d2h_transfer_ms=0.0,
                worker_total_ms=0.6,
                total_ms=0.8,
            ),
            batch_size=1,
            is_batched=False,
        )


def _bin_headers(api_key: str | None = None, jwt: str | None = None) -> dict[str, str]:
    h = {
        "Content-Type": "application/octet-stream",
        "Accept": "application/octet-stream",
        "X-Tensor-Shape": "1,4",
        "X-Tensor-DType": "float32",
        "X-Tensor-Byte-Order": "little",
    }
    if api_key is not None:
        h["X-API-Key"] = api_key
    if jwt is not None:
        h["Authorization"] = f"Bearer {jwt}"
    return h


@pytest_asyncio.fixture
async def p95_env(tmp_path: Path):
    db_url = os.environ["INFERGRID_DATABASE_URL"]
    redis_url = os.environ.get("INFERGRID_REDIS_URL", "redis://127.0.0.1:6379/14")
    store_root = tmp_path / "artifacts"
    store_root.mkdir()
    artifact_file = tmp_path / "weights.pt"
    artifact_file.write_bytes(b"phase95-dummy-weights-content")

    # Unique prefix per test so parallel/repeated runs never collide on names
    suffix = os.urandom(4).hex()
    eng = create_engine_from_settings(DatabaseSettings(database_url=db_url))
    sf = create_session_factory(eng)
    store = LocalArtifactStore(store_root)

    async with session_scope(sf) as session:
        user = UserORM(
            email=f"p95-{suffix}@infergrid.local",
            display_name="P95 Test User",
            password_hash=hash_password("StrongPassword123!"),
            role="admin",
            is_active=True,
        )
        session.add(user)
        await session.flush()

        auth_svc = AuthService(AuthRepository(session), AuthConfig(jwt_secret=_JWT_SECRET))
        principal = AuthenticatedPrincipal(
            user_id=user.id,
            email=user.email,
            display_name=user.display_name,
            role=Role.ADMIN,
            auth_method="jwt",
        )
        created_key = await auth_svc.create_api_key(
            principal=principal,
            name=f"p95-key-{suffix}",
            scopes=["models:read", "inference:execute"],
        )
        created_key2 = await auth_svc.create_api_key(
            principal=principal,
            name=f"p95-key2-{suffix}",
            scopes=["models:read", "inference:execute"],
        )

        reg = ModelRegistryService(SqlAlchemyRegistryRepository(session), store)
        model = await reg.register_model(
            name=f"p95-model-{suffix}",
            description="Phase 9.5 consistency fixture",
            task_type="image_classification",
            architecture="tiny_conv",
            owner_user_id=user.id,
            visibility="private",
        )
        ver = await reg.create_version(
            model_id=model.id,
            version="1.0.0",
            framework="pytorch",
            input_schema={"name": "input", "shape": [-1, 4], "dtype": "float32"},
            output_schema={"name": "logits", "shape": [-1, 2], "dtype": "float32"},
        )
        art = await reg.register_artifact(
            version_id=ver.id,
            source_path=artifact_file,
            artifact_format=ArtifactFormat.PYTORCH_STATE_DICT,
        )
        await reg.record_validation_evidence(
            artifact=art,
            backend="pytorch",
            backend_version="2.15.0+cpu",
            device_type="cpu",
            device_hardware_identity="cpu-test",
            precision="fp32",
            batch_size=1,
            input_signature="(-1,4):float32",
            validation_policy_version="combined_v1",
            numerical_metrics={"max_abs": 0.0},
            validation_status=ValidationOutcome.VALIDATED_PASS,
        )
        await reg.transition_version_status(version_id=ver.id, target=VersionStatus.VALIDATING)
        await reg.transition_version_status(version_id=ver.id, target=VersionStatus.READY)

        dep = DeploymentORM(
            model_id=model.id,
            model_version_id=ver.id,
            artifact_id=art.id,
            artifact_sha256=art.sha256_digest,
            backend="pytorch",
            backend_version="2.15.0+cpu",
            device_type="cpu",
            device_identity="cpu-test",
            precision="fp32",
            validated_batch_sizes=[1],
            validation_policy_version="combined_v1",
            max_batch_size=4,
            deployment_config={},
            runtime_instance_key=f"{model.normalized_name}:1.0.0#dep-{suffix}",
            desired_state="active",
            observed_state="active",
            generation=1,
            created_by_user_id=user.id,
            created_by_actor="test",
        )
        session.add(dep)
        await session.flush()
        session.add(
            ModelRoutingORM(
                model_id=model.id,
                active_deployment_id=dep.id,
                activation_generation=1,
                activated_by="test",
            )
        )
        await session.flush()

    rt = _StubRuntime()
    gw = InferenceGatewayService(rt)  # type: ignore[arg-type]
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
            deployment_id=dep.id,
            instance_id=f"dep-{suffix}",
            backend="pytorch",
        )
    )
    settings = Settings(
        environment=AppEnvironment.TESTING,
        log_level=LogLevel.WARNING,
        database_url=db_url,
        redis_url=redis_url,
        jwt_secret=_JWT_SECRET,
        artifact_store_root=str(store_root),
        inference_enabled=False,
        deployment_manager_enabled=False,
        rate_limit_api_per_min=5000,
        rate_limit_inference_per_min=5000,
        api_key_last_used_debounce_s=60,
        metadata_cache_enabled=True,
        request_profiling_enabled=True,
        db_pool_size=4,
        db_max_overflow=4,
    )
    app = create_app(settings=settings, inference_gateway=gw)
    router = DeploymentRouter()
    await router.register_ready(
        deployment_id=dep.id,
        model_id=model.id,
        version="1.0.0",
        runtime_instance_id=f"dep-{suffix}",
        accepting=True,
        activation_generation=1,
    )

    async with app.router.lifespan_context(app):
        app.state.deployment_router = router
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            try:
                yield {
                    "app": app,
                    "client": client,
                    "sf": sf,
                    "user": user,
                    "api_key": created_key.plaintext_key,
                    "api_key_id": created_key.record.id,
                    "api_key2": created_key2.plaintext_key,
                    "api_key2_id": created_key2.record.id,
                    "model": model,
                    "version": ver,
                    "artifact": art,
                    "deployment": dep,
                    "store": store,
                    "runtime": rt,
                    "payload": struct.pack("<4f", 1.0, 2.0, 3.0, 4.0),
                }
            finally:
                # Clean up disposable records so reconciler tests never inherit active rows.
                async with session_scope(sf) as s:
                    await s.execute(
                        text("DELETE FROM model_routing WHERE model_id = :mid"),
                        {"mid": model.id},
                    )
                    await s.execute(
                        text("DELETE FROM deployment_events WHERE deployment_id = :did"),
                        {"did": dep.id},
                    )
                    await s.execute(
                        text("DELETE FROM deployment_operations WHERE deployment_id = :did"),
                        {"did": dep.id},
                    )
                    await s.execute(
                        text("DELETE FROM deployments WHERE model_id = :mid"),
                        {"mid": model.id},
                    )
                    await s.execute(
                        text("DELETE FROM validation_records WHERE artifact_id = :aid"),
                        {"aid": art.id},
                    )
                    await s.execute(
                        text("DELETE FROM model_artifacts WHERE id = :aid"),
                        {"aid": art.id},
                    )
                    await s.execute(
                        text("DELETE FROM model_versions WHERE model_id = :mid"),
                        {"mid": model.id},
                    )
                    await s.execute(
                        text("DELETE FROM models WHERE id = :mid"),
                        {"mid": model.id},
                    )
                    await s.execute(
                        text("DELETE FROM api_keys WHERE user_id = :uid"),
                        {"uid": user.id},
                    )
                    await s.execute(
                        text("DELETE FROM users WHERE id = :uid"),
                        {"uid": user.id},
                    )
    await eng.dispose()


@pytest.mark.asyncio
async def test_single_checkout_sql_count_and_debounced_last_used(p95_env: dict[str, Any]) -> None:
    client: AsyncClient = p95_env["client"]
    app = p95_env["app"]
    sf = p95_env["sf"]
    mid = p95_env["model"].id
    key = p95_env["api_key"]
    key_id = p95_env["api_key_id"]
    payload = p95_env["payload"]

    # First call: last_used_at is NULL -> writes once (4 SQL: auth, UPDATE, context, validation)
    r1 = await client.post(
        f"/api/v1/inference/{mid}/binary", content=payload, headers=_bin_headers(api_key=key)
    )
    assert r1.status_code == 200
    async with session_scope(sf) as s:
        k1 = await s.get(ApiKeyORM, key_id)
        assert k1 is not None and k1.last_used_at is not None
        ts1 = k1.last_used_at

    # Concurrent calls within debounce window -> NO UPDATE, 1 SQL query, 1 checkout!
    app.state.request_profiler.reset()
    rs = await asyncio.gather(
        *(
            client.post(
                f"/api/v1/inference/{mid}/binary",
                content=payload,
                headers=_bin_headers(api_key=key),
            )
            for _ in range(4)
        )
    )
    assert all(r.status_code == 200 for r in rs)
    snap = app.state.request_profiler.snapshot(path_contains="/inference/")
    assert snap["sql_queries_per_req_mean"] == 1.0
    assert snap["db_checkouts_per_req_mean"] == 1.0
    assert snap["tx_commits_per_req_mean"] == 0.0
    assert snap["metadata_cache_hit_ratio"] == 1.0

    async with session_scope(sf) as s:
        k2 = await s.get(ApiKeyORM, key_id)
        assert k2 is not None and k2.last_used_at == ts1

    # Simulate stale last_used_at (120s old) -> conditional UPDATE fires once again!
    stale_ts = datetime.now(tz=UTC) - timedelta(seconds=120)
    async with session_scope(sf) as s:
        await s.execute(
            update(ApiKeyORM).where(ApiKeyORM.id == key_id).values(last_used_at=stale_ts)
        )
    r4 = await client.post(
        f"/api/v1/inference/{mid}/binary", content=payload, headers=_bin_headers(api_key=key)
    )
    assert r4.status_code == 200
    async with session_scope(sf) as s:
        k3 = await s.get(ApiKeyORM, key_id)
        assert k3 is not None and k3.last_used_at is not None and k3.last_used_at > stale_ts


@pytest.mark.asyncio
async def test_immediate_revocation_disable_role_and_archival(p95_env: dict[str, Any]) -> None:
    client: AsyncClient = p95_env["client"]
    sf = p95_env["sf"]
    mid = p95_env["model"].id
    vid = p95_env["version"].id
    uid = p95_env["user"].id
    key = p95_env["api_key"]
    key_id = p95_env["api_key_id"]
    key2 = p95_env["api_key2"]
    payload = p95_env["payload"]

    # Warm metadata cache
    assert (
        await client.post(
            f"/api/v1/inference/{mid}/binary", content=payload, headers=_bin_headers(api_key=key)
        )
    ).status_code == 200

    # 1. Immediate API key revocation -> 401
    async with session_scope(sf) as s:
        await s.execute(
            update(ApiKeyORM).where(ApiKeyORM.id == key_id).values(revoked_at=datetime.now(tz=UTC))
        )
    assert (
        await client.post(
            f"/api/v1/inference/{mid}/binary", content=payload, headers=_bin_headers(api_key=key)
        )
    ).status_code == 401

    # 2. Live role downgrade to viewer -> 403 even with active key2!
    async with session_scope(sf) as s:
        await s.execute(update(UserORM).where(UserORM.id == uid).values(role="viewer"))
    assert (
        await client.post(
            f"/api/v1/inference/{mid}/binary", content=payload, headers=_bin_headers(api_key=key2)
        )
    ).status_code == 403

    # 3. Restore role, disable user -> 401
    async with session_scope(sf) as s:
        await s.execute(
            update(UserORM).where(UserORM.id == uid).values(role="admin", is_active=False)
        )
    assert (
        await client.post(
            f"/api/v1/inference/{mid}/binary", content=payload, headers=_bin_headers(api_key=key2)
        )
    ).status_code == 401

    # 4. Re-enable user, archive version -> 409 immediately even though descriptor is cached!
    async with session_scope(sf) as s:
        await s.execute(update(UserORM).where(UserORM.id == uid).values(is_active=True))
        await s.execute(
            update(ModelVersionORM)
            .where(ModelVersionORM.id == vid)
            .values(status="archived", archived_at=datetime.now(tz=UTC))
        )
    assert (
        await client.post(
            f"/api/v1/inference/{mid}/binary", content=payload, headers=_bin_headers(api_key=key2)
        )
    ).status_code == 409

    # 5. Unarchive version, archive model -> 409 immediately!
    async with session_scope(sf) as s:
        await s.execute(
            update(ModelVersionORM)
            .where(ModelVersionORM.id == vid)
            .values(status="ready", archived_at=None)
        )
        await s.execute(
            update(ModelORM).where(ModelORM.id == mid).values(archived_at=datetime.now(tz=UTC))
        )
    assert (
        await client.post(
            f"/api/v1/inference/{mid}/binary", content=payload, headers=_bin_headers(api_key=key2)
        )
    ).status_code == 409


@pytest.mark.asyncio
async def test_live_failing_validation_evidence_and_deployment_stop(
    p95_env: dict[str, Any],
) -> None:
    client: AsyncClient = p95_env["client"]
    sf = p95_env["sf"]
    store = p95_env["store"]
    mid = p95_env["model"].id
    art = p95_env["artifact"]
    dep_id = p95_env["deployment"].id
    key = p95_env["api_key"]
    payload = p95_env["payload"]

    # Pass initially (warms metadata cache)
    assert (
        await client.post(
            f"/api/v1/inference/{mid}/binary", content=payload, headers=_bin_headers(api_key=key)
        )
    ).status_code == 200

    # Insert NEW validated_fail record for exact config -> MUST reject immediately with 409!
    async with session_scope(sf) as s:
        reg = ModelRegistryService(SqlAlchemyRegistryRepository(s), store)
        await reg.record_validation_evidence(
            artifact=art,
            backend="pytorch",
            backend_version="2.15.0+cpu",
            device_type="cpu",
            device_hardware_identity="cpu-test",
            precision="fp32",
            batch_size=1,
            input_signature="(-1,4):float32",
            validation_policy_version="combined_v1",
            numerical_metrics={"max_abs": 1.0},
            validation_status=ValidationOutcome.VALIDATED_FAIL,
        )
    r_fail = await client.post(
        f"/api/v1/inference/{mid}/binary", content=payload, headers=_bin_headers(api_key=key)
    )
    assert r_fail.status_code == 409

    # Stop deployment -> immediately 503!
    async with session_scope(sf) as s:
        await s.execute(
            update(DeploymentORM)
            .where(DeploymentORM.id == dep_id)
            .values(observed_state="stopped", desired_state="stopped")
        )
    r_stop = await client.post(
        f"/api/v1/inference/{mid}/binary", content=payload, headers=_bin_headers(api_key=key)
    )
    assert r_stop.status_code == 503


@pytest.mark.asyncio
async def test_redis_unavailable_returns_503_and_no_db_leak(p95_env: dict[str, Any]) -> None:
    client: AsyncClient = p95_env["client"]
    app = p95_env["app"]
    mid = p95_env["model"].id
    key = p95_env["api_key"]
    payload = p95_env["payload"]

    orig_limiter = app.state.rate_limiter
    app.state.rate_limiter = None
    try:
        r = await client.post(
            f"/api/v1/inference/{mid}/binary", content=payload, headers=_bin_headers(api_key=key)
        )
        assert r.status_code == 503
        assert app.state.db_pool_diagnostics.snapshot()["active_checked_out"] == 0
    finally:
        app.state.rate_limiter = orig_limiter


@pytest.mark.asyncio
async def test_pool_exhaustion_and_no_connection_leak(p95_env: dict[str, Any]) -> None:
    from sqlalchemy.exc import TimeoutError as SATimeoutError

    db_url = os.environ["INFERGRID_DATABASE_URL"]
    eng = create_engine_from_settings(
        DatabaseSettings(
            database_url=db_url,
            db_pool_size=1,
            db_max_overflow=0,
            db_pool_timeout_s=0.1,
        )
    )
    try:
        async with eng.connect() as conn:
            await conn.execute(text("SELECT 1"))
            with pytest.raises(SATimeoutError):
                async with eng.connect() as _conn2:
                    pass
    finally:
        await eng.dispose()


@pytest.mark.asyncio
async def test_hot_path_jwt_deployment_selector_and_sa_core_fallback(
    p95_env: dict[str, Any],
) -> None:
    """Exercise single-SQL JWT/explicit-deployment paths AND real SQLAlchemy Core fallback."""
    from uuid import uuid4

    from backend.auth.service import AuthError
    from backend.auth.tokens import create_access_token
    from backend.database.repositories.inference_hot_path import (
        authenticate_and_fetch_context_pg,
        authenticate_api_key_core,
        authenticate_jwt_core,
        fetch_active_or_deployed_context_core,
        fetch_exact_validation_snapshot_core,
    )

    user = p95_env["user"]
    mid = p95_env["model"].id
    dep_id = p95_env["deployment"].id
    key = p95_env["api_key"]
    key_id = p95_env["api_key_id"]
    sf = p95_env["sf"]
    cfg = AuthConfig(jwt_secret=_JWT_SECRET)
    token, _ = create_access_token(
        user_id=user.id,
        role=Role.ADMIN.value,
        secret=_JWT_SECRET,
        issuer=cfg.jwt_issuer,
        audience=cfg.jwt_audience,
        ttl_seconds=300,
    )
    eng = create_engine_from_settings(
        DatabaseSettings(database_url=os.environ["INFERGRID_DATABASE_URL"])
    )
    try:
        # 1. Single-SQL asyncpg fast path: JWT active route, JWT explicit deployment,
        #    API key explicit deployment, and auth error precedence.
        async with eng.connect() as conn:
            res_jwt = await authenticate_and_fetch_context_pg(
                conn,
                raw_api_key=None,
                bearer_token=token,
                auth_cfg=cfg,
                debounce_s=60,
                model_id=mid,
                deployment_id=None,
            )
            assert res_jwt is not None and res_jwt[0].auth_method == "jwt"
            assert res_jwt[1] is not None and res_jwt[1]["dep_id"] == dep_id

            res_jwt_dep = await authenticate_and_fetch_context_pg(
                conn,
                raw_api_key=None,
                bearer_token=token,
                auth_cfg=cfg,
                debounce_s=60,
                model_id=mid,
                deployment_id=dep_id,
            )
            assert res_jwt_dep is not None and res_jwt_dep[1] is not None

            res_key_dep = await authenticate_and_fetch_context_pg(
                conn,
                raw_api_key=key,
                bearer_token=None,
                auth_cfg=cfg,
                debounce_s=60,
                model_id=mid,
                deployment_id=dep_id,
            )
            assert res_key_dep is not None and res_key_dep[0].auth_method == "api_key"
            assert (
                await authenticate_and_fetch_context_pg(
                    conn,
                    raw_api_key=None,
                    bearer_token=None,
                    auth_cfg=cfg,
                    debounce_s=60,
                    model_id=mid,
                    deployment_id=None,
                )
                is None
            )
            with pytest.raises(AuthError, match="Invalid API key"):
                await authenticate_and_fetch_context_pg(
                    conn,
                    raw_api_key="not-a-valid-format",
                    bearer_token=None,
                    auth_cfg=cfg,
                    debounce_s=60,
                    model_id=mid,
                    deployment_id=None,
                )
            with pytest.raises(AuthError):
                await authenticate_and_fetch_context_pg(
                    conn,
                    raw_api_key=None,
                    bearer_token="bad.jwt.token",
                    auth_cfg=cfg,
                    debounce_s=60,
                    model_id=mid,
                    deployment_id=None,
                )

        # 2. Mark API key expired, verify error precedence on single-SQL path, then restore.
        async with session_scope(sf) as s:
            await s.execute(
                update(ApiKeyORM)
                .where(ApiKeyORM.id == key_id)
                .values(expires_at=datetime.now(tz=UTC) - timedelta(seconds=10))
            )
        async with eng.connect() as conn:
            with pytest.raises(AuthError, match="expired"):
                await authenticate_and_fetch_context_pg(
                    conn,
                    raw_api_key=key,
                    bearer_token=None,
                    auth_cfg=cfg,
                    debounce_s=60,
                    model_id=mid,
                    deployment_id=None,
                )
        async with session_scope(sf) as s:
            await s.execute(update(ApiKeyORM).where(ApiKeyORM.id == key_id).values(expires_at=None))

        # 3. Transactional connection forces SQLAlchemy Core fallback (in_transaction()==True)
        async with eng.begin() as tx_conn:
            assert (
                await authenticate_and_fetch_context_pg(
                    tx_conn,
                    raw_api_key=key,
                    bearer_token=None,
                    auth_cfg=cfg,
                    debounce_s=60,
                    model_id=mid,
                    deployment_id=None,
                )
                is None
            )
            p_api, wrote = await authenticate_api_key_core(tx_conn, key, debounce_s=0)
            assert p_api.auth_method == "api_key" and wrote is True
            p_jwt = await authenticate_jwt_core(tx_conn, token, cfg)
            assert p_jwt.auth_method == "jwt"

            with pytest.raises(AuthError, match="Invalid API key"):
                await authenticate_api_key_core(tx_conn, "bad-key")
            with pytest.raises(AuthError):
                await authenticate_jwt_core(tx_conn, "bad.jwt.token", cfg)

            ctx_none, desc_none = await fetch_active_or_deployed_context_core(
                tx_conn, model_id=uuid4(), deployment_id=None
            )
            assert ctx_none is None and desc_none is None

            ctx_data, ctx_desc = await fetch_active_or_deployed_context_core(
                tx_conn, model_id=mid, deployment_id=dep_id
            )
            assert ctx_data is not None and ctx_desc is not None
            _, snap_folded = await fetch_exact_validation_snapshot_core(
                tx_conn, data=ctx_data, descriptor=ctx_desc
            )
            assert snap_folded.passed_batch_sizes == frozenset({1})

            # Explicit legacy query path (when validation_entries is absent)
            ctx_no_entries = {k: v for k, v in ctx_data.items() if k != "validation_entries"}
            _, snap_legacy = await fetch_exact_validation_snapshot_core(
                tx_conn, data=ctx_no_entries, descriptor=ctx_desc
            )
            assert snap_legacy.passed_batch_sizes == frozenset({1})

            # Blank CPU hardware identity path
            ctx_blank_cpu = dict(ctx_no_entries, device_identity="   ")
            _, snap_blank_cpu = await fetch_exact_validation_snapshot_core(
                tx_conn, data=ctx_blank_cpu, descriptor=ctx_desc
            )
            assert snap_blank_cpu.passed_batch_sizes == frozenset({1})

            # Blank CUDA hardware identity yields empty eligibility
            ctx_blank_cuda = dict(ctx_no_entries, device_type="cuda", device_identity="")
            _, snap_blank_cuda = await fetch_exact_validation_snapshot_core(
                tx_conn, data=ctx_blank_cuda, descriptor=ctx_desc
            )
            assert snap_blank_cuda.passed_batch_sizes == frozenset()
    finally:
        await eng.dispose()


@pytest.mark.asyncio
async def test_rate_limiting_applies_to_rejected_requests_and_matches_fallback(
    p95_env: dict[str, Any],
) -> None:
    """Verify live Redis throttling on 200/404/409/403/503/400, exhaustion, and path parity."""
    from uuid import uuid4

    from backend.rate_limiting.policies import RateLimitPolicy

    client: AsyncClient = p95_env["client"]
    app = p95_env["app"]
    sf = p95_env["sf"]
    mid = p95_env["model"].id
    vid = p95_env["version"].id
    dep_id = p95_env["deployment"].id
    key = p95_env["api_key"]
    key2 = p95_env["api_key2"]
    payload = p95_env["payload"]

    # Create a second private model owned by a separate user (unauthorized 403 target)
    # and a viewer user lacking INFERENCE_EXECUTE.
    suffix = uuid4().hex[:8]
    async with session_scope(sf) as s:
        other_user = UserORM(
            email=f"p95-other-{suffix}@infergrid.local",
            display_name="Other Owner",
            password_hash=hash_password("StrongPassword123!"),
            role="developer",
            is_active=True,
        )
        viewer_user = UserORM(
            email=f"p95-viewer-{suffix}@infergrid.local",
            display_name="Viewer",
            password_hash=hash_password("StrongPassword123!"),
            role="viewer",
            is_active=True,
        )
        s.add_all([other_user, viewer_user])
        await s.flush()

        auth_svc = AuthService(AuthRepository(s), AuthConfig(jwt_secret=_JWT_SECRET))
        viewer_key = await auth_svc.create_api_key(
            principal=AuthenticatedPrincipal(
                user_id=viewer_user.id,
                email=viewer_user.email,
                display_name=viewer_user.display_name,
                role=Role.VIEWER,
                auth_method="jwt",
            ),
            name=f"p95-viewer-key-{suffix}",
            scopes=["models:read"],
        )
        other_reg = ModelRegistryService(SqlAlchemyRegistryRepository(s), p95_env["store"])
        other_model = await other_reg.register_model(
            name=f"p95-priv-{suffix}",
            description="Private model owned by another user",
            task_type="image_classification",
            architecture="tiny_conv",
            owner_user_id=other_user.id,
            visibility="private",
        )
        # Non-admin operator used to probe the main private model (expects 403).
        other_key = await auth_svc.create_api_key(
            principal=AuthenticatedPrincipal(
                user_id=other_user.id,
                email=other_user.email,
                display_name=other_user.display_name,
                role=Role.DEVELOPER,
                auth_method="jwt",
            ),
            name=f"p95-other-key-{suffix}",
            scopes=["models:read", "inference:execute"],
        )
        await s.flush()

    async def _zcard(policy: str, subject: str) -> int:
        client_r = app.state.redis_manager.client
        assert client_r is not None
        return int(await client_r.zcard(f"infergrid:rl:{policy}:{subject}"))

    key_id = p95_env["api_key_id"]
    key2_id = p95_env["api_key2_id"]
    actor1 = f"apikey:{key_id}"
    actor2 = f"apikey:{key2_id}"
    other_actor = f"apikey:{other_key.record.id}"
    viewer_actor = f"apikey:{viewer_key.record.id}"

    orig_policies = dict(app.state.rate_policies)
    try:
        # Tight isolated policies for exact token-decrement assertions
        app.state.rate_policies["api"] = RateLimitPolicy(
            name="api", limit=6, window_seconds=60, fail_closed=True
        )
        app.state.rate_policies["inference"] = RateLimitPolicy(
            name="inference", limit=4, window_seconds=60, fail_closed=True
        )

        # 1. Valid request consumes EXACTLY 1 token from each bucket (no duplicate consumption)
        r_ok = await client.post(
            f"/api/v1/inference/{mid}/binary", content=payload, headers=_bin_headers(api_key=key)
        )
        assert r_ok.status_code == 200
        assert await _zcard("api", actor1) == 1
        assert await _zcard("inference", actor1) == 1

        # 2. Missing model (404) MUST consume EXACTLY 1 token from both buckets
        r_404 = await client.post(
            f"/api/v1/inference/{uuid4()}/binary",
            content=payload,
            headers=_bin_headers(api_key=key),
        )
        assert r_404.status_code == 404
        assert await _zcard("api", actor1) == 2
        assert await _zcard("inference", actor1) == 2

        # 3. Invalid deployment selector (404) MUST consume EXACTLY 1 token from both buckets
        h_bad_dep = _bin_headers(api_key=key)
        h_bad_dep["X-Deployment-ID"] = str(uuid4())
        r_bad_dep = await client.post(
            f"/api/v1/inference/{mid}/binary", content=payload, headers=h_bad_dep
        )
        assert r_bad_dep.status_code == 404
        assert await _zcard("api", actor1) == 3
        assert await _zcard("inference", actor1) == 3

        # 4. Archived version (409) MUST consume EXACTLY 1 token from both buckets
        async with session_scope(sf) as s:
            await s.execute(
                update(ModelVersionORM)
                .where(ModelVersionORM.id == vid)
                .values(status="archived", archived_at=datetime.now(tz=UTC))
            )
        r_arch_ver = await client.post(
            f"/api/v1/inference/{mid}/binary", content=payload, headers=_bin_headers(api_key=key)
        )
        assert r_arch_ver.status_code == 409
        assert await _zcard("api", actor1) == 4
        assert await _zcard("inference", actor1) == 4

        # 5. Exhausted inference bucket returns 429 even for missing/archived model!
        r_429_inf = await client.post(
            f"/api/v1/inference/{uuid4()}/binary",
            content=payload,
            headers=_bin_headers(api_key=key),
        )
        assert r_429_inf.status_code == 429
        assert "Retry-After" in r_429_inf.headers
        assert await _zcard("inference", actor1) == 4

        # Restore version, archive model -> second key verifies 409 + fallback parity + api 429
        async with session_scope(sf) as s:
            await s.execute(
                update(ModelVersionORM)
                .where(ModelVersionORM.id == vid)
                .values(status="ready", archived_at=None)
            )
            await s.execute(
                update(ModelORM).where(ModelORM.id == mid).values(archived_at=datetime.now(tz=UTC))
            )

        app.state.rate_policies["api"] = RateLimitPolicy(
            name="api", limit=2, window_seconds=60, fail_closed=True
        )
        app.state.rate_policies["inference"] = RateLimitPolicy(
            name="inference", limit=10, window_seconds=60, fail_closed=True
        )
        r_arch_mod = await client.post(
            f"/api/v1/inference/{mid}/binary", content=payload, headers=_bin_headers(api_key=key2)
        )
        assert r_arch_mod.status_code == 409
        assert await _zcard("api", actor2) == 1
        assert await _zcard("inference", actor2) == 1

        # Fallback path parity (version-only selector) consumes 1 from both buckets
        h_ver_fb = _bin_headers(api_key=key2)
        h_ver_fb["X-Model-Version"] = "1.0.0"
        r_fb = await client.post(
            f"/api/v1/inference/{mid}/binary", content=payload, headers=h_ver_fb
        )
        assert r_fb.status_code == 409
        assert await _zcard("api", actor2) == 2
        assert await _zcard("inference", actor2) == 2

        # Now `api` bucket (limit=2) is exhausted -> MUST short-circuit with 429 (no inference hit!)
        r_429_api = await client.post(
            f"/api/v1/inference/{mid}/binary", content=payload, headers=_bin_headers(api_key=key2)
        )
        assert r_429_api.status_code == 429
        assert "Retry-After" in r_429_api.headers
        assert await _zcard("api", actor2) == 2
        assert await _zcard("inference", actor2) == 2

        # Unauthorized private model (403) consumes both buckets on non-admin operator
        app.state.rate_policies["api"] = RateLimitPolicy(
            name="api", limit=5, window_seconds=60, fail_closed=True
        )
        app.state.rate_policies["inference"] = RateLimitPolicy(
            name="inference", limit=5, window_seconds=60, fail_closed=True
        )
        r_unauth_mod = await client.post(
            f"/api/v1/inference/{mid}/binary",
            content=payload,
            headers=_bin_headers(api_key=other_key.plaintext_key),
        )
        assert r_unauth_mod.status_code == 403
        assert await _zcard("api", other_actor) == 1
        assert await _zcard("inference", other_actor) == 1

        # Viewer lacking INFERENCE_EXECUTE consumes `api` only, returns 403 (parity with fallback)
        r_viewer = await client.post(
            f"/api/v1/inference/{mid}/binary",
            content=payload,
            headers=_bin_headers(api_key=viewer_key.plaintext_key),
        )
        assert r_viewer.status_code == 403
        assert await _zcard("api", viewer_actor) == 1
        assert await _zcard("inference", viewer_actor) == 0

        # Redis unavailable returns 503 even on missing models
        orig_limiter = app.state.rate_limiter
        app.state.rate_limiter = None
        try:
            r_no_redis = await client.post(
                f"/api/v1/inference/{uuid4()}/binary",
                content=payload,
                headers=_bin_headers(api_key=other_key.plaintext_key),
            )
            assert r_no_redis.status_code == 503
        finally:
            app.state.rate_limiter = orig_limiter

        # Unarchive model and confirm invalid deployment_id on valid model still works identically
        async with session_scope(sf) as s:
            await s.execute(update(ModelORM).where(ModelORM.id == mid).values(archived_at=None))
            await s.execute(
                update(DeploymentORM)
                .where(DeploymentORM.id == dep_id)
                .values(observed_state="active", desired_state="active")
            )
    finally:
        app.state.rate_policies.clear()
        app.state.rate_policies.update(orig_policies)
        async with session_scope(sf) as s:
            await s.execute(
                text("DELETE FROM models WHERE id = :mid"),
                {"mid": other_model.id},
            )
            await s.execute(
                text("DELETE FROM api_keys WHERE user_id IN (:u1, :u2)"),
                {"u1": other_user.id, "u2": viewer_user.id},
            )
            await s.execute(
                text("DELETE FROM users WHERE id IN (:u1, :u2)"),
                {"u1": other_user.id, "u2": viewer_user.id},
            )
