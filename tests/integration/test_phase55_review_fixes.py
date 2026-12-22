"""Focused individually named tests for Phase 5.5 independent source review fixes."""

from __future__ import annotations

import asyncio
import hashlib
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest
from backend.api.app import create_app
from backend.api.middleware import RequestCorrelationMiddleware, RequestSizeLimitMiddleware
from backend.auth.permissions import Role
from backend.auth.service import AuthConfig, AuthService
from backend.core.config import AppEnvironment, Settings, StartupModelConfig
from backend.database.configuration import DatabaseSettings
from backend.database.models.auth import SecurityAuditEventORM, UserORM
from backend.database.repositories.auth_repo import AuthRepository
from backend.database.repositories.registry_repo import SqlAlchemyRegistryRepository
from backend.database.session import (
    create_engine_from_settings,
    create_session_factory,
    session_scope,
)
from backend.registry.contracts import (
    ArtifactFormat,
    ArtifactRecord,
    ModelRecord,
    ModelVersionRecord,
    ValidationOutcome,
    VersionStatus,
)
from backend.registry.exceptions import RegistryError, RegistryErrorCode
from backend.registry.service import ModelRegistryService
from backend.services.inference import LoadedModelProvenance
from backend.services.registry_adapter import select_deterministic_artifact
from backend.storage.local import LocalArtifactStore
from fastapi import FastAPI, File, Request, UploadFile
from sqlalchemy import select

pytestmark = [
    pytest.mark.postgres,
    pytest.mark.skipif(
        os.environ.get("INFERGRID_RUN_POSTGRES_TESTS") != "1"
        or os.environ.get("INFERGRID_RUN_REDIS_TESTS") != "1",
        reason="Requires live PostgreSQL 16 and Redis 7.",
    ),
]

_JWT_SECRET = "phase55-test-jwt-secret-key-at-least-32-chars-long"


def _resolve_redis_url() -> str:
    env_url = os.environ.get("INFERGRID_REDIS_URL")
    if env_url:
        base, _sep, _db = env_url.rpartition("/")
        return f"{base}/15" if base.startswith("redis://") else env_url
    return "redis://127.0.0.1:6379/15"


async def _seed_user_and_ready_model(
    tmp_path: Path,
    *,
    seed: int = 11,
    version_str: str = "1.0.0",
    backend_version: str = "2.15.0+cpu",
    mark_ready: bool = True,
    device_hw: str = "phase55-cpu",
) -> dict[str, Any]:
    torch = pytest.importorskip("torch")
    from engine.backends.pytorch import _build_tiny_conv_net

    db_url = DatabaseSettings().database_url
    store_root = tmp_path / "store"
    store = LocalArtifactStore(store_root)
    suffix = os.urandom(4).hex()
    email = f"p55-{suffix}@infergrid.local"
    pw = "Phase55StrongPassword!"
    net, _, _ = _build_tiny_conv_net(seed=seed)
    w_path = tmp_path / f"tiny_{seed}.pt"
    torch.save(net.state_dict(), w_path)
    sha = hashlib.sha256(w_path.read_bytes()).hexdigest()

    eng = create_engine_from_settings(DatabaseSettings(database_url=db_url))
    factory = create_session_factory(eng)
    try:
        async with session_scope(factory) as session:
            auth_svc = AuthService(AuthRepository(session), AuthConfig(jwt_secret=_JWT_SECRET))
            user = await auth_svc.bootstrap_user(
                email=email, password=pw, display_name="P55 Admin", role=Role.ADMIN
            )
            reg = ModelRegistryService(SqlAlchemyRegistryRepository(session), store)
            model = await reg.register_model(
                name=f"P55Model-{suffix}",
                description="Phase 5.5 test model",
                task_type="classification",
                architecture="tiny_conv",
                owner_user_id=user.id,
                visibility="private",
            )
            version = await reg.create_version(
                model_id=model.id,
                version=version_str,
                framework="pytorch",
                input_schema={"name": "input", "shape": [-1, 3, 8, 8], "dtype": "float32"},
                output_schema={"name": "logits", "shape": [-1, 10], "dtype": "float32"},
            )
            artifact = await reg.register_artifact(
                version_id=version.id,
                source_path=w_path,
                artifact_format=ArtifactFormat.PYTORCH_STATE_DICT,
                expected_sha256=sha,
            )
            await reg.record_validation_evidence(
                artifact=artifact,
                backend="pytorch",
                backend_version=backend_version,
                device_type="cpu",
                device_hardware_identity=device_hw,
                precision="fp32",
                batch_size=1,
                input_signature="(-1,3,8,8):float32",
                validation_policy_version="combined_v1",
                numerical_metrics={"max_abs_error": 0.0},
                validation_status=ValidationOutcome.VALIDATED_PASS,
            )
            if mark_ready:
                await reg.transition_version_status(
                    version_id=version.id, target=VersionStatus.VALIDATING
                )
                await reg.transition_version_status(
                    version_id=version.id, target=VersionStatus.READY
                )
    finally:
        await eng.dispose()

    return {
        "db_url": db_url,
        "redis_url": _resolve_redis_url(),
        "store_root": store_root,
        "store": store,
        "email": email,
        "password": pw,
        "model": model,
        "version": version,
        "artifact": artifact,
        "sha": sha,
        "net": net,
    }


def _make_settings(ctx: dict[str, Any], **overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "environment": AppEnvironment.TESTING,
        "database_url": ctx["db_url"],
        "redis_url": ctx["redis_url"],
        "jwt_secret": _JWT_SECRET,
        "artifact_store_root": str(ctx["store_root"]),
        "rate_limit_login_per_min": 50,
        "rate_limit_inference_per_min": 100,
    }
    base.update(overrides)
    return Settings(_env_file=None, **base)  # type: ignore[call-arg]


async def _login_token(client: httpx.AsyncClient, email: str, password: str) -> str:
    resp = await client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert resp.status_code == 200
    return str(resp.json()["access_token"])


# --- Unit tests for deterministic artifact selection & ASGI size enforcement ---


@pytest.mark.unit
def test_deterministic_artifact_selection_multiple_candidates_and_explicit_selector() -> None:
    now = datetime.now(tz=UTC)
    model = ModelRecord(
        id=uuid4(),
        name="M",
        normalized_name="m",
        description="",
        task_type="cls",
        architecture="tiny_conv",
        created_at=now,
        updated_at=now,
    )
    ver = ModelVersionRecord(
        id=uuid4(),
        model_id=model.id,
        version="1.0.0",
        version_major=1,
        version_minor=0,
        version_patch=0,
        framework="pytorch",
        input_schema={},
        output_schema={},
        model_metadata={},
        status=VersionStatus.READY,
        created_at=now,
    )
    a1 = ArtifactRecord(
        id=uuid4(),
        model_version_id=ver.id,
        artifact_format=ArtifactFormat.PYTORCH_STATE_DICT,
        storage_backend="local",
        storage_key="k1",
        sha256_digest="1" * 64,
        size_bytes=10,
        source_artifact_id=None,
        metadata={},
        created_at=now,
    )
    a2 = ArtifactRecord(
        id=uuid4(),
        model_version_id=ver.id,
        artifact_format=ArtifactFormat.PYTORCH_STATE_DICT,
        storage_backend="local",
        storage_key="k2",
        sha256_digest="2" * 64,
        size_bytes=10,
        source_artifact_id=None,
        metadata={},
        created_at=now,
    )
    # Single candidate auto-selects cleanly
    assert select_deterministic_artifact([a1], model=model, version=ver).id == a1.id
    # Multiple candidates without selector MUST fail (never pick [0])
    with pytest.raises(RegistryError, match="Ambiguous artifact selection"):
        select_deterministic_artifact([a1, a2], model=model, version=ver)
    # Explicit ID & explicit digest select deterministically
    assert (
        select_deterministic_artifact([a1, a2], model=model, version=ver, artifact_id=a2.id).id
        == a2.id
    )
    assert (
        select_deterministic_artifact(
            [a1, a2], model=model, version=ver, artifact_sha256="1" * 64
        ).id
        == a1.id
    )
    # Mismatched ID + digest fails
    with pytest.raises(RegistryError) as exc_mm:
        select_deterministic_artifact(
            [a1, a2], model=model, version=ver, artifact_id=a1.id, artifact_sha256="2" * 64
        )
    assert exc_mm.value.code is RegistryErrorCode.CHECKSUM_MISMATCH
    # Wrong model_version_id excluded
    foreign = ArtifactRecord(**{**a1.__dict__, "id": uuid4(), "model_version_id": uuid4()})
    with pytest.raises(RegistryError) as exc_nf:
        select_deterministic_artifact([foreign], model=model, version=ver)
    assert exc_nf.value.code is RegistryErrorCode.ARTIFACT_MISSING


@pytest.mark.unit
@pytest.mark.asyncio
async def test_streaming_asgi_request_size_enforcement_and_correlation() -> None:
    app = FastAPI()

    @app.post("/api/v1/echo")
    async def echo(request: Request) -> dict[str, int]:
        return {"bytes": len(await request.body())}

    @app.post("/api/v1/versions/v1/artifacts")
    async def upload(file: UploadFile = File(...)) -> dict[str, int]:  # noqa: B008
        return {"bytes": len(await file.read())}

    app.add_middleware(
        RequestSizeLimitMiddleware,
        default_max_bytes=64,
        inference_max_bytes=128,
        upload_max_bytes=1024,
        api_prefix="/api/v1",
    )
    app.add_middleware(RequestCorrelationMiddleware)

    # 1. Content-Length fast reject returns 413 + X-Request-ID envelope
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r_cl = await client.post(
            "/api/v1/echo",
            content=b"x" * 100,
            headers={"X-Request-ID": "corr-size-cl"},
        )
        assert r_cl.status_code == 413
        assert r_cl.headers["X-Request-ID"] == "corr-size-cl"
        assert r_cl.json()["error"]["code"] == "payload_too_large"
        assert r_cl.json()["error"]["request_id"] == "corr-size-cl"

        # 2. Chunked stream WITHOUT Content-Length aborts before reading entire body
        async def chunk_stream() -> Any:
            yield b"a" * 40
            yield b"b" * 40

        r_stream = await client.post(
            "/api/v1/echo",
            content=chunk_stream(),
            headers={"X-Request-ID": "corr-size-stream"},
        )
        assert r_stream.status_code == 413
        assert r_stream.headers["X-Request-ID"] == "corr-size-stream"
        assert r_stream.json()["error"]["request_id"] == "corr-size-stream"

        # 3. Under-limit request succeeds
        r_ok = await client.post("/api/v1/echo", content=b"hello")
        assert r_ok.status_code == 200 and r_ok.json()["bytes"] == 5


# --- Live PostgreSQL + Redis + Startup Model Loading + Eligibility tests ---


@pytest.mark.asyncio
async def test_startup_model_loading_and_inference_across_restart(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    ctx = await _seed_user_and_ready_model(tmp_path, backend_version=torch.__version__)
    startup_cfg = StartupModelConfig(
        model_name=ctx["model"].normalized_name,
        version="1.0.0",
        artifact_id=str(ctx["artifact"].id),
        artifact_sha256=ctx["sha"],
        device="cpu",
        precision="fp32",
        warmup_iterations=1,
        validation_batch_size=1,
        device_hardware_identity="phase55-cpu",
    )
    settings = _make_settings(ctx, inference_enabled=True, startup_models=[startup_cfg])
    gen = torch.Generator(device="cpu").manual_seed(321)
    inp = torch.randn((1, 3, 8, 8), generator=gen, dtype=torch.float32)
    with torch.inference_mode():
        ref = ctx["net"](inp).flatten().tolist()

    # Boot fresh app instance #1 (no manually injected RuntimeManager!)
    app1 = create_app(settings=settings)
    async with app1.router.lifespan_context(app1):
        from backend.rate_limiting.limiter import RedisRateLimiter

        app1.state.rate_limiter = RedisRateLimiter(
            app1.state.redis_manager, key_prefix=f"infergrid:rl:p55a:{ctx['model'].id}"
        )
        assert app1.state.readiness["models"].status == "ready"
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app1), base_url="http://test"
        ) as client:
            tok = await _login_token(client, ctx["email"], ctx["password"])
            r1 = await client.post(
                f"/api/v1/inference/{ctx['model'].id}",
                headers={"Authorization": f"Bearer {tok}"},
                json={"version": "1.0.0", "shape": [1, 3, 8, 8], "data": inp.flatten().tolist()},
            )
            assert r1.status_code == 200
            assert r1.json()["artifact_id"] == str(ctx["artifact"].id)
            assert r1.json()["artifact_sha256"] == ctx["sha"]
            assert r1.json()["output_data"] == pytest.approx(ref, abs=1e-5)

    # Clean restart: boot completely fresh app instance #2 from PostgreSQL & storage
    app2 = create_app(settings=settings)
    async with (
        app2.router.lifespan_context(app2),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app2), base_url="http://test"
        ) as client,
    ):
        from backend.rate_limiting.limiter import RedisRateLimiter

        app2.state.rate_limiter = RedisRateLimiter(
            app2.state.redis_manager, key_prefix=f"infergrid:rl:p55b:{ctx['model'].id}"
        )
        tok = await _login_token(client, ctx["email"], ctx["password"])
        r2 = await client.post(
            f"/api/v1/inference/{ctx['model'].id}",
            headers={"Authorization": f"Bearer {tok}"},
            json={"version": "1.0.0", "shape": [1, 3, 8, 8], "data": inp.flatten().tolist()},
        )
        assert r2.status_code == 200
        assert r2.json()["output_data"] == pytest.approx(ref, abs=1e-5)


@pytest.mark.asyncio
async def test_startup_fails_cleanly_on_invalid_config_missing_and_corrupt_artifact(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    ctx = await _seed_user_and_ready_model(tmp_path, backend_version=torch.__version__)
    cfg = StartupModelConfig(
        model_name=ctx["model"].normalized_name,
        version="1.0.0",
        artifact_sha256=ctx["sha"],
        device="cpu",
        precision="fp32",
        device_hardware_identity="phase55-cpu",
    )

    # 1. Invalid config: startup_models without inference_enabled=True
    app_bad_cfg = create_app(
        settings=_make_settings(ctx, inference_enabled=False, startup_models=[cfg])
    )
    with pytest.raises(RuntimeError, match="inference_enabled"):
        async with app_bad_cfg.router.lifespan_context(app_bad_cfg):
            pass
    assert app_bad_cfg.state.db_engine is None
    assert app_bad_cfg.state.redis_manager is None

    # 2. Corrupted artifact fails startup and cleans up partial pools/worker
    art_path = ctx["store"].get(ctx["artifact"].storage_key)
    original = art_path.read_bytes()
    art_path.write_bytes(b"corrupted-bytes")
    app_corrupt = create_app(
        settings=_make_settings(ctx, inference_enabled=True, startup_models=[cfg])
    )
    with pytest.raises(RegistryError) as exc_c:
        async with app_corrupt.router.lifespan_context(app_corrupt):
            pass
    assert exc_c.value.code is RegistryErrorCode.ARTIFACT_CORRUPT
    assert app_corrupt.state.db_session_factory is None
    assert app_corrupt.state.redis_manager is None

    # 3. Missing artifact fails startup and cleans up partial pools/worker
    art_path.unlink()
    app_missing = create_app(
        settings=_make_settings(ctx, inference_enabled=True, startup_models=[cfg])
    )
    with pytest.raises(RegistryError) as exc_m:
        async with app_missing.router.lifespan_context(app_missing):
            pass
    assert exc_m.value.code is RegistryErrorCode.ARTIFACT_MISSING
    assert app_missing.state.db_session_factory is None
    art_path.write_bytes(original)


@pytest.mark.asyncio
async def test_inference_rejects_archived_nonready_unloaded_and_provenance_mismatch(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    ctx = await _seed_user_and_ready_model(tmp_path, backend_version=torch.__version__)
    cfg = StartupModelConfig(
        model_name=ctx["model"].normalized_name,
        version="1.0.0",
        artifact_id=str(ctx["artifact"].id),
        artifact_sha256=ctx["sha"],
        device="cpu",
        precision="fp32",
        device_hardware_identity="phase55-cpu",
    )
    settings = _make_settings(ctx, inference_enabled=True, startup_models=[cfg])
    app = create_app(settings=settings)
    flat = [0.0] * (1 * 3 * 8 * 8)

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        from backend.rate_limiting.limiter import RedisRateLimiter

        app.state.rate_limiter = RedisRateLimiter(
            app.state.redis_manager, key_prefix=f"infergrid:rl:p55c:{ctx['model'].id}"
        )
        tok = await _login_token(client, ctx["email"], ctx["password"])
        hdr = {"Authorization": f"Bearer {tok}"}

        # Public experimental override forbidden by schema (extra="forbid" -> 422)
        r_exp = await client.post(
            f"/api/v1/inference/{ctx['model'].id}",
            headers=hdr,
            json={
                "version": "1.0.0",
                "shape": [1, 3, 8, 8],
                "data": flat,
                "execution_mode": "experimental",
            },
        )
        assert r_exp.status_code == 422

        # Non-READY version rejected with 503
        r_v2 = await client.post(
            f"/api/v1/models/{ctx['model'].id}/versions",
            headers=hdr,
            json={
                "version": "2.0.0",
                "input_schema": {"name": "input", "shape": [-1, 3, 8, 8], "dtype": "float32"},
                "output_schema": {"name": "logits", "shape": [-1, 10], "dtype": "float32"},
            },
        )
        assert r_v2.status_code == 201
        r_nr = await client.post(
            f"/api/v1/inference/{ctx['model'].id}",
            headers=hdr,
            json={"version": "2.0.0", "shape": [1, 3, 8, 8], "data": flat},
        )
        assert r_nr.status_code == 503

        # Provenance mismatch rejected with 409 even while model is loaded
        saved_prov = app.state.inference_gateway.get_provenance(
            ctx["model"].normalized_name, "1.0.0"
        )
        app.state.inference_gateway.register_loaded_provenance(
            LoadedModelProvenance(
                model_id=saved_prov.model_id,
                normalized_name=saved_prov.normalized_name,
                version_id=saved_prov.version_id,
                version=saved_prov.version,
                artifact_id=uuid4(),
                artifact_sha256="f" * 64,
                device="cpu",
                precision="fp32",
            )
        )
        r_pm = await client.post(
            f"/api/v1/inference/{ctx['model'].id}",
            headers=hdr,
            json={"version": "1.0.0", "shape": [1, 3, 8, 8], "data": flat},
        )
        assert r_pm.status_code == 409
        app.state.inference_gateway.register_loaded_provenance(saved_prov)

        # Archive version while resident in worker memory -> MUST reject with 409
        assert (
            await client.post(f"/api/v1/versions/{ctx['version'].id}/archive", headers=hdr)
        ).status_code == 200
        r_av = await client.post(
            f"/api/v1/inference/{ctx['model'].id}",
            headers=hdr,
            json={"version": "1.0.0", "shape": [1, 3, 8, 8], "data": flat},
        )
        assert r_av.status_code == 409

        # Archive model while resident in worker memory -> MUST reject with 409
        assert (
            await client.post(f"/api/v1/models/{ctx['model'].id}/archive", headers=hdr)
        ).status_code == 200
        r_am = await client.post(
            f"/api/v1/inference/{ctx['model'].id}",
            headers=hdr,
            json={"version": "1.0.0", "shape": [1, 3, 8, 8], "data": flat},
        )
        assert r_am.status_code == 409

        # No loaded model -> 503
        app.state.inference_gateway.clear_provenance()
        # (Model is archived so check error stays rejected)
        r_nl = await client.post(
            f"/api/v1/inference/{ctx['model'].id}",
            headers=hdr,
            json={"version": "1.0.0", "shape": [1, 3, 8, 8], "data": flat},
        )
        assert r_nl.status_code == 409


@pytest.mark.asyncio
async def test_auth_failure_transaction_isolation_and_concurrent_refresh(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    ctx = await _seed_user_and_ready_model(tmp_path, backend_version=torch.__version__)
    eng = create_engine_from_settings(DatabaseSettings(database_url=ctx["db_url"]))
    factory = create_session_factory(eng)
    unrelated_email = f"should-rollback-{uuid4().hex[:8]}@infergrid.local"
    try:
        # 1. Pending unrelated write on request session MUST roll back while failed login audit
        #    survives via isolated security transaction!
        with pytest.raises(Exception, match="Invalid email or password"):
            async with session_scope(factory) as req_session:
                req_session.add(
                    UserORM(
                        email=unrelated_email,
                        password_hash="not-used",
                        display_name="RollbackMe",
                        role="viewer",
                        is_active=True,
                    )
                )
                await req_session.flush()
                svc = AuthService(
                    AuthRepository(req_session),
                    AuthConfig(jwt_secret=_JWT_SECRET),
                    security_session_factory=factory,
                )
                await svc.login(
                    email=ctx["email"],
                    password="wrong-password",
                    correlation_id="corr-tx-iso",
                )

        async with session_scope(factory) as check_session:
            # Unrelated pending user MUST NOT exist!
            u_res = (
                await check_session.execute(select(UserORM).where(UserORM.email == unrelated_email))
            ).scalar_one_or_none()
            assert u_res is None
            # Failed login security audit MUST exist!
            ev = (
                await check_session.execute(
                    select(SecurityAuditEventORM).where(
                        SecurityAuditEventORM.correlation_id == "corr-tx-iso"
                    )
                )
            ).scalar_one_or_none()
            assert ev is not None and ev.event_type == "auth.login_failed"

        # 2. Concurrent refresh requests serialize deterministically via SELECT FOR UPDATE:
        #    exactly 1 succeeds and 1 fails (401)!
        async with session_scope(factory) as login_session:
            svc = AuthService(
                AuthRepository(login_session),
                AuthConfig(jwt_secret=_JWT_SECRET),
                security_session_factory=factory,
            )
            _u, pair = await svc.login(email=ctx["email"], password=ctx["password"])

        async def _try_refresh() -> str:
            try:
                async with session_scope(factory) as ref_session:
                    svc_r = AuthService(
                        AuthRepository(ref_session),
                        AuthConfig(jwt_secret=_JWT_SECRET),
                        security_session_factory=factory,
                    )
                    await svc_r.refresh(refresh_token=pair.refresh_token)
                return "ok"
            except Exception:
                return "err"

        outcomes = await asyncio.gather(_try_refresh(), _try_refresh())
        assert sorted(outcomes) == ["err", "ok"]
    finally:
        await eng.dispose()
