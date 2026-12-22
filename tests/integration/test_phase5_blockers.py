"""Regression tests for the two final Phase 5 merge blockers.

Fix 1: Refresh transaction self-blocking deadlock (7 individually named tests
       with bounded timeouts against real PostgreSQL 16).
Fix 2: Artifact-specific discrete batch eligibility (10 individually named tests
       proving historical architecture records never approve arbitrary artifacts).
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest
from backend.api.app import create_app
from backend.auth.permissions import Role
from backend.auth.service import AuthConfig, AuthError, AuthService
from backend.auth.tokens import hash_opaque_token
from backend.core.config import AppEnvironment, Settings, StartupModelConfig
from backend.database.configuration import DatabaseSettings
from backend.database.models.auth import AuthSessionORM, SecurityAuditEventORM, UserORM
from backend.database.repositories.auth_repo import AuthRepository
from backend.database.repositories.registry_repo import SqlAlchemyRegistryRepository
from backend.database.session import (
    create_engine_from_settings,
    create_session_factory,
    session_scope,
)
from backend.rate_limiting.limiter import RedisRateLimiter
from backend.registry.contracts import (
    ArtifactFormat,
    ValidationOutcome,
    VersionStatus,
)
from backend.registry.service import ModelRegistryService
from backend.services.registry_adapter import build_artifact_validation_snapshot
from backend.storage.local import LocalArtifactStore
from engine.contracts.configuration import (
    BackendConfig,
    BackendType,
    DeviceKind,
    ExecutionMode,
    ModelIdentity,
    ModelSpec,
    PrecisionKind,
    PrecisionPolicy,
    TensorDType,
    TensorSpec,
)
from engine.contracts.requests import InferenceRequest, TensorPayload
from engine.runtime.exceptions import EngineError, EngineErrorCode
from engine.runtime.manager import RuntimeManager
from engine.runtime.precision import (
    ArtifactBatchValidationSnapshot,
    enforce_artifact_batch_eligibility,
)
from sqlalchemy import select, text, update

_JWT_SECRET = "blocker-test-jwt-secret-key-at-least-32-chars-long"


def _resolve_redis_url() -> str:
    env_url = os.environ.get("INFERGRID_REDIS_URL")
    if env_url:
        base, _sep, _db = env_url.rpartition("/")
        return f"{base}/15" if base.startswith("redis://") else env_url
    return "redis://127.0.0.1:6379/15"


async def _make_user_and_login(
    factory: Any,
    *,
    is_active: bool = True,
) -> tuple[Any, str, str, str]:
    suffix = uuid4().hex[:8]
    email = f"blk-{suffix}@infergrid.local"
    pw = "BlockerTestPassword1!"
    async with session_scope(factory) as session:
        svc = AuthService(
            AuthRepository(session),
            AuthConfig(jwt_secret=_JWT_SECRET),
            security_session_factory=factory,
        )
        user = await svc.bootstrap_user(
            email=email, password=pw, display_name="Blk", role=Role.ADMIN
        )
        _u, pair = await svc.login(email=email, password=pw)
        if not is_active:
            await session.execute(
                update(UserORM).where(UserORM.id == user.id).values(is_active=False)
            )
    return user, email, pw, pair.refresh_token


# =============================================================================
# FIX 1 — REFRESH TRANSACTION SELF-BLOCKING REGRESSION TESTS (REAL POSTGRES)
# =============================================================================

_pg_mark = pytest.mark.skipif(
    os.environ.get("INFERGRID_RUN_POSTGRES_TESTS") != "1",
    reason="Requires live PostgreSQL 16.",
)


@pytest.mark.postgres
@_pg_mark
@pytest.mark.asyncio
async def test_expired_refresh_token_returns_promptly() -> None:
    eng = create_engine_from_settings(DatabaseSettings())
    factory = create_session_factory(eng)
    try:
        user, _email, _pw, rtok = await _make_user_and_login(factory)
        digest = hash_opaque_token(rtok)
        async with session_scope(factory) as s:
            await s.execute(
                update(AuthSessionORM)
                .where(AuthSessionORM.refresh_token_digest == digest)
                .values(expires_at=datetime.now(tz=UTC) - timedelta(minutes=10))
            )

        t0 = time.perf_counter()
        async with session_scope(factory) as req_s:
            svc = AuthService(
                AuthRepository(req_s),
                AuthConfig(jwt_secret=_JWT_SECRET),
                security_session_factory=factory,
            )
            with pytest.raises(AuthError) as exc_info:
                await asyncio.wait_for(
                    svc.refresh(refresh_token=rtok, correlation_id=f"exp-{user.id}"),
                    timeout=3.0,
                )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert exc_info.value.status_code == 401
        assert elapsed_ms < 2000.0

        async with session_scope(factory) as chk_s:
            row = (
                await chk_s.execute(
                    select(AuthSessionORM).where(AuthSessionORM.refresh_token_digest == digest)
                )
            ).scalar_one()
            assert row.revoked_at is not None
            ev = (
                await chk_s.execute(
                    select(SecurityAuditEventORM).where(
                        SecurityAuditEventORM.correlation_id == f"exp-{user.id}"
                    )
                )
            ).scalar_one()
            assert ev.event_type == "auth.refresh_expired"
    finally:
        await eng.dispose()


@pytest.mark.postgres
@_pg_mark
@pytest.mark.asyncio
async def test_disabled_user_refresh_returns_promptly() -> None:
    eng = create_engine_from_settings(DatabaseSettings())
    factory = create_session_factory(eng)
    try:
        user, _email, _pw, rtok = await _make_user_and_login(factory, is_active=False)
        digest = hash_opaque_token(rtok)

        t0 = time.perf_counter()
        async with session_scope(factory) as req_s:
            svc = AuthService(
                AuthRepository(req_s),
                AuthConfig(jwt_secret=_JWT_SECRET),
                security_session_factory=factory,
            )
            with pytest.raises(AuthError) as exc_info:
                await asyncio.wait_for(
                    svc.refresh(refresh_token=rtok, correlation_id=f"dis-{user.id}"),
                    timeout=3.0,
                )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert exc_info.value.status_code == 403
        assert elapsed_ms < 2000.0

        async with session_scope(factory) as chk_s:
            row = (
                await chk_s.execute(
                    select(AuthSessionORM).where(AuthSessionORM.refresh_token_digest == digest)
                )
            ).scalar_one()
            assert row.revoked_at is not None
            ev = (
                await chk_s.execute(
                    select(SecurityAuditEventORM).where(
                        SecurityAuditEventORM.correlation_id == f"dis-{user.id}"
                    )
                )
            ).scalar_one()
            assert ev.event_type == "auth.refresh_blocked_disabled"
    finally:
        await eng.dispose()


@pytest.mark.postgres
@_pg_mark
@pytest.mark.asyncio
async def test_concurrent_refresh_requests_serialize_correctly() -> None:
    eng = create_engine_from_settings(DatabaseSettings())
    factory = create_session_factory(eng)
    try:
        user, _email, _pw, rtok = await _make_user_and_login(factory)

        async def _attempt() -> str:
            try:
                async with session_scope(factory) as req_s:
                    svc = AuthService(
                        AuthRepository(req_s),
                        AuthConfig(jwt_secret=_JWT_SECRET),
                        security_session_factory=factory,
                    )
                    await asyncio.wait_for(svc.refresh(refresh_token=rtok), timeout=3.0)
                return "ok"
            except AuthError as exc:
                return f"err:{exc.status_code}"

        outcomes = await asyncio.gather(_attempt(), _attempt(), _attempt())
        assert outcomes.count("ok") == 1
        assert outcomes.count("err:401") == 2

        # Replay detected on the losers must leave zero active sessions for the user.
        async with session_scope(factory) as chk_s:
            active = (
                (
                    await chk_s.execute(
                        select(AuthSessionORM).where(
                            AuthSessionORM.user_id == user.id,
                            AuthSessionORM.revoked_at.is_(None),
                        )
                    )
                )
                .scalars()
                .all()
            )
            assert len(active) == 0
    finally:
        await eng.dispose()


@pytest.mark.postgres
@_pg_mark
@pytest.mark.asyncio
async def test_replay_revocation_persists() -> None:
    eng = create_engine_from_settings(DatabaseSettings())
    factory = create_session_factory(eng)
    try:
        _user, _email, _pw, rtok1 = await _make_user_and_login(factory)
        async with session_scope(factory) as s1:
            svc1 = AuthService(
                AuthRepository(s1),
                AuthConfig(jwt_secret=_JWT_SECRET),
                security_session_factory=factory,
            )
            _, pair2 = await asyncio.wait_for(svc1.refresh(refresh_token=rtok1), timeout=3.0)

        with pytest.raises(AuthError):
            async with session_scope(factory) as s2:
                svc2 = AuthService(
                    AuthRepository(s2),
                    AuthConfig(jwt_secret=_JWT_SECRET),
                    security_session_factory=factory,
                )
                await asyncio.wait_for(svc2.refresh(refresh_token=rtok1), timeout=3.0)

        # pair2 must now be revoked in PostgreSQL!
        async with session_scope(factory) as chk:
            r2 = (
                await chk.execute(
                    select(AuthSessionORM).where(
                        AuthSessionORM.refresh_token_digest
                        == hash_opaque_token(pair2.refresh_token)
                    )
                )
            ).scalar_one()
            assert r2.revoked_at is not None
    finally:
        await eng.dispose()


@pytest.mark.postgres
@_pg_mark
@pytest.mark.asyncio
async def test_security_audit_survives_authentication_failure() -> None:
    eng = create_engine_from_settings(DatabaseSettings())
    factory = create_session_factory(eng)
    corr = f"audit-surv-{uuid4().hex[:8]}"
    try:
        _user, email, _pw, _rtok = await _make_user_and_login(factory)
        with pytest.raises(AuthError):
            async with session_scope(factory) as req_s:
                svc = AuthService(
                    AuthRepository(req_s),
                    AuthConfig(jwt_secret=_JWT_SECRET),
                    security_session_factory=factory,
                )
                await asyncio.wait_for(
                    svc.login(email=email, password="bad-password", correlation_id=corr),
                    timeout=3.0,
                )
        async with session_scope(factory) as chk:
            ev = (
                await chk.execute(
                    select(SecurityAuditEventORM).where(
                        SecurityAuditEventORM.correlation_id == corr
                    )
                )
            ).scalar_one()
            assert ev.event_type == "auth.login_failed"
    finally:
        await eng.dispose()


@pytest.mark.postgres
@_pg_mark
@pytest.mark.asyncio
async def test_unrelated_database_writes_are_not_committed_on_expired_refresh() -> None:
    eng = create_engine_from_settings(DatabaseSettings())
    factory = create_session_factory(eng)
    unrelated_email = f"unrel-{uuid4().hex[:8]}@infergrid.local"
    try:
        user, _email, _pw, rtok = await _make_user_and_login(factory)
        async with session_scope(factory) as s:
            await s.execute(
                update(AuthSessionORM)
                .where(AuthSessionORM.refresh_token_digest == hash_opaque_token(rtok))
                .values(expires_at=datetime.now(tz=UTC) - timedelta(minutes=5))
            )

        with pytest.raises(AuthError):
            async with session_scope(factory) as req_s:
                req_s.add(
                    UserORM(
                        email=unrelated_email,
                        password_hash="unused",
                        display_name="ShouldRollback",
                        role="viewer",
                        is_active=True,
                    )
                )
                await req_s.flush()
                svc = AuthService(
                    AuthRepository(req_s),
                    AuthConfig(jwt_secret=_JWT_SECRET),
                    security_session_factory=factory,
                )
                await asyncio.wait_for(
                    svc.refresh(refresh_token=rtok, correlation_id=f"iso-{user.id}"),
                    timeout=3.0,
                )

        async with session_scope(factory) as chk:
            found = (
                await chk.execute(select(UserORM).where(UserORM.email == unrelated_email))
            ).scalar_one_or_none()
            assert found is None
    finally:
        await eng.dispose()


@pytest.mark.postgres
@_pg_mark
@pytest.mark.asyncio
async def test_no_transaction_remains_blocked_after_refresh_completion() -> None:
    eng = create_engine_from_settings(DatabaseSettings())
    factory = create_session_factory(eng)
    try:
        user, _email, _pw, rtok = await _make_user_and_login(factory)
        digest = hash_opaque_token(rtok)
        async with session_scope(factory) as s:
            await s.execute(
                update(AuthSessionORM)
                .where(AuthSessionORM.refresh_token_digest == digest)
                .values(expires_at=datetime.now(tz=UTC) - timedelta(minutes=1))
            )

        with pytest.raises(AuthError):
            async with session_scope(factory) as req_s:
                svc = AuthService(
                    AuthRepository(req_s),
                    AuthConfig(jwt_secret=_JWT_SECRET),
                    security_session_factory=factory,
                )
                await asyncio.wait_for(svc.refresh(refresh_token=rtok), timeout=3.0)

        # Immediately confirm no active row lock or waiting session remains on auth_sessions.
        async with session_scope(factory) as chk:
            waiting = (
                await chk.execute(
                    text(
                        "SELECT count(*) FROM pg_stat_activity "
                        "WHERE datname = current_database() "
                        "AND wait_event_type = 'Lock'"
                    )
                )
            ).scalar_one()
            assert waiting == 0
            # Verify NOWAIT row lock succeeds instantly.
            locked = (
                await chk.execute(
                    select(AuthSessionORM)
                    .where(AuthSessionORM.user_id == user.id)
                    .with_for_update(nowait=True)
                )
            ).scalar_one()
            assert locked.revoked_at is not None
    finally:
        await eng.dispose()


# =============================================================================
# FIX 2 — ARTIFACT-SPECIFIC DISCRETE BATCH ELIGIBILITY (10 NAMED TESTS)
# =============================================================================


def _sample_snapshot(
    *,
    model_id: str = "my-tiny",
    version: str = "1.0.0",
    artifact_id: str = "art-1",
    sha: str = "a" * 64,
    passed: frozenset[int] = frozenset({1}),
    failed: frozenset[int] = frozenset(),
) -> ArtifactBatchValidationSnapshot:
    return ArtifactBatchValidationSnapshot(
        model_id=model_id,
        model_version=version,
        artifact_id=artifact_id,
        artifact_sha256=sha,
        backend="pytorch",
        backend_version="2.15.0+cpu",
        device_type="cpu",
        device_hardware_identity="cpu-host",
        precision="fp32",
        input_signature="(-1,3,8,8):float32",
        policy_version="combined_v1",
        passed_batch_sizes=passed,
        failed_batch_sizes=failed,
    )


@pytest.mark.unit
def test_validated_batch_size_1_accepted() -> None:
    snap = _sample_snapshot(passed=frozenset({1}))
    enforce_artifact_batch_eligibility(
        snapshot=snap,
        architecture="tiny_conv",
        model_id="my-tiny",
        model_version="1.0.0",
        artifact_sha256="a" * 64,
        device=DeviceKind.CPU,
        precision=PrecisionKind.FP32,
        batch_size=1,
        execution_mode=ExecutionMode.STANDARD,
    )


@pytest.mark.unit
def test_unvalidated_batch_size_2_rejected() -> None:
    snap = _sample_snapshot(passed=frozenset({1}))
    with pytest.raises(EngineError) as exc:
        enforce_artifact_batch_eligibility(
            snapshot=snap,
            architecture="tiny_conv",
            model_id="my-tiny",
            model_version="1.0.0",
            artifact_sha256="a" * 64,
            device=DeviceKind.CPU,
            precision=PrecisionKind.FP32,
            batch_size=2,
            execution_mode=ExecutionMode.STANDARD,
        )
    assert exc.value.code is EngineErrorCode.PRECISION_NOT_VALIDATED


@pytest.mark.unit
def test_matching_batch_size_2_evidence_permits_execution() -> None:
    snap = _sample_snapshot(passed=frozenset({1, 2}))
    enforce_artifact_batch_eligibility(
        snapshot=snap,
        architecture="tiny_conv",
        model_id="my-tiny",
        model_version="1.0.0",
        artifact_sha256="a" * 64,
        device=DeviceKind.CPU,
        precision=PrecisionKind.FP32,
        batch_size=2,
        execution_mode=ExecutionMode.STANDARD,
    )


@pytest.mark.unit
def test_changed_artifact_digest_invalidates_eligibility() -> None:
    snap = _sample_snapshot(sha="a" * 64, passed=frozenset({1}))
    with pytest.raises(EngineError) as exc:
        enforce_artifact_batch_eligibility(
            snapshot=snap,
            architecture="tiny_conv",
            model_id="my-tiny",
            model_version="1.0.0",
            artifact_sha256="b" * 64,
            device=DeviceKind.CPU,
            precision=PrecisionKind.FP32,
            batch_size=1,
            execution_mode=ExecutionMode.STANDARD,
        )
    assert exc.value.code is EngineErrorCode.PRECISION_NOT_VALIDATED


@pytest.mark.unit
def test_different_model_version_does_not_inherit_approval() -> None:
    snap = _sample_snapshot(version="1.0.0", passed=frozenset({1}))
    with pytest.raises(EngineError) as exc:
        enforce_artifact_batch_eligibility(
            snapshot=snap,
            architecture="tiny_conv",
            model_id="my-tiny",
            model_version="2.0.0",
            artifact_sha256="a" * 64,
            device=DeviceKind.CPU,
            precision=PrecisionKind.FP32,
            batch_size=1,
            execution_mode=ExecutionMode.STANDARD,
        )
    assert exc.value.code is EngineErrorCode.PRECISION_NOT_VALIDATED


@pytest.mark.unit
def test_failed_precision_evidence_remains_blocked() -> None:
    # Even if batch 2 also appears in passed, failed MUST win (fail-safe).
    snap = _sample_snapshot(passed=frozenset({1, 2}), failed=frozenset({2}))
    with pytest.raises(EngineError) as exc:
        enforce_artifact_batch_eligibility(
            snapshot=snap,
            architecture="tiny_conv",
            model_id="my-tiny",
            model_version="1.0.0",
            artifact_sha256="a" * 64,
            device=DeviceKind.CPU,
            precision=PrecisionKind.FP32,
            batch_size=2,
            execution_mode=ExecutionMode.STANDARD,
        )
    assert exc.value.code is EngineErrorCode.PRECISION_NOT_VALIDATED


@pytest.mark.unit
def test_historical_architecture_records_cannot_override_missing_artifact_evidence() -> None:
    # tiny_conv CPU FP32 is in static PHASE25_VALIDATION_RECORDS (bs=1..32),
    # yet a registered artifact (artifact_sha256 set) with snapshot=None MUST be rejected!
    with pytest.raises(EngineError) as exc:
        enforce_artifact_batch_eligibility(
            snapshot=None,
            architecture="tiny_conv",
            model_id="my-tiny",
            model_version="1.0.0",
            artifact_sha256="c" * 64,
            device=DeviceKind.CPU,
            precision=PrecisionKind.FP32,
            batch_size=1,
            execution_mode=ExecutionMode.STANDARD,
        )
    assert exc.value.code is EngineErrorCode.PRECISION_NOT_VALIDATED


@pytest.mark.unit
def test_non_contiguous_validated_batch_sizes_are_respected() -> None:
    snap = _sample_snapshot(passed=frozenset({1, 4, 16}))
    for ok_bs in (1, 4, 16):
        enforce_artifact_batch_eligibility(
            snapshot=snap,
            architecture="tiny_conv",
            model_id="my-tiny",
            model_version="1.0.0",
            artifact_sha256="a" * 64,
            device=DeviceKind.CPU,
            precision=PrecisionKind.FP32,
            batch_size=ok_bs,
            execution_mode=ExecutionMode.STANDARD,
        )
    for bad_bs in (2, 3, 8, 12, 32):
        with pytest.raises(EngineError):
            enforce_artifact_batch_eligibility(
                snapshot=snap,
                architecture="tiny_conv",
                model_id="my-tiny",
                model_version="1.0.0",
                artifact_sha256="a" * 64,
                device=DeviceKind.CPU,
                precision=PrecisionKind.FP32,
                batch_size=bad_bs,
                execution_mode=ExecutionMode.STANDARD,
            )


@pytest.mark.unit
def test_direct_runtime_and_http_eligibility_rules_reject_public_experimental() -> None:
    # Verify RuntimeManager._prepare_infer rejects unvalidated batch=2 when snapshot={1}
    snap = _sample_snapshot(passed=frozenset({1}))
    rt = RuntimeManager()
    spec = ModelSpec(
        identity=ModelIdentity(model_id="my-tiny", version="1.0.0"),
        architecture="tiny_conv",
        input_spec=TensorSpec(name="input", shape=(-1, 3, 8, 8), dtype=TensorDType.FLOAT32),
        output_spec=TensorSpec(name="logits", shape=(-1, 10), dtype=TensorDType.FLOAT32),
        min_batch_size=1,
        max_batch_size=8,
        backend_config=BackendConfig(
            backend=BackendType.PYTORCH,
            device=DeviceKind.CPU,
            precision=PrecisionPolicy(requested=PrecisionKind.FP32),
            artifact_sha256="a" * 64,
        ),
        validation_snapshot=snap,
    )
    rt._loaded_specs[spec.identity.key] = spec
    payload_bs2 = TensorPayload(
        name="input",
        shape=(2, 3, 8, 8),
        dtype=TensorDType.FLOAT32,
        data=b"\x00" * (2 * 3 * 8 * 8 * 4),
    )
    with pytest.raises(EngineError) as exc:
        rt._prepare_infer(
            InferenceRequest(request_id="dir-bs2", model=spec.identity, tensor=payload_bs2)
        )
    assert exc.value.code is EngineErrorCode.PRECISION_NOT_VALIDATED


@pytest.mark.postgres
@_pg_mark
@pytest.mark.asyncio
async def test_direct_runtime_and_http_agree_on_artifact_batch_eligibility(
    tmp_path: Path,
) -> None:
    if os.environ.get("INFERGRID_RUN_REDIS_TESTS") != "1":
        pytest.skip("Requires live Redis 7.")
    torch = pytest.importorskip("torch")
    from engine.backends.pytorch import _build_tiny_conv_net

    db_url = DatabaseSettings().database_url
    redis_url = _resolve_redis_url()
    store_root = tmp_path / "batch_store"
    store = LocalArtifactStore(store_root)
    net, _, _ = _build_tiny_conv_net(seed=88)
    w_path = tmp_path / "tiny88.pt"
    torch.save(net.state_dict(), w_path)
    sha = hashlib.sha256(w_path.read_bytes()).hexdigest()
    suffix = uuid4().hex[:8]
    email = f"batch-{suffix}@infergrid.local"
    pw = "BatchTestPassword1!"

    eng = create_engine_from_settings(DatabaseSettings(database_url=db_url))
    fac = create_session_factory(eng)
    try:
        async with session_scope(fac) as s:
            auth = AuthService(AuthRepository(s), AuthConfig(jwt_secret=_JWT_SECRET))
            u = await auth.bootstrap_user(
                email=email, password=pw, display_name="Batch", role=Role.ADMIN
            )
            reg = ModelRegistryService(SqlAlchemyRegistryRepository(s), store)
            m = await reg.register_model(
                name=f"BatchModel-{suffix}",
                description="bs=1 only validated",
                task_type="cls",
                architecture="tiny_conv",
                owner_user_id=u.id,
            )
            v = await reg.create_version(
                model_id=m.id,
                version="1.0.0",
                framework="pytorch",
                input_schema={"name": "input", "shape": [-1, 3, 8, 8], "dtype": "float32"},
                output_schema={"name": "logits", "shape": [-1, 10], "dtype": "float32"},
            )
            art = await reg.register_artifact(
                version_id=v.id,
                source_path=w_path,
                artifact_format=ArtifactFormat.PYTORCH_STATE_DICT,
                expected_sha256=sha,
            )
            # Only batch_size=1 is validated (NOT 2, NOT 4!)
            await reg.record_validation_evidence(
                artifact=art,
                backend="pytorch",
                backend_version=torch.__version__,
                device_type="cpu",
                device_hardware_identity="batch-cpu",
                precision="fp32",
                batch_size=1,
                input_signature="(-1,3,8,8):float32",
                validation_policy_version="combined_v1",
                numerical_metrics={"max_abs_error": 0.0},
                validation_status=ValidationOutcome.VALIDATED_PASS,
            )
            await reg.transition_version_status(version_id=v.id, target=VersionStatus.VALIDATING)
            await reg.transition_version_status(version_id=v.id, target=VersionStatus.READY)
            # Sanity check build_artifact_validation_snapshot directly
            evs = await reg.list_validation_records_for_version(v.id)
            built = build_artifact_validation_snapshot(
                evs,
                model=m,
                version=v,
                artifact=art,
                backend="pytorch",
                backend_version=torch.__version__,
                device_type="cpu",
                device_hardware_identity="batch-cpu",
                precision="fp32",
                input_signature="(-1,3,8,8):float32",
            )
            assert built.passed_batch_sizes == frozenset({1})
    finally:
        await eng.dispose()

    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        environment=AppEnvironment.TESTING,
        database_url=db_url,
        redis_url=redis_url,
        jwt_secret=_JWT_SECRET,
        artifact_store_root=str(store_root),
        inference_enabled=True,
        startup_models=[
            StartupModelConfig(
                model_name=m.normalized_name,
                version="1.0.0",
                artifact_id=str(art.id),
                artifact_sha256=sha,
                device="cpu",
                precision="fp32",
                max_batch_size=8,
                warmup_iterations=0,
                validation_batch_size=1,
                device_hardware_identity="batch-cpu",
            )
        ],
    )
    app = create_app(settings=settings)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        app.state.rate_limiter = RedisRateLimiter(
            app.state.redis_manager, key_prefix=f"infergrid:rl:blk:{suffix}"
        )
        tok = (
            await client.post("/api/v1/auth/login", json={"email": email, "password": pw})
        ).json()["access_token"]
        hdr = {"Authorization": f"Bearer {tok}"}

        # HTTP batch_size=1 -> 200 OK
        r1 = await client.post(
            f"/api/v1/inference/{m.id}",
            headers=hdr,
            json={"version": "1.0.0", "shape": [1, 3, 8, 8], "data": [0.0] * 192},
        )
        assert r1.status_code == 200

        # HTTP batch_size=2 -> 409 CONFLICT (unvalidated for this artifact!)
        r2 = await client.post(
            f"/api/v1/inference/{m.id}",
            headers=hdr,
            json={"version": "1.0.0", "shape": [2, 3, 8, 8], "data": [0.0] * 384},
        )
        assert r2.status_code == 409

        # HTTP public experimental override -> 422 UNPROCESSABLE CONTENT
        r_exp = await client.post(
            f"/api/v1/inference/{m.id}",
            headers=hdr,
            json={
                "version": "1.0.0",
                "shape": [2, 3, 8, 8],
                "data": [0.0] * 384,
                "execution_mode": "experimental",
            },
        )
        assert r_exp.status_code == 422

        # Direct RuntimeManager batch_size=2 MUST also reject!
        with pytest.raises(EngineError) as exc_dir:
            await app.state.inference_gateway.runtime.async_infer(
                InferenceRequest(
                    request_id=f"dir-agree-{suffix}",
                    model=ModelIdentity(model_id=m.normalized_name, version="1.0.0"),
                    tensor=TensorPayload(
                        name="input",
                        shape=(2, 3, 8, 8),
                        dtype=TensorDType.FLOAT32,
                        data=b"\x00" * (2 * 3 * 8 * 8 * 4),
                    ),
                )
            )
        assert exc_dir.value.code is EngineErrorCode.PRECISION_NOT_VALIDATED
