"""Regression tests for Phase 11.2.2 cross-phase security, scheduler & CUDA ownership fixes."""

from __future__ import annotations

import asyncio
import io
import json
import struct
import threading
from uuid import uuid4

import pytest

np = pytest.importorskip("numpy")

from backend.api.app import create_app  # noqa: E402
from backend.api.routes_v1.inference import _SAFE_ENGINE_ERROR_MESSAGES  # noqa: E402
from backend.core.config import AppEnvironment, LogFormat, LogLevel, Settings  # noqa: E402
from backend.core.logging import REDACTED, configure_logging, get_logger  # noqa: E402
from backend.services.metadata_cache import (  # noqa: E402
    ImmutableArtifactDescriptor,
    ImmutableMetadataCache,
)
from engine.batching.contracts import BatchingConfig  # noqa: E402
from engine.batching.scheduler import DynamicBatchScheduler  # noqa: E402
from engine.contracts.configuration import (  # noqa: E402
    BackendConfig,
    BackendType,
    DeviceKind,
    ModelIdentity,
    ModelSpec,
    PrecisionKind,
    PrecisionPolicy,
    TensorDType,
    TensorSpec,
)
from engine.contracts.requests import InferenceRequest, TensorPayload  # noqa: E402
from engine.contracts.responses import InferenceResponse  # noqa: E402
from engine.native.availability import load_native_module  # noqa: E402
from engine.runtime.exceptions import EngineError, EngineErrorCode  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


def _make_desc() -> ImmutableArtifactDescriptor:
    return ImmutableArtifactDescriptor(
        model_id=uuid4(),
        version_id=uuid4(),
        version="1.0.0",
        framework="pytorch",
        input_schema={},
        output_schema={},
        artifact_id=uuid4(),
        artifact_format="pt",
        sha256_digest="a" * 64,
        size_bytes=128,
    )


def _make_spec(instance_id: str = "p1122") -> ModelSpec:
    return ModelSpec(
        identity=ModelIdentity(model_id="tiny_conv", version="1.0.0", instance_id=instance_id),
        architecture="tiny_conv",
        input_spec=TensorSpec(name="input", shape=(-1, 3, 2, 2), dtype=TensorDType.FLOAT32),
        output_spec=TensorSpec(name="output", shape=(-1, 4), dtype=TensorDType.FLOAT32),
        min_batch_size=1,
        max_batch_size=4,
        backend_config=BackendConfig(
            backend=BackendType.PYTORCH,
            device=DeviceKind.CPU,
            precision=PrecisionPolicy(requested=PrecisionKind.FP32),
            use_pretrained=False,
        ),
    )


def _make_req(req_id: str, spec: ModelSpec) -> InferenceRequest:
    return InferenceRequest(
        request_id=req_id,
        model=spec.identity,
        tensor=TensorPayload(
            name="input",
            shape=(1, 3, 2, 2),
            dtype=TensorDType.FLOAT32,
            data=struct.pack("<12f", *([1.0] * 12)),
        ),
    )


@pytest.mark.unit
def test_logging_redacts_secrets_inside_formatted_exceptions_and_console() -> None:
    """Redaction MUST run after format_exc_info for both JSON and console logs."""
    secret = "SYNTH_" + "SUPER_SECRET_999"
    jwt_fake = ".".join(
        ["eyJhbGciOiJIUzI1NiJ9", "eyJzdWIiOiIxMjM0NTY3ODkwIn0", "c2lnbmF0dXJlMTIzNDU"]
    )
    api_key_fake = "ig_" + "live_" + "abcdef0123456789xyz"
    refresh_fake = "igr_" + "abcdefghijklmnopqrstuvwxyz0123456"
    msg = (
        f"boom postgresql://user:{secret}@db:5432/app "
        f"redis://:{secret}@cache:6379/0 "
        f"Bearer {secret} {jwt_fake} {api_key_fake} {refresh_fake} password={secret}"
    )

    for log_fmt in (LogFormat.JSON, LogFormat.CONSOLE):
        buf = io.StringIO()
        configure_logging(level=LogLevel.ERROR, log_format=log_fmt, stream=buf)
        log = get_logger("tests.p1122.logging")
        try:
            raise RuntimeError(msg)
        except RuntimeError:
            log.exception("exc_redaction_check", token=secret)

        raw = buf.getvalue()
        assert secret not in raw, f"Secret leaked in {log_fmt} output: {raw}"
        assert jwt_fake not in raw, f"JWT leaked in {log_fmt} output"
        assert api_key_fake not in raw, f"API key leaked in {log_fmt} output"
        assert refresh_fake not in raw, f"Refresh token leaked in {log_fmt} output"
        assert REDACTED in raw
        if log_fmt is LogFormat.JSON:
            rec = json.loads(raw.strip())
            assert rec["token"] == REDACTED
            assert "RuntimeError:" in rec["exception"]


@pytest.mark.unit
def test_production_disables_openapi_and_docs_and_error_map_sanitizes_internal_codes() -> None:
    prod_settings = Settings(environment=AppEnvironment.PRODUCTION, debug=False)
    prod_app = create_app(prod_settings)
    assert prod_app.docs_url is None
    assert prod_app.redoc_url is None
    assert prod_app.openapi_url is None

    dev_settings = Settings(environment=AppEnvironment.DEVELOPMENT)
    dev_app = create_app(dev_settings)
    assert dev_app.docs_url == "/docs"

    with TestClient(prod_app) as client:
        assert client.get("/docs").status_code == 404
        assert client.get(f"{prod_settings.api_prefix}/openapi.json").status_code == 404

    for code in (
        EngineErrorCode.BACKEND_ERROR,
        EngineErrorCode.OUT_OF_MEMORY,
        EngineErrorCode.WORKER_UNAVAILABLE,
        EngineErrorCode.SCHEDULER_UNAVAILABLE,
        EngineErrorCode.REQUEST_TIMEOUT,
        EngineErrorCode.MODEL_NOT_READY,
    ):
        assert code in _SAFE_ENGINE_ERROR_MESSAGES


@pytest.mark.unit
@pytest.mark.asyncio
async def test_metadata_cache_generation_isolated_inflight_after_invalidation() -> None:
    """New callers arriving after invalidation MUST NOT coalesce onto stale in-flight load."""
    cache = ImmutableMetadataCache(max_entries=8, ttl_s=60.0)
    desc1 = _make_desc()
    desc2 = ImmutableArtifactDescriptor(
        **{**desc1.__dict__, "size_bytes": 256},
    )
    key = cache.make_key(desc1.version_id, desc1.artifact_id, desc1.sha256_digest)

    first_started = asyncio.Event()
    first_release = asyncio.Event()
    calls = 0

    async def _loader() -> ImmutableArtifactDescriptor:
        nonlocal calls
        calls += 1
        if calls == 1:
            first_started.set()
            await first_release.wait()
            return desc1
        return desc2

    t1 = asyncio.create_task(cache.get_or_load(key, _loader))
    await first_started.wait()
    t_waiter = asyncio.create_task(cache.get_or_load(key, _loader))
    await asyncio.sleep(0.01)

    cache.invalidate_key(key)
    # Caller arriving AFTER invalidation must start a fresh load (calls == 2).
    t_after = asyncio.create_task(cache.get_or_load(key, _loader))
    r_after = await t_after
    assert calls == 2
    assert r_after == (desc2, False)

    first_release.set()
    r1, r_waiter = await asyncio.gather(t1, t_waiter)
    assert r1 == (desc1, False)
    # Existing waiter must NOT claim cache_hit=True after mid-flight invalidation.
    assert r_waiter == (desc1, False)
    # Fresh entry from generation 2 remains stored in cache.
    assert cache.get(key) == desc2
    assert cache.metrics()["stale_writes_rejected"] == 1


@pytest.mark.unit
@pytest.mark.asyncio
async def test_scheduler_cleanup_on_prestart_cancel_construction_error_and_create_task_fail() -> (
    None
):
    """Every accepted batch must release memory, leases, counters, and futures exactly once."""

    async def _noop_exec(
        _req: InferenceRequest,
        _spec: ModelSpec,
        _timeout_s: float | None,
        *,
        on_execution_complete=None,  # type: ignore[no-untyped-def]
    ) -> InferenceResponse:
        if on_execution_complete is not None:
            on_execution_complete()
        raise RuntimeError("executor should not be called")

    cfg = BatchingConfig(
        enabled=True,
        max_batch_size=4,
        preferred_batch_sizes=(4,),
        max_queue_delay_ms=0.0,
        max_in_flight_batches=2,
    )

    # 1. Task cancelled BEFORE _execute_batch() starts executing its first line
    rel_a: list[str] = []
    cb_a: list[str] = []
    sa = DynamicBatchScheduler(
        cfg,
        executor=_noop_exec,
        has_execution_hook=True,
        memory_reserve_fn=lambda _k, _s, _ts, _tb, _bid: (True, "ok"),
        memory_release_fn=rel_a.append,
    )
    sa._loop = asyncio.get_running_loop()
    sa._started = True
    t_a = asyncio.create_task(
        sa.submit(
            make_req := _make_req("r1", spec := _make_spec("a")),
            spec,
            on_execution_complete=lambda: cb_a.append("r1"),
        )
    )
    _ = make_req
    await asyncio.sleep(0.005)
    sa.step_once()
    for t in list(sa._batch_tasks):
        t.cancel()
    with pytest.raises(EngineError) as exc_a:
        await asyncio.wait_for(t_a, timeout=1.0)
    assert exc_a.value.code is EngineErrorCode.SCHEDULER_UNAVAILABLE
    assert sa._in_flight_batches == 0
    assert sa._outstanding_requests == 0
    assert len(rel_a) == 1
    assert len(cb_a) == 1

    # 2. Exception raised during merged payload construction inside _execute_batch()
    rel_b: list[str] = []
    cb_b: list[str] = []
    sb = DynamicBatchScheduler(
        cfg,
        executor=_noop_exec,
        has_execution_hook=True,
        memory_reserve_fn=lambda _k, _s, _ts, _tb, _bid: (True, "ok"),
        memory_release_fn=rel_b.append,
    )
    sb._loop = asyncio.get_running_loop()
    sb._started = True
    spec_b = _make_spec("b")
    t_b = asyncio.create_task(
        sb.submit(_make_req("r2", spec_b), spec_b, on_execution_complete=lambda: cb_b.append("r2"))
    )
    await asyncio.sleep(0.005)
    orig_sel = sb._select_next_batch

    def _corrupt_select(now_ns: int):  # type: ignore[no-untyped-def]
        b = orig_sel(now_ns)
        if b is not None:
            object.__setattr__(b.items[0].request.tensor, "data", "NOT_BYTES")
        return b

    sb._select_next_batch = _corrupt_select  # type: ignore[method-assign]
    sb.step_once()
    with pytest.raises(EngineError) as exc_b:
        await asyncio.wait_for(t_b, timeout=1.0)
    assert exc_b.value.code is EngineErrorCode.BACKEND_ERROR
    assert sb._in_flight_batches == 0
    assert sb._outstanding_requests == 0
    assert len(rel_b) == 1
    assert len(cb_b) == 1

    # 3. loop.create_task() raises after _select_next_batch() already reserved resources
    rel_c: list[str] = []
    cb_c: list[str] = []
    sc = DynamicBatchScheduler(
        cfg,
        executor=_noop_exec,
        has_execution_hook=True,
        memory_reserve_fn=lambda _k, _s, _ts, _tb, _bid: (True, "ok"),
        memory_release_fn=rel_c.append,
    )
    sc._loop = asyncio.get_running_loop()
    sc._started = True
    spec_c = _make_spec("c")
    t_c = asyncio.create_task(
        sc.submit(_make_req("r3", spec_c), spec_c, on_execution_complete=lambda: cb_c.append("r3"))
    )
    await asyncio.sleep(0.005)

    from unittest.mock import patch

    def _boom_create_task(coro, **_kw):  # type: ignore[no-untyped-def]
        coro.close()
        raise RuntimeError("simulated task creation failure")

    with (
        patch.object(sc._loop, "create_task", side_effect=_boom_create_task),
        pytest.raises(RuntimeError, match="simulated task creation failure"),
    ):
        sc.step_once()
    with pytest.raises(EngineError) as exc_c:
        await asyncio.wait_for(t_c, timeout=1.0)
    assert exc_c.value.code is EngineErrorCode.SCHEDULER_UNAVAILABLE
    assert sc._in_flight_batches == 0
    assert sc._outstanding_requests == 0
    assert len(rel_c) == 1
    assert len(cb_c) == 1


@pytest.mark.unit
def test_cuda_workspace_generation_prevents_cross_thread_mixup_and_non_default_stream() -> None:
    """Generation-bound reads MUST reject overwritten outputs instead of returning B to A."""
    if load_native_module() is None:
        pytest.skip("Optional _infergrid_cuda extension not built")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    from engine.native.preprocess import PreprocessWorkspace

    ws = PreprocessWorkspace(2 * 3 * 4 * 4, allocate_pinned_host=True)
    img_a = np.full((1, 4, 4, 3), 10, dtype=np.uint8)
    img_b = np.full((1, 4, 4, 3), 240, dtype=np.uint8)
    b_a = threading.Event()
    b_b = threading.Event()
    errors: dict[str, EngineError] = {}

    def _thread_a() -> None:
        _, ta = ws.run_fused(img_a, copy_to_host=False)
        gen_a = ta.output_generation
        assert gen_a >= 1
        b_a.set()
        assert b_b.wait(timeout=2.0)
        with pytest.raises(EngineError, match="generation"):
            ws.download_output(1, 4, 4, expected_generation=gen_a)
        errors["a"] = EngineError(EngineErrorCode.INVALID_INPUT, "verified")

    def _thread_b() -> None:
        assert b_a.wait(timeout=2.0)
        _, tb = ws.run_fused(img_b, copy_to_host=False)
        assert tb.output_generation > 0
        b_b.set()

    ta = threading.Thread(target=_thread_a)
    tb = threading.Thread(target=_thread_b)
    ta.start()
    tb.start()
    ta.join(timeout=5.0)
    tb.join(timeout=5.0)
    assert "a" in errors

    # Verify non-default PyTorch CUDA stream ordering + generation check
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        dst = torch.full((1, 3, 4, 4), -999.0, dtype=torch.float32, device="cuda:0")
        _, t_ok = ws.run_fused(img_a, copy_to_host=False)
        ws.copy_output_to_torch_tensor(
            dst,
            batch=1,
            height=4,
            width=4,
            expected_generation=t_ok.output_generation,
        )
    stream.synchronize()
    expected_r = ((10.0 / 255.0) - 0.485) / 0.229
    assert abs(float(dst[0, 0, 0, 0].item()) - expected_r) < 1e-5

    # Stale generation on D2D copy MUST also fail closed
    ws.run_fused(img_b, copy_to_host=False)
    with pytest.raises(EngineError, match="generation"):
        ws.copy_output_to_torch_tensor(
            dst,
            batch=1,
            height=4,
            width=4,
            expected_generation=t_ok.output_generation,
        )


@pytest.mark.unit
def test_database_settings_forbid_db_echo_in_production(monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.database.configuration import DatabaseSettings

    monkeypatch.setenv("INFERGRID_ENVIRONMENT", "production")
    with pytest.raises(ValueError, match="db_echo must be disabled"):
        DatabaseSettings(_env_file=None, db_echo=True)
    # Safe default remains valid
    cfg = DatabaseSettings(_env_file=None, db_echo=False)
    assert cfg.db_echo is False


@pytest.mark.unit
@pytest.mark.asyncio
async def test_orm_fallback_rate_limit_parity_and_no_double_charge() -> None:
    """ORM fallback with dependency override charges 1x api on 403 and 1x api+inference on pass."""
    from unittest.mock import AsyncMock

    from backend.api.dependencies import get_current_principal
    from backend.api.routes_v1.inference import _admit_with_fallback
    from backend.auth.permissions import AuthenticatedPrincipal, Permission, Role
    from backend.rate_limiting.limiter import RateLimitResult
    from backend.storage.local import LocalArtifactStore
    from fastapi import HTTPException, Response
    from starlette.requests import Request

    def _make_req(app: object) -> Request:
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/api/v1/inference/00000000-0000-0000-0000-000000000001/binary",
            "headers": [],
            "app": app,
        }
        return Request(scope)

    def _fake_limiter() -> tuple[object, list[str]]:
        charged: list[str] = []

        async def _check_many(pairs: list[tuple[object, str]]) -> list[RateLimitResult]:
            out: list[RateLimitResult] = []
            for pol, _subj in pairs:
                name = str(pol.name)  # type: ignore[attr-defined]
                charged.append(name)
                out.append(
                    RateLimitResult(
                        allowed=True,
                        limit=100,
                        remaining=99,
                        retry_after_s=0,
                        policy_name=name,
                    )
                )
            return out

        limiter = AsyncMock()
        limiter.check_many.side_effect = _check_many
        return limiter, charged

    # 1) Viewer (missing INFERENCE_EXECUTE) via dependency_override -> 1x api, 0x inference, 403
    viewer = AuthenticatedPrincipal(
        user_id=uuid4(),
        email="v@local",
        display_name="v",
        role=Role.VIEWER,
        auth_method="jwt",
    )
    app1 = create_app(Settings(environment=AppEnvironment.TESTING))
    limiter1, charged1 = _fake_limiter()
    app1.state.rate_limiter = limiter1

    async def _ov_viewer() -> AuthenticatedPrincipal:
        return viewer

    app1.dependency_overrides[get_current_principal] = _ov_viewer
    with pytest.raises(HTTPException) as exc403:
        await _admit_with_fallback(
            request=_make_req(app1),
            response=Response(),
            settings=app1.state.settings,
            store=LocalArtifactStore("/tmp/unused_p1123"),
            model_id=uuid4(),
            authorization=None,
            x_api_key=None,
            version_selector=None,
            deployment_id_selector=None,
            artifact_id_selector=None,
            artifact_sha256_selector=None,
        )
    assert exc403.value.status_code == 403
    assert charged1 == ["api"]

    # 2) Developer (authorized) via dependency_override -> 1x api + 1x inference (no dup charge)
    dev = AuthenticatedPrincipal(
        user_id=uuid4(),
        email="d@local",
        display_name="d",
        role=Role.DEVELOPER,
        auth_method="api_key",
        api_key_id=uuid4(),
        scopes=frozenset({Permission.INFERENCE_EXECUTE, Permission.MODELS_READ}),
    )
    app2 = create_app(Settings(environment=AppEnvironment.TESTING))
    limiter2, charged2 = _fake_limiter()
    app2.state.rate_limiter = limiter2

    async def _ov_dev() -> AuthenticatedPrincipal:
        return dev

    app2.dependency_overrides[get_current_principal] = _ov_dev
    with pytest.raises(HTTPException) as exc_db:
        await _admit_with_fallback(
            request=_make_req(app2),
            response=Response(),
            settings=app2.state.settings,
            store=LocalArtifactStore("/tmp/unused_p1123"),
            model_id=uuid4(),
            authorization=None,
            x_api_key=None,
            version_selector=None,
            deployment_id_selector=None,
            artifact_id_selector=None,
            artifact_sha256_selector=None,
        )
    assert exc_db.value.status_code == 503  # DB unavailable after rate limits ran
    assert charged2 == ["api", "inference"]
