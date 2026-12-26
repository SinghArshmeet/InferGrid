"""Unit tests for Phase 9.5 request profiler, metadata cache, binary fast path, and limiter."""

from __future__ import annotations

import asyncio
import math
import struct
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from backend.api.binary_protocol import read_exact_binary_body, validate_binary_finite
from backend.core.profiling import (
    EventLoopLagMonitor,
    RequestProfiler,
    RequestStageRecord,
    get_active_stage_record,
    reset_active_stage_record,
    set_active_stage_record,
    time_stage,
)
from backend.rate_limiting.limiter import RateLimiterUnavailableError, RedisRateLimiter
from backend.rate_limiting.policies import RateLimitPolicy
from backend.services.metadata_cache import (
    ImmutableArtifactDescriptor,
    ImmutableMetadataCache,
)
from engine.contracts.configuration import TensorDType
from fastapi import HTTPException


def _make_desc(version_id=None, artifact_id=None, sha="a" * 64) -> ImmutableArtifactDescriptor:
    return ImmutableArtifactDescriptor(
        model_id=uuid4(),
        version_id=version_id or uuid4(),
        version="1.0.0",
        framework="pytorch",
        input_schema={"name": "input", "shape": [-1, 3, 224, 224], "dtype": "float32"},
        output_schema={"name": "logits", "shape": [-1, 1000], "dtype": "float32"},
        artifact_id=artifact_id or uuid4(),
        artifact_format="pytorch_state_dict",
        sha256_digest=sha,
        size_bytes=1234,
    )


def test_profiler_noop_when_disabled() -> None:
    assert get_active_stage_record() is None
    with time_stage("auth_total_ms"):
        pass


def test_profiler_records_stages_and_bounded_window() -> None:
    prof = RequestProfiler(max_samples=2)
    for i in range(3):
        rec = RequestStageRecord(path="/api/v1/inference/m/binary", method="POST", status_code=200)
        tok = set_active_stage_record(rec)
        try:
            with time_stage("auth_total_ms", accumulate=False):
                pass
            rec.record_sql(1.5 + i)
            rec.record_db_checkout(0.1, bucket="auth")
            rec.record_commit(0.2, bucket="auth")
            rec.metadata_cache_hit = i > 0
            rec.batch_size = i + 1
            rec.set_ms("total_ms", 10.0 + i)
        finally:
            reset_active_stage_record(tok)
        prof.record(rec)

    snap = prof.snapshot(path_contains="/inference/")
    assert snap["total_recorded"] == 3
    assert snap["window_samples"] == 2  # bounded ring buffer
    assert snap["sql_queries_per_req_mean"] == 1.0
    assert snap["metadata_cache_hit_ratio"] == 1.0  # last 2 entries had hit=True
    assert snap["stages"]["total_ms"]["p50_ms"] >= 11.0
    assert "auth_total_ms" in snap["stages"]
    prof.reset()
    assert prof.snapshot()["window_samples"] == 0


@pytest.mark.asyncio
async def test_event_loop_lag_monitor() -> None:
    mon = EventLoopLagMonitor(interval_s=0.005, max_samples=50)
    mon.start()
    await asyncio.sleep(0.03)
    await mon.stop()
    snap = mon.snapshot()
    assert snap["samples"] >= 1
    assert snap["max_ms"] >= 0.0
    mon.reset()
    assert mon.snapshot()["samples"] == 0


def test_metadata_cache_lru_ttl_and_invalidations() -> None:
    now = [100.0]
    cache = ImmutableMetadataCache(max_entries=2, ttl_s=10.0, clock=lambda: now[0])
    d1, d2, d3 = _make_desc(sha="1" * 64), _make_desc(sha="2" * 64), _make_desc(sha="3" * 64)
    k1 = cache.make_key(d1.version_id, d1.artifact_id, d1.sha256_digest)
    k2 = cache.make_key(d2.version_id, d2.artifact_id, d2.sha256_digest)
    k3 = cache.make_key(d3.version_id, d3.artifact_id, d3.sha256_digest)

    assert cache.get(k1) is None
    cache.put(k1, d1)
    cache.put(k2, d2)
    # Touch k1 so k2 is LRU
    assert cache.get(k1) == d1
    cache.put(k3, d3)
    assert cache.get(k2) is None  # evicted
    assert cache.get(k1) == d1
    # TTL expiry
    now[0] += 11.0
    assert cache.get(k1) is None

    # Version invalidation
    cache.put(k3, d3)
    assert cache.invalidate_version(d3.version_id) == 1
    assert cache.get(k3) is None
    m = cache.metrics()
    assert m["evictions"] == 1
    assert m["invalidations"] >= 1


@pytest.mark.asyncio
async def test_metadata_cache_singleflight_and_stale_invalidation_guard() -> None:
    cache = ImmutableMetadataCache(max_entries=16, ttl_s=60.0)
    desc = _make_desc()
    key = cache.make_key(desc.version_id, desc.artifact_id, desc.sha256_digest)

    started = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def _loader() -> ImmutableArtifactDescriptor | None:
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        return desc

    t1 = asyncio.create_task(cache.get_or_load(key, _loader))
    await started.wait()
    t2 = asyncio.create_task(cache.get_or_load(key, _loader))
    await asyncio.sleep(0.01)
    # Invalidate WHILE loader is in flight -> stale write MUST be rejected!
    cache.invalidate_version(desc.version_id)
    release.set()
    r1, r2 = await asyncio.gather(t1, t2)
    assert calls == 1  # coalesced!
    assert r1[0] == desc and r2[0] == desc
    assert cache.get(key) is None  # stale write was rejected!
    assert cache.metrics()["coalesced"] == 1
    assert cache.metrics()["stale_writes_rejected"] == 1


@pytest.mark.asyncio
async def test_check_many_short_circuits_and_fail_closed() -> None:
    redis_mgr = MagicMock()
    client = AsyncMock()
    # Policy 1 rejects -> Policy 2 returns 0-skipped entry
    client.eval.return_value = [0, 10, 5000, 0, 100, 0]
    redis_mgr.client = client

    limiter = RedisRateLimiter(redis_mgr)
    p1 = RateLimitPolicy(name="api", limit=10, window_seconds=60, fail_closed=True)
    p2 = RateLimitPolicy(name="inference", limit=100, window_seconds=60, fail_closed=True)
    res = await limiter.check_many([(p1, "user:1"), (p2, "user:1")])
    assert len(res) == 2
    assert res[0].allowed is False
    assert res[0].retry_after_s == 5
    assert res[1].allowed is False
    assert client.eval.await_count == 1  # single round-trip!

    # Redis unavailable -> fail-closed raises RateLimiterUnavailableError
    redis_mgr.client = None
    with pytest.raises(RateLimiterUnavailableError):
        await limiter.check_many([(p1, "user:1"), (p2, "user:1")])

    # Fail-open policy degrades cleanly
    p_open = RateLimitPolicy(name="open1", limit=10, window_seconds=60, fail_closed=False)
    p_open2 = RateLimitPolicy(name="open2", limit=10, window_seconds=60, fail_closed=False)
    open_res = await limiter.check_many([(p_open, "s"), (p_open2, "s")])
    assert all(r.allowed and r.degraded for r in open_res)


class _FakeReq:
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def stream(self):
        for c in self._chunks:
            yield c


@pytest.mark.asyncio
async def test_read_exact_binary_body_single_and_multi_chunk() -> None:
    payload = struct.pack("<16f", *(float(i) for i in range(16)))
    single = await read_exact_binary_body(
        _FakeReq([payload]),  # type: ignore[arg-type]
        expected_bytes=len(payload),
        max_inference_bytes=1024,
    )
    assert single == payload

    multi = await read_exact_binary_body(
        _FakeReq([b"", payload[:17], payload[17:]]),  # type: ignore[arg-type]
        expected_bytes=len(payload),
        max_inference_bytes=1024,
    )
    assert multi == payload

    with pytest.raises(HTTPException) as exc_trunc:
        await read_exact_binary_body(
            _FakeReq([payload[:12]]),  # type: ignore[arg-type]
            expected_bytes=len(payload),
            max_inference_bytes=1024,
        )
    assert exc_trunc.value.status_code == 400

    with pytest.raises(HTTPException) as exc_trail:
        await read_exact_binary_body(
            _FakeReq([payload + b"\x00"]),  # type: ignore[arg-type]
            expected_bytes=len(payload),
            max_inference_bytes=1024,
        )
    assert exc_trail.value.status_code == 400

    bad = struct.pack("<2f", 1.0, math.nan)
    with pytest.raises(HTTPException) as exc_nan:
        validate_binary_finite(bad, TensorDType.FLOAT32)
    assert exc_nan.value.status_code == 400


def test_metadata_cache_invalidate_key_and_clear_bounded() -> None:
    cache = ImmutableMetadataCache(max_entries=2, ttl_s=60.0)
    d1 = _make_desc(sha="1" * 64)
    k1 = cache.make_key(d1.version_id, d1.artifact_id, d1.sha256_digest)
    cache.put(k1, d1)
    gen0 = cache.metrics()["generation"]
    cache.invalidate_key(k1)
    assert cache.get(k1) is None
    assert cache.put(k1, d1, expected_generation=gen0) is False
    assert cache.metrics()["stale_writes_rejected"] == 1
    assert cache.put(k1, d1) is True
    cache.clear()
    assert cache.metrics()["entries"] == 0
    assert not hasattr(cache, "_key_generations")


@pytest.mark.asyncio
async def test_check_many_edge_cases_and_redis_error() -> None:
    from redis.exceptions import RedisError

    redis_mgr = MagicMock()
    client = AsyncMock()
    client.eval.return_value = [1, 1, 0]
    redis_mgr.client = client
    limiter = RedisRateLimiter(redis_mgr)
    p_closed = RateLimitPolicy(name="api", limit=10, window_seconds=60, fail_closed=True)
    p_open = RateLimitPolicy(name="open", limit=10, window_seconds=60, fail_closed=False)

    assert await limiter.check_many([]) == []
    single = await limiter.check_many([(p_closed, "u1")])
    assert len(single) == 1 and single[0].allowed is True

    client.eval.side_effect = RedisError("boom")
    with pytest.raises(RateLimiterUnavailableError):
        await limiter.check_many([(p_closed, "u1"), (p_open, "u1")])
    degraded = await limiter.check_many([(p_open, "u1"), (p_open, "u2")])
    assert len(degraded) == 2 and all(r.degraded and r.allowed for r in degraded)


@pytest.mark.asyncio
async def test_metadata_cache_loader_exception_propagates_and_cleans_inflight() -> None:
    cache = ImmutableMetadataCache(max_entries=4, ttl_s=60.0)
    desc = _make_desc()
    key = cache.make_key(desc.version_id, desc.artifact_id, desc.sha256_digest)

    async def _boom() -> ImmutableArtifactDescriptor | None:
        raise RuntimeError("db down")

    with pytest.raises(RuntimeError, match="db down"):
        await cache.get_or_load(key, _boom)
    assert cache.metrics()["inflight"] == 0
    assert cache.get(key) is None


def test_profiler_negative_and_rollback_counters() -> None:
    rec = RequestStageRecord(path="/api/v1/inference/x", method="POST")
    rec.add_ms("auth_total_ms", -5.0)
    rec.record_db_checkout(0.5, bucket="meta")
    rec.record_commit(0.4, bucket="meta")
    rec.record_db_hold(1.2)
    rec.record_rollback()
    assert rec.stages_ms["auth_total_ms"] == 0.0
    assert rec.stages_ms["meta_db_acquire_ms"] == 0.5
    assert rec.stages_ms["meta_tx_commit_ms"] == 0.4
    assert rec.tx_rollbacks == 1


@pytest.mark.asyncio
async def test_binary_selector_header_validation_after_auth() -> None:
    from backend.api.routes_v1.inference import _validate_binary_selector_headers
    from starlette.requests import Request

    def _req(headers: list[tuple[bytes, bytes]]) -> Request:
        return Request({"type": "http", "method": "POST", "path": "/", "headers": headers})

    _validate_binary_selector_headers(_req([]))
    with pytest.raises(HTTPException) as bad_uuid:
        _validate_binary_selector_headers(_req([(b"x-deployment-id", b"not-a-uuid")]))
    assert bad_uuid.value.status_code == 400
    with pytest.raises(HTTPException) as dup_hdr:
        _validate_binary_selector_headers(
            _req([(b"x-model-version", b"1.0.0"), (b"x-model-version", b"2.0.0")])
        )
    assert dup_hdr.value.status_code == 400


def test_hot_path_json_decode_folded_validation_and_skip_unchanged_snapshot() -> None:
    from backend.database.repositories.inference_hot_path import (
        _decode_json_field,
        build_validation_snapshot_from_entries,
        materialize_descriptor_from_context_row,
    )
    from backend.services.inference import InferenceGatewayService, LoadedModelProvenance
    from engine.runtime.precision import format_execution_config_signature

    # 1. _decode_json_field handles None, JSON strings (asyncpg), and dicts/lists (SQLAlchemy)
    assert _decode_json_field(None, {}) == {}
    assert _decode_json_field('{"a": 1}', {}) == {"a": 1}
    assert _decode_json_field('["models:read"]', []) == ["models:read"]
    assert _decode_json_field({"b": 2}, {}) == {"b": 2}

    # 2. materialize_descriptor_from_context_row decodes JSONB strings even with metadata_cache=None
    model_id, ver_id, art_id, dep_id = uuid4(), uuid4(), uuid4(), uuid4()
    sha = "c" * 64
    expected_sig = format_execution_config_signature(
        input_signature="(-1,3,224,224):float32",
        backend="onnxruntime",
        device_type="cuda",
        onnx_cudnn_conv_algo_search="HEURISTIC",
    )
    other_sig = format_execution_config_signature(
        input_signature="(-1,3,224,224):float32",
        backend="onnxruntime",
        device_type="cuda",
        onnx_cudnn_conv_algo_search="EXHAUSTIVE",
    )
    assert expected_sig != other_sig
    row = {
        "model_id": model_id,
        "normalized_name": "resnet18",
        "dep_id": dep_id,
        "model_version_id": ver_id,
        "artifact_id": art_id,
        "version": "1.0.0",
        "framework": "onnx",
        "input_schema": '{"name":"input","shape":[-1,3,224,224],"dtype":"float32"}',
        "output_schema": '{"name":"logits","shape":[-1,1000],"dtype":"float32"}',
        "artifact_format": "onnx",
        "sha256_digest": sha,
        "size_bytes": 42,
        "deployment_config": '{"onnx_cudnn_conv_algo_search":"HEURISTIC"}',
        "backend": "onnxruntime",
        "backend_version": "1.32.0",
        "device_type": "cuda",
        "device_identity": "NVIDIA RTX 4060",
        "precision": "fp32",
        "validation_policy_version": "combined_v1",
        "validation_entries": [
            f"1|validated_pass|{expected_sig}",
            f"2|validated_pass|{expected_sig}",
            f"2|validated_fail|{expected_sig}",
            f"4|validated_pass|{other_sig}",
            "bad-entry",
        ],
    }
    assert materialize_descriptor_from_context_row(None, model_id=model_id) is None
    desc = materialize_descriptor_from_context_row(row, model_id=model_id, metadata_cache=None)
    assert desc is not None
    assert row["deployment_config"] == {"onnx_cudnn_conv_algo_search": "HEURISTIC"}
    assert desc.input_schema["shape"] == [-1, 3, 224, 224]

    # 3. Folded validation entries keep exact signature and fail-override-pass
    sig, snap = build_validation_snapshot_from_entries(data=row, descriptor=desc)
    assert sig == expected_sig
    assert snap.passed_batch_sizes == frozenset({1})
    assert snap.failed_batch_sizes == frozenset({2})

    # Blank CUDA device_identity never trusts validation entries
    row_blank_cuda = dict(row, device_identity="   ")
    _, blank_snap = build_validation_snapshot_from_entries(data=row_blank_cuda, descriptor=desc)
    assert blank_snap.passed_batch_sizes == frozenset()
    assert blank_snap.failed_batch_sizes == frozenset()

    # 4. Gateway skips redundant runtime snapshot update when snapshot is unchanged
    rt = MagicMock()
    gw = InferenceGatewayService(rt)
    gw.register_loaded_provenance(
        LoadedModelProvenance(
            model_id=model_id,
            normalized_name="resnet18",
            version_id=ver_id,
            version="1.0.0",
            artifact_id=art_id,
            artifact_sha256=sha,
            device="cuda",
            precision="fp32",
            deployment_id=dep_id,
            instance_id="inst-1",
            backend="pytorch",
        )
    )
    gw.update_validation_snapshot("resnet18", "1.0.0", snap, instance_id="inst-1")
    gw.update_validation_snapshot("resnet18", "1.0.0", snap, instance_id="inst-1")
    assert rt.update_validation_snapshot.call_count == 1


@pytest.mark.asyncio
async def test_admit_with_fallback_rate_limit_order_and_viewer_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rate limits MUST execute before post_auth_check and context validation on all paths."""
    from types import SimpleNamespace

    from backend.api.routes_v1 import inference as inf_mod
    from backend.auth.permissions import AuthenticatedPrincipal, Permission, Role
    from backend.core.config import Settings
    from starlette.requests import Request
    from starlette.responses import Response

    def _make_req() -> Request:
        app = SimpleNamespace(
            state=SimpleNamespace(db_engine=object(), rate_policies={}),
            dependency_overrides={},
        )
        return Request({"type": "http", "method": "POST", "path": "/", "headers": [], "app": app})

    def _principal(role: Role, perms: frozenset[Permission]) -> AuthenticatedPrincipal:
        return AuthenticatedPrincipal(
            user_id=uuid4(),
            email="u@infergrid.local",
            display_name="User",
            role=role,
            auth_method="api_key",
            api_key_id=uuid4(),
            scopes=perms,
        )

    settings = Settings(_env_file=None, jwt_secret="test-jwt-secret-minimum-32-bytes-long!")  # type: ignore[call-arg]
    events: list[str] = []

    async def _fake_auth(
        **kwargs: object,
    ) -> tuple[AuthenticatedPrincipal, dict[str, object], bool]:
        events.append("auth")
        return (
            _principal(
                Role.ADMIN, frozenset({Permission.MODELS_READ, Permission.INFERENCE_EXECUTE})
            ),
            {"model_id": uuid4()},
            True,
        )

    async def _fake_rl(req: Request, resp: Response, checks: list[tuple[str, str]]) -> None:
        events.append("rl:" + ",".join(name for name, _ in checks))

    async def _fake_validate(**kwargs: object) -> object:
        events.append("validate")
        raise HTTPException(status_code=404, detail="missing model")

    monkeypatch.setattr(inf_mod, "_core_authenticate_and_prefetch", _fake_auth)
    monkeypatch.setattr(inf_mod, "enforce_rate_limits_many", _fake_rl)
    monkeypatch.setattr(inf_mod, "_core_validate_and_finalize_context", _fake_validate)

    # 1. Authorized caller hitting 404 MUST run auth -> rl(api,inference) -> post_auth -> validate
    with pytest.raises(HTTPException) as exc404:
        await inf_mod._admit_with_fallback(
            request=_make_req(),
            response=Response(),
            settings=settings,
            store=MagicMock(),
            model_id=uuid4(),
            authorization=None,
            x_api_key="igk_test",
            version_selector=None,
            deployment_id_selector=None,
            artifact_id_selector=None,
            artifact_sha256_selector=None,
            post_auth_check=lambda: events.append("post_auth"),
        )
    assert exc404.value.status_code == 404
    assert events == ["auth", "rl:api,inference", "post_auth", "validate"]

    # 2. Exhausted rate limit (429) skips post_auth_check and context validation completely
    events.clear()

    async def _rl_429(req: Request, resp: Response, checks: list[tuple[str, str]]) -> None:
        events.append("rl_429")
        raise HTTPException(status_code=429, detail="Rate limit exceeded.")

    monkeypatch.setattr(inf_mod, "enforce_rate_limits_many", _rl_429)
    with pytest.raises(HTTPException) as exc429:
        await inf_mod._admit_with_fallback(
            request=_make_req(),
            response=Response(),
            settings=settings,
            store=MagicMock(),
            model_id=uuid4(),
            authorization=None,
            x_api_key="igk_test",
            version_selector=None,
            deployment_id_selector=None,
            artifact_id_selector=None,
            artifact_sha256_selector=None,
            post_auth_check=lambda: events.append("post_auth"),
        )
    assert exc429.value.status_code == 429
    assert events == ["auth", "rl_429"]

    # 3. Missing INFERENCE_EXECUTE (viewer) consumes `api` only, never `inference`, raises 403
    events.clear()

    async def _viewer_auth(
        **kwargs: object,
    ) -> tuple[AuthenticatedPrincipal, dict[str, object], bool]:
        events.append("auth")
        return (_principal(Role.VIEWER, frozenset({Permission.MODELS_READ})), {}, True)

    monkeypatch.setattr(inf_mod, "_core_authenticate_and_prefetch", _viewer_auth)
    monkeypatch.setattr(inf_mod, "enforce_rate_limits_many", _fake_rl)
    with pytest.raises(HTTPException) as exc403:
        await inf_mod._admit_with_fallback(
            request=_make_req(),
            response=Response(),
            settings=settings,
            store=MagicMock(),
            model_id=uuid4(),
            authorization=None,
            x_api_key="igk_test",
            version_selector=None,
            deployment_id_selector=None,
            artifact_id_selector=None,
            artifact_sha256_selector=None,
            post_auth_check=lambda: events.append("post_auth"),
        )
    assert exc403.value.status_code == 403
    assert events == ["auth", "rl:api"]


def test_validate_core_context_row_all_error_branches() -> None:
    from datetime import UTC, datetime

    from backend.api.routes_v1.inference import _validate_core_context_row
    from backend.auth.permissions import AuthenticatedPrincipal, Permission, Role

    owner_id, other_id, model_id, dep_id, ver_id, art_id = (uuid4() for _ in range(6))
    sha = "a" * 64
    desc = _make_desc(version_id=ver_id, artifact_id=art_id, sha=sha)
    user = AuthenticatedPrincipal(
        user_id=other_id,
        email="u@infergrid.local",
        display_name="Other",
        role=Role.DEVELOPER,
        auth_method="jwt",
        scopes=frozenset({Permission.MODELS_READ, Permission.INFERENCE_EXECUTE}),
    )
    owner = AuthenticatedPrincipal(
        user_id=owner_id,
        email="o@infergrid.local",
        display_name="Owner",
        role=Role.DEVELOPER,
        auth_method="jwt",
        scopes=frozenset({Permission.MODELS_READ, Permission.INFERENCE_EXECUTE}),
    )
    base: dict[str, object] = {
        "model_id": model_id,
        "owner_user_id": owner_id,
        "visibility": "private",
        "model_archived_at": None,
        "active_deployment_id": dep_id,
        "dep_id": dep_id,
        "observed_state": "active",
        "model_version_id": ver_id,
        "version_status": "ready",
        "version_archived_at": None,
    }

    def _call(
        data: dict[str, object] | None,
        *,
        principal: AuthenticatedPrincipal = owner,
        d: ImmutableArtifactDescriptor | None = desc,
        dep_sel: object = None,
        ver_sel: str | None = None,
        art_sel: object = None,
        sha_sel: str | None = None,
    ) -> int:
        with pytest.raises(HTTPException) as exc:
            _validate_core_context_row(
                data=data,
                descriptor=d,
                principal=principal,
                model_id=model_id,
                deployment_id_selector=dep_sel,  # type: ignore[arg-type]
                version_selector=ver_sel,
                artifact_id_selector=art_sel,  # type: ignore[arg-type]
                artifact_sha256_selector=sha_sel,
            )
        return exc.value.status_code

    assert _call(None) == 404
    assert _call(base, principal=user) == 403
    assert _call({**base, "model_archived_at": datetime.now(tz=UTC)}) == 409
    assert _call({**base, "dep_id": None}, dep_sel=dep_id) == 404
    assert _call({**base, "observed_state": "stopped"}, dep_sel=dep_id) == 503
    assert _call({**base, "active_deployment_id": None}) == 404
    assert _call({**base, "observed_state": "draining"}) == 503
    assert _call(base, d=None, ver_sel="9.9.9") == 404
    assert _call(base, ver_sel="2.0.0") == 409
    assert _call({**base, "version_status": "archived"}) == 409
    assert _call({**base, "version_status": "draft"}) == 503
    assert _call(base, art_sel=uuid4()) == 404
    assert _call(base, sha_sel="b" * 64) == 400


def test_binary_protocol_and_credentials_error_branches() -> None:
    from backend.api.binary_protocol import parse_binary_metadata, validate_binary_content_type
    from backend.api.dependencies import extract_auth_credentials
    from starlette.requests import Request

    def _req(hdrs: dict[str, str], dup: list[tuple[str, str]] | None = None) -> Request:
        raw = [(k.lower().encode(), v.encode()) for k, v in hdrs.items()]
        if dup:
            raw.extend((k.lower().encode(), v.encode()) for k, v in dup)
        return Request({"type": "http", "method": "POST", "path": "/", "headers": raw})

    def _bad_meta(hdrs: dict[str, str], dup: list[tuple[str, str]] | None = None) -> int:
        with pytest.raises(HTTPException) as exc:
            parse_binary_metadata(_req(hdrs, dup), max_inference_bytes=64)
        return exc.value.status_code

    ok = {"x-tensor-shape": "1,4", "x-tensor-dtype": "float32"}
    assert _bad_meta(ok, dup=[("x-tensor-shape", "1,4")]) == 400
    assert _bad_meta({"x-tensor-shape": "1,2,3,4,5,6,7,8,9", "x-tensor-dtype": "float32"}) == 422
    assert _bad_meta({"x-tensor-shape": "1,abc", "x-tensor-dtype": "float32"}) == 400
    assert _bad_meta({"x-tensor-shape": "1,0", "x-tensor-dtype": "float32"}) == 422
    assert _bad_meta({"x-tensor-shape": "1,4", "x-tensor-dtype": "int8"}) == 422
    assert _bad_meta({**ok, "x-tensor-byte-order": "big"}) == 400
    assert _bad_meta({"x-tensor-shape": "1,100", "x-tensor-dtype": "float32"}) == 413
    assert _bad_meta({**ok, "content-length": "not-int"}) == 400
    assert _bad_meta({**ok, "content-length": "999"}) == 413
    assert _bad_meta({**ok, "content-length": "8"}) == 400
    assert _bad_meta({**ok, "x-tensor-name": "a" * 65}) == 400
    assert _bad_meta({**ok, "x-model-version": "v" * 33}) == 400
    assert _bad_meta({**ok, "x-deployment-id": "bad-uuid"}) == 400
    assert _bad_meta({**ok, "x-artifact-id": "bad-uuid"}) == 400
    assert _bad_meta({**ok, "x-artifact-sha256": "xyz"}) == 400
    assert _bad_meta({**ok, "x-precision": "int4"}) == 400
    assert _bad_meta({**ok, "x-timeout-ms": "abc"}) == 400
    assert _bad_meta({**ok, "x-timeout-ms": "5"}) == 422

    with pytest.raises(HTTPException) as bad_ct:
        validate_binary_content_type(_req({"content-type": "application/json"}))
    assert bad_ct.value.status_code == 415

    with pytest.raises(HTTPException) as bad_scheme:
        extract_auth_credentials("Basic abc", None)
    assert bad_scheme.value.status_code == 401
    with pytest.raises(HTTPException) as no_creds:
        extract_auth_credentials(None, None)
    assert no_creds.value.status_code == 401
    api_k, jwt_tok = extract_auth_credentials("Bearer ig_live_abc_def", None)
    assert api_k == "ig_live_abc_def" and jwt_tok is None


@pytest.mark.asyncio
async def test_enforce_rate_limits_many_and_inference_header_helpers() -> None:
    from types import SimpleNamespace

    from backend.api.dependencies import enforce_rate_limits_many
    from backend.api.routes_v1.inference import (
        _can_read_model_fields,
        _parse_optional_str_header,
        _parse_optional_uuid_header,
    )
    from backend.auth.permissions import AuthenticatedPrincipal, Permission, Role
    from backend.rate_limiting.limiter import RateLimitResult
    from starlette.requests import Request
    from starlette.responses import Response

    def _req(
        headers: list[tuple[bytes, bytes]],
        *,
        limiter: object = None,
        fail_closed: bool = True,
    ) -> Request:
        policies = {
            "api": RateLimitPolicy(name="api", limit=2, window_seconds=60, fail_closed=fail_closed)
        }
        app = SimpleNamespace(state=SimpleNamespace(rate_policies=policies, rate_limiter=limiter))
        return Request(
            {"type": "http", "method": "POST", "path": "/", "headers": headers, "app": app}
        )

    # Unavailable limiter: fail-closed -> 503, fail-open -> no error
    with pytest.raises(HTTPException) as exc503:
        await enforce_rate_limits_many(
            _req([], limiter=None, fail_closed=True), Response(), [("api", "u")]
        )
    assert exc503.value.status_code == 503
    await enforce_rate_limits_many(
        _req([], limiter=None, fail_closed=False), Response(), [("api", "u")]
    )

    # Backend raises RateLimiterUnavailableError -> 503
    down_lim = MagicMock()
    down_lim.check_many = AsyncMock(side_effect=RateLimiterUnavailableError("redis down"))
    with pytest.raises(HTTPException) as exc_down:
        await enforce_rate_limits_many(_req([], limiter=down_lim), Response(), [("api", "u")])
    assert exc_down.value.status_code == 503

    # Rejected decision -> 429 with Retry-After header
    rl_429 = MagicMock()
    rl_429.check_many = AsyncMock(return_value=[RateLimitResult(False, 2, 0, 7, "api")])
    with pytest.raises(HTTPException) as exc_429:
        await enforce_rate_limits_many(_req([], limiter=rl_429), Response(), [("api", "u")])
    assert exc_429.value.status_code == 429
    assert exc_429.value.headers is not None and exc_429.value.headers["Retry-After"] == "7"

    # Header parsing helpers
    uid = uuid4()
    assert _parse_optional_uuid_header(_req([(b"x-dep", str(uid).encode())]), "x-dep") == uid
    assert _parse_optional_uuid_header(_req([(b"x-dep", b"  ")]), "x-dep") is None
    assert _parse_optional_uuid_header(_req([(b"x-dep", b"not-uuid")]), "x-dep") is None
    assert _parse_optional_str_header(_req([(b"x-ver", b"1.0.0")]), "x-ver") == "1.0.0"
    assert _parse_optional_str_header(_req([(b"x-ver", b"1"), (b"x-ver", b"2")]), "x-ver") is None

    # Ownership / visibility check helper
    owner_id = uuid4()
    viewer = AuthenticatedPrincipal(
        user_id=uuid4(),
        email="v@infergrid.local",
        display_name="V",
        role=Role.VIEWER,
        auth_method="jwt",
        scopes=frozenset(),
    )
    no_read = AuthenticatedPrincipal(
        user_id=owner_id,
        email="n@infergrid.local",
        display_name="N",
        role=Role.DEVELOPER,
        auth_method="api_key",
        api_key_id=uuid4(),
        scopes=frozenset({Permission.INFERENCE_EXECUTE}),
    )
    assert _can_read_model_fields(viewer, owner_id, "shared") is True
    assert _can_read_model_fields(viewer, owner_id, "private") is False
    assert _can_read_model_fields(no_read, owner_id, "shared") is False


@pytest.mark.asyncio
async def test_core_auth_and_finalize_non_asyncpg_fallback_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover non-asyncpg Core fallback branches in auth prefetch and context finalization."""
    from types import SimpleNamespace

    from backend.api.routes_v1 import inference as inf_mod
    from backend.auth.permissions import AuthenticatedPrincipal, Permission, Role
    from backend.auth.service import AuthError
    from backend.core.config import Settings
    from engine.runtime.precision import ArtifactBatchValidationSnapshot
    from starlette.requests import Request

    class _FakeConn:
        def __init__(self, *, in_tx: bool = True) -> None:
            self._in_tx = in_tx
            self.commits = 0
            self.rollbacks = 0

        def in_transaction(self) -> bool:
            return self._in_tx

        async def commit(self) -> None:
            self.commits += 1

        async def rollback(self) -> None:
            self.rollbacks += 1

    class _FakeCtx:
        def __init__(self, conn: _FakeConn) -> None:
            self._conn = conn

        async def __aenter__(self) -> _FakeConn:
            return self._conn

        async def __aexit__(self, *args: object) -> bool:
            return False

    class _FakeEngine:
        def __init__(self, conn: _FakeConn) -> None:
            self.conn = conn

        def connect(self) -> _FakeCtx:
            return _FakeCtx(self.conn)

    def _req(engine: object | None) -> Request:
        app = SimpleNamespace(
            state=SimpleNamespace(db_engine=engine, inference_metadata_cache=None),
            dependency_overrides={},
        )
        return Request({"type": "http", "method": "POST", "path": "/", "headers": [], "app": app})

    settings = Settings(_env_file=None, jwt_secret="test-jwt-secret-minimum-32-bytes-long!")  # type: ignore[call-arg]
    owner_id, model_id, dep_id, ver_id, art_id = (uuid4() for _ in range(5))
    principal = AuthenticatedPrincipal(
        user_id=owner_id,
        email="o@infergrid.local",
        display_name="Owner",
        role=Role.ADMIN,
        auth_method="api_key",
        api_key_id=uuid4(),
        scopes=frozenset({Permission.MODELS_READ, Permission.INFERENCE_EXECUTE}),
    )

    # 1. Missing db_engine -> 503 on both helpers
    with pytest.raises(HTTPException) as exc_no_eng:
        await inf_mod._core_authenticate_and_prefetch(
            request=_req(None),
            settings=settings,
            model_id=model_id,
            authorization=None,
            x_api_key="ig_live_a_b",
            deployment_id_selector=None,
        )
    assert exc_no_eng.value.status_code == 503
    with pytest.raises(HTTPException) as exc_no_eng2:
        await inf_mod._core_validate_and_finalize_context(
            request=_req(None),
            principal=principal,
            model_id=model_id,
            prefetched_row=None,
            used_combined=False,
            version_selector=None,
            deployment_id_selector=None,
            artifact_id_selector=None,
            artifact_sha256_selector=None,
        )
    assert exc_no_eng2.value.status_code == 503

    # 2. Combined returns None -> falls back to Core API-key auth + commit + rollback
    conn = _FakeConn(in_tx=True)
    monkeypatch.setattr(inf_mod, "authenticate_and_fetch_context_pg", AsyncMock(return_value=None))
    monkeypatch.setattr(
        inf_mod, "authenticate_api_key_core", AsyncMock(return_value=(principal, True))
    )
    p_out, row_out, used_comb = await inf_mod._core_authenticate_and_prefetch(
        request=_req(_FakeEngine(conn)),
        settings=settings,
        model_id=model_id,
        authorization=None,
        x_api_key="ig_live_a_b",
        deployment_id_selector=None,
    )
    assert p_out == principal and row_out is None and used_comb is False
    assert conn.commits == 1 and conn.rollbacks == 1

    # 3. Combined returns None + Bearer JWT -> Core JWT auth; AuthError maps to HTTP status
    conn_jwt = _FakeConn(in_tx=True)
    jwt_p = AuthenticatedPrincipal(
        user_id=owner_id,
        email="o@infergrid.local",
        display_name="Owner",
        role=Role.ADMIN,
        auth_method="jwt",
    )
    monkeypatch.setattr(inf_mod, "authenticate_jwt_core", AsyncMock(return_value=jwt_p))
    p_jwt, _, used_comb_jwt = await inf_mod._core_authenticate_and_prefetch(
        request=_req(_FakeEngine(conn_jwt)),
        settings=settings,
        model_id=model_id,
        authorization="Bearer some.jwt.token",
        x_api_key=None,
        deployment_id_selector=None,
    )
    assert p_jwt.auth_method == "jwt" and used_comb_jwt is False

    monkeypatch.setattr(
        inf_mod,
        "authenticate_jwt_core",
        AsyncMock(side_effect=AuthError("invalid_token", "Bad JWT", 401)),
    )
    with pytest.raises(HTTPException) as exc_jwt:
        await inf_mod._core_authenticate_and_prefetch(
            request=_req(_FakeEngine(_FakeConn())),
            settings=settings,
            model_id=model_id,
            authorization="Bearer bad.jwt",
            x_api_key=None,
            deployment_id_selector=None,
        )
    assert exc_jwt.value.status_code == 401

    # 4. _core_validate_and_finalize_context non-combined Core fallback path
    desc = _make_desc(version_id=ver_id, artifact_id=art_id, sha="d" * 64)
    ctx_row: dict[str, object] = {
        "model_id": model_id,
        "normalized_name": "tiny",
        "architecture": "tiny_conv",
        "owner_user_id": owner_id,
        "visibility": "private",
        "model_archived_at": None,
        "active_deployment_id": dep_id,
        "dep_id": dep_id,
        "model_version_id": ver_id,
        "runtime_instance_key": f"tiny:1.0.0#inst-{dep_id}",
        "observed_state": "active",
        "version_status": "ready",
        "version_archived_at": None,
        "backend": "pytorch",
    }
    snap = ArtifactBatchValidationSnapshot(
        model_id="tiny",
        model_version="1.0.0",
        artifact_id=str(art_id),
        artifact_sha256="d" * 64,
        backend="pytorch",
        backend_version="2.15.0+cpu",
        device_type="cpu",
        device_hardware_identity="cpu",
        precision="fp32",
        input_signature="(-1,3,224,224):float32",
        policy_version="combined_v1",
        passed_batch_sizes=frozenset({1}),
        failed_batch_sizes=frozenset(),
    )
    conn_val = _FakeConn(in_tx=True)
    monkeypatch.setattr(
        inf_mod,
        "fetch_active_or_deployed_context_core",
        AsyncMock(return_value=(ctx_row, desc)),
    )
    monkeypatch.setattr(
        inf_mod,
        "fetch_exact_validation_snapshot_core",
        AsyncMock(return_value=("(-1,3,224,224):float32", snap)),
    )
    resolved = await inf_mod._core_validate_and_finalize_context(
        request=_req(_FakeEngine(conn_val)),
        principal=principal,
        model_id=model_id,
        prefetched_row=None,
        used_combined=False,
        version_selector=None,
        deployment_id_selector=None,
        artifact_id_selector=None,
        artifact_sha256_selector=None,
    )
    assert resolved.resolved_deployment_id == dep_id
    assert resolved.resolved_instance_id == f"inst-{dep_id}"
    assert conn_val.rollbacks == 1
