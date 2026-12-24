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
