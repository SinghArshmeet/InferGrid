"""Unit tests verifying TensorRT manifest sidecar validation and atomic persistence."""

from __future__ import annotations

import hashlib
import secrets
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from backend.registry.contracts import ArtifactFormat, VersionStatus
from backend.registry.exceptions import RegistryError
from backend.registry.service import ModelRegistryService, _write_trt_manifest_sidecar
from backend.storage.local import LocalArtifactStore
from engine.runtime.exceptions import EngineError
from engine.tensorrt.contracts import (
    MANIFEST_SCHEMA_VERSION,
    MANIFEST_SIGNING_KEY_ENV,
    TRUSTED_BUILDER_ID,
    TensorRTBuildConfig,
    TensorRTEngineManifest,
    TensorRTOptimizationProfile,
    compute_engine_cache_key,
    manifest_path_for,
)


def _make_manifest(
    engine_bytes: bytes, *, signing_key: str | None = None
) -> TensorRTEngineManifest:
    prof = TensorRTOptimizationProfile("input", (3, 16, 16), 1, 8, 16)
    bcfg = TensorRTBuildConfig(profile=prof, precision="fp32", allow_tf32=False)
    ck = compute_engine_cache_key(
        source_onnx_sha256="a" * 64,
        build_config=bcfg,
        tensorrt_version="11.5.0.63",
        cuda_runtime_version="13.2",
        gpu_compute_capability="8.9",
    )
    man = TensorRTEngineManifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        trusted_builder=TRUSTED_BUILDER_ID,
        cache_key=ck,
        model_architecture="tiny_conv",
        source_onnx_sha256="a" * 64,
        source_weights_sha256="b" * 64,
        engine_sha256=hashlib.sha256(engine_bytes).hexdigest(),
        engine_size_bytes=len(engine_bytes),
        tensorrt_version="11.5.0.63",
        cuda_runtime_version="13.2",
        driver_version="617.80",
        cudnn_version="92600",
        gpu_name="RTX 4060",
        gpu_compute_capability="8.9",
        input_name="input",
        input_shape_pattern=(-1, 3, 16, 16),
        input_dtype="float32",
        output_name="logits",
        output_shape_pattern=(-1, 10),
        output_dtype="float32",
        precision="fp32",
        precision_mode="fp32_strict",
        weight_precision="fp32",
        intermediate_precision="fp32",
        allow_tf32=False,
        strongly_typed=True,
        profile=prof,
        workspace_limit_bytes=256 * 1024 * 1024,
        builder_opt_level=3,
        avg_timing_iterations=1,
        build_duration_s=0.1,
        peak_build_vram_mib=1024.0,
        num_layers=2,
        timing_cache_used=True,
        timing_cache_hit=False,
        created_at_utc="2026-12-26T00:00:00+00:00",
        has_custom_plugins=False,
        build_warnings=(),
    )
    return man.signed(signing_key) if signing_key is not None else man


@pytest.mark.asyncio
async def test_register_trt_artifact_persists_manifest_sidecar_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = secrets.token_hex(32)
    monkeypatch.setenv(MANIFEST_SIGNING_KEY_ENV, key)
    src_eng = tmp_path / "src.engine"
    raw = b"verified-trt-engine-payload"
    src_eng.write_bytes(raw)
    man = _make_manifest(raw, signing_key=key)
    manifest_path_for(src_eng).write_text(man.to_json(), encoding="utf-8")

    store = LocalArtifactStore(tmp_path / "store")
    repo = MagicMock()
    ver = MagicMock(id=uuid4(), model_id=uuid4(), status=VersionStatus.REGISTERED)
    repo.get_version_by_id = AsyncMock(return_value=ver)
    art = MagicMock(id=uuid4(), sha256_digest=man.engine_sha256)
    repo.create_artifact = AsyncMock(return_value=art)
    repo.append_event = AsyncMock()

    svc = ModelRegistryService(repo, store)
    await svc.register_artifact(
        version_id=ver.id,
        source_path=src_eng,
        artifact_format=ArtifactFormat.TENSORRT_ENGINE,
    )
    stored_key = repo.create_artifact.call_args.kwargs["storage_key"]
    stored_bin = store.get(stored_key)
    stored_man = manifest_path_for(stored_bin)
    assert stored_man.is_file()
    loaded = TensorRTEngineManifest.from_json_file(stored_man)
    assert loaded.engine_sha256 == man.engine_sha256
    loaded.verify_signature(key)

    # Unauthorized sidecar replacement with different metadata MUST be rejected!
    with pytest.raises(RegistryError, match="Refusing to overwrite"):
        _write_trt_manifest_sidecar(stored_bin, b'{"tampered": true}')

    # Idempotent re-write of identical verified manifest bytes succeeds.
    _write_trt_manifest_sidecar(stored_bin, stored_man.read_bytes())

    # Unreferenced cleanup deletes both blob and sidecar manifest.
    deleted = store.delete_unreferenced(set())
    assert deleted == [stored_key]
    assert not stored_bin.exists()
    assert not stored_man.exists()


@pytest.mark.asyncio
async def test_register_trt_artifact_rejects_missing_or_tampered_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = secrets.token_hex(32)
    monkeypatch.setenv(MANIFEST_SIGNING_KEY_ENV, key)
    store = LocalArtifactStore(tmp_path / "store")
    repo = MagicMock()
    ver = MagicMock(id=uuid4(), model_id=uuid4(), status=VersionStatus.REGISTERED)
    repo.get_version_by_id = AsyncMock(return_value=ver)
    svc = ModelRegistryService(repo, store)

    bad_eng = tmp_path / "no_manifest.engine"
    bad_eng.write_bytes(b"untrusted-byte")
    with pytest.raises(EngineError, match="manifest missing"):
        await svc.register_artifact(
            version_id=ver.id,
            source_path=bad_eng,
            artifact_format=ArtifactFormat.TENSORRT_ENGINE,
        )

    # Unsigned self-declared manifest MUST be rejected at registration!
    unsigned = _make_manifest(b"untrusted-byte", signing_key=None)
    manifest_path_for(bad_eng).write_text(unsigned.to_json(), encoding="utf-8")
    with pytest.raises(EngineError, match="unsigned"):
        await svc.register_artifact(
            version_id=ver.id,
            source_path=bad_eng,
            artifact_format=ArtifactFormat.TENSORRT_ENGINE,
        )

    man = _make_manifest(b"original-bytes", signing_key=key)
    manifest_path_for(bad_eng).write_text(man.to_json(), encoding="utf-8")
    with pytest.raises(EngineError, match="SHA-256 mismatch"):
        await svc.register_artifact(
            version_id=ver.id,
            source_path=bad_eng,
            artifact_format=ArtifactFormat.TENSORRT_ENGINE,
        )


def _mp_manifest_writer(
    engine_blob_path: str,
    manifest_bytes: bytes,
    barrier: object,
    out_queue: object,
) -> None:
    """Top-level spawn-safe worker racing on ``_write_trt_manifest_sidecar``."""
    from multiprocessing.synchronize import Barrier as BarrierType
    from queue import Queue

    assert isinstance(barrier, BarrierType)
    assert isinstance(out_queue, Queue) or hasattr(out_queue, "put")
    barrier.wait(timeout=10.0)
    try:
        _write_trt_manifest_sidecar(Path(engine_blob_path), manifest_bytes)
        out_queue.put(("ok", manifest_bytes))
    except RegistryError as exc:
        out_queue.put(("registry_error", exc.code.value))
    except Exception as exc:  # pragma: no cover — diagnostic capture
        out_queue.put(("unexpected", f"{type(exc).__name__}: {exc}"))


def _mp_probe_worker_signing_key(
    key: str,
    out_queue: object,
) -> None:
    """Top-level spawn-safe check verifying ``worker_main`` sets child env only."""
    import multiprocessing as mp
    import os
    import threading

    from engine.workers.process import worker_main
    from engine.workers.protocol import IPCCommand, recv_ipc_message, send_ipc_message

    assert hasattr(out_queue, "put")
    parent_conn, child_conn = mp.get_context("spawn").Pipe(duplex=True)

    def _driver() -> None:
        try:
            assert parent_conn.poll(10.0)
            ready = recv_ipc_message(parent_conn)
            assert ready.header.get("cmd") == IPCCommand.READY.value
            out_queue.put(os.environ.get(MANIFEST_SIGNING_KEY_ENV))
            send_ipc_message(
                parent_conn,
                {"msg_id": "shutdown-1", "cmd": IPCCommand.SHUTDOWN.value, "payload": {}},
            )
            assert parent_conn.poll(10.0)
            recv_ipc_message(parent_conn)
        except Exception as exc:  # pragma: no cover — diagnostic capture
            out_queue.put(f"ERROR:{type(exc).__name__}:{exc}")
        finally:
            parent_conn.close()

    driver = threading.Thread(target=_driver, daemon=True)
    driver.start()
    try:
        # worker_main installs SIGINT handler, so it must execute on the main thread.
        worker_main(child_conn, trt_manifest_signing_key=key)
    finally:
        driver.join(timeout=5.0)
        child_conn.close()


def test_atomic_manifest_sidecar_threaded_race_no_overwrite(tmp_path: Path) -> None:
    """Concurrent threads racing with different metadata: exactly 1 wins, zero overwrites."""
    import threading

    eng_blob = tmp_path / "abc.bin"
    eng_blob.write_bytes(b"engine-data")
    payload_a = b'{"version":"A","seq":1}'
    payload_b = b'{"version":"B","seq":2}'
    barrier = threading.Barrier(2)
    results: list[tuple[str, bytes | str]] = []
    lock = threading.Lock()

    def _run(payload: bytes) -> None:
        barrier.wait(timeout=5.0)
        try:
            _write_trt_manifest_sidecar(eng_blob, payload)
            outcome: tuple[str, bytes | str] = ("ok", payload)
        except RegistryError as exc:
            outcome = ("rejected", exc.code.value)
        with lock:
            results.append(outcome)

    t1 = threading.Thread(target=_run, args=(payload_a,))
    t2 = threading.Thread(target=_run, args=(payload_b,))
    t1.start()
    t2.start()
    t1.join(timeout=10.0)
    t2.join(timeout=10.0)

    winners = [val for status, val in results if status == "ok"]
    rejected = [val for status, val in results if status == "rejected"]
    assert len(winners) == 1
    assert rejected == ["ARTIFACT_CORRUPT"]
    assert manifest_path_for(eng_blob).read_bytes() == winners[0]
    assert list(tmp_path.glob(".trt-manifest-*.tmp")) == []


def test_atomic_manifest_sidecar_multiprocess_race_and_idempotency(tmp_path: Path) -> None:
    """Independent spawned processes cannot overwrite each other; identical writes succeed."""
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    eng_blob = tmp_path / "mp_race.bin"
    eng_blob.write_bytes(b"engine-data")
    payload_a = b'{"writer":"proc-A"}'
    payload_b = b'{"writer":"proc-B"}'
    barrier = ctx.Barrier(2)
    out_q = ctx.Queue()

    p1 = ctx.Process(target=_mp_manifest_writer, args=(str(eng_blob), payload_a, barrier, out_q))
    p2 = ctx.Process(target=_mp_manifest_writer, args=(str(eng_blob), payload_b, barrier, out_q))
    p1.start()
    p2.start()
    p1.join(timeout=15.0)
    p2.join(timeout=15.0)
    assert p1.exitcode == 0 and p2.exitcode == 0

    outcomes = [out_q.get(timeout=5.0), out_q.get(timeout=5.0)]
    winners = [val for status, val in outcomes if status == "ok"]
    rejected = [val for status, val in outcomes if status == "registry_error"]
    assert len(winners) == 1
    assert rejected == ["ARTIFACT_CORRUPT"]
    assert manifest_path_for(eng_blob).read_bytes() == winners[0]
    assert list(tmp_path.glob(".trt-manifest-*.tmp")) == []

    # Concurrent identical writers for a fresh blob both succeed idempotently.
    eng_same = tmp_path / "mp_same.bin"
    eng_same.write_bytes(b"engine-data")
    identical = b'{"writer":"same"}'
    barrier2 = ctx.Barrier(2)
    out_q2 = ctx.Queue()
    p3 = ctx.Process(target=_mp_manifest_writer, args=(str(eng_same), identical, barrier2, out_q2))
    p4 = ctx.Process(target=_mp_manifest_writer, args=(str(eng_same), identical, barrier2, out_q2))
    p3.start()
    p4.start()
    p3.join(timeout=15.0)
    p4.join(timeout=15.0)
    assert p3.exitcode == 0 and p4.exitcode == 0
    same_outcomes = [out_q2.get(timeout=5.0), out_q2.get(timeout=5.0)]
    assert [s for s, _ in same_outcomes] == ["ok", "ok"]
    assert manifest_path_for(eng_same).read_bytes() == identical
    assert list(tmp_path.glob(".trt-manifest-*.tmp")) == []


def test_atomic_manifest_sidecar_symlink_rejected_and_partial_tmp_recoverable(
    tmp_path: Path,
) -> None:
    """Symlink targets are never followed/replaced; leftover partial tmp files do not block."""
    target = tmp_path / "victim.json"
    target.write_bytes(b'{"victim":true}')
    eng_sym = tmp_path / "sym.bin"
    eng_sym.write_bytes(b"engine-data")
    sym_manifest = manifest_path_for(eng_sym)
    sym_manifest.symlink_to(target)

    with pytest.raises(EngineError, match="symlinks disallowed"):
        _write_trt_manifest_sidecar(eng_sym, b'{"new":true}')
    assert sym_manifest.is_symlink()
    assert target.read_bytes() == b'{"victim":true}'

    # Interrupted partial temp file does not block subsequent atomic publication.
    eng_rec = tmp_path / "recover.bin"
    eng_rec.write_bytes(b"engine-data")
    leftover = tmp_path / ".trt-manifest-interrupted.tmp"
    leftover.write_bytes(b'{"trunc')
    valid = b'{"complete":true}'
    _write_trt_manifest_sidecar(eng_rec, valid)
    assert manifest_path_for(eng_rec).read_bytes() == valid
    assert leftover.exists()  # unrelated leftover file untouched


@pytest.mark.asyncio
async def test_signing_key_settings_env_consistency_and_worker_propagation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify .env Settings, registry service, and spawned worker agree on key & fail closed."""
    import multiprocessing as mp
    import os

    from backend.core.config import Settings
    from engine.tensorrt.contracts import resolve_manifest_signing_key
    from engine.workers.supervisor import WorkerSupervisor

    monkeypatch.delenv(MANIFEST_SIGNING_KEY_ENV, raising=False)
    key = secrets.token_hex(32)

    # Whitespace-only or too-short keys rejected identically by Settings & contracts.
    for bad in ("   " * 12, "x" * 31, f"  {'x' * 30}  "):
        with pytest.raises(ValueError, match="32"):
            Settings(_env_file=None, trt_manifest_signing_key=bad)
        with pytest.raises(EngineError, match="signing key"):
            resolve_manifest_signing_key(bad)

    # Settings loads key from .env and strips whitespace; repr never leaks key.
    env_file = tmp_path / ".env"
    env_file.write_text(f"{MANIFEST_SIGNING_KEY_ENV}=  {key}  \n", encoding="utf-8")
    settings = Settings(_env_file=str(env_file))
    assert settings.trt_manifest_signing_key == key
    assert key not in repr(settings)

    # Registry service using Settings key succeeds even when os.environ lacks the key.
    src_eng = tmp_path / "env_key.engine"
    raw = b"signed-via-dotenv-key"
    src_eng.write_bytes(raw)
    man = _make_manifest(raw, signing_key=key)
    manifest_path_for(src_eng).write_text(man.to_json(), encoding="utf-8")

    store = LocalArtifactStore(tmp_path / "store")
    repo = MagicMock()
    ver = MagicMock(id=uuid4(), model_id=uuid4(), status=VersionStatus.REGISTERED)
    repo.get_version_by_id = AsyncMock(return_value=ver)
    repo.create_artifact = AsyncMock(
        return_value=MagicMock(id=uuid4(), sha256_digest=man.engine_sha256)
    )
    repo.append_event = AsyncMock()

    svc_with_key = ModelRegistryService(
        repo, store, trt_manifest_signing_key=settings.trt_manifest_signing_key
    )
    await svc_with_key.register_artifact(
        version_id=ver.id,
        source_path=src_eng,
        artifact_format=ArtifactFormat.TENSORRT_ENGINE,
    )

    # Without Settings key and without os.environ, registry MUST fail closed.
    svc_no_key = ModelRegistryService(repo, store)
    with pytest.raises(EngineError, match="not configured"):
        await svc_no_key.register_artifact(
            version_id=ver.id,
            source_path=src_eng,
            artifact_format=ArtifactFormat.TENSORRT_ENGINE,
        )

    # WorkerSupervisor rejects short key before spawning.
    with pytest.raises(EngineError, match="at least 32"):
        WorkerSupervisor(trt_manifest_signing_key="too-short")

    # Spawned worker receives the configured key in its own env without mutating parent env.
    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    proc = ctx.Process(target=_mp_probe_worker_signing_key, args=(key, out_q))
    proc.start()
    proc.join(timeout=15.0)
    assert proc.exitcode == 0
    assert out_q.get(timeout=5.0) == key
    assert MANIFEST_SIGNING_KEY_ENV not in os.environ

    # Supervisor start + restart preserves healthy worker lifecycle with configured key.
    sup = WorkerSupervisor(trt_manifest_signing_key=settings.trt_manifest_signing_key)
    try:
        sup.start()
        assert sup.is_alive()
        sup.restart()
        assert sup.is_alive()
        assert sup.restart_count == 1
    finally:
        sup.stop()
