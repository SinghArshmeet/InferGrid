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
