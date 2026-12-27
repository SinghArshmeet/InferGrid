"""Deterministic CPU-CI-safe unit tests for native TensorRT 11 contracts, cache, and trust."""

from __future__ import annotations

import hashlib
import json
import secrets
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

pytest.importorskip("numpy")
from backend.registry.contracts import ArtifactFormat
from backend.services.registry_adapter import backend_for_artifact_format
from engine.backends.factory import create_backend, supported_backends
from engine.backends.tensorrt import TensorRTBackend
from engine.batching.contracts import BatchCompatibilityKey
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
from engine.contracts.requests import TensorPayload
from engine.runtime.exceptions import EngineError, EngineErrorCode
from engine.runtime.precision import format_execution_config_signature
from engine.tensorrt.cache import TensorRTEngineCache
from engine.tensorrt.contracts import (
    MANIFEST_SCHEMA_VERSION,
    MANIFEST_SIGNING_KEY_ENV,
    MAX_SAFE_WORKSPACE_LIMIT_BYTES,
    TRUSTED_BUILDER_ID,
    TensorRTBuildConfig,
    TensorRTEngineManifest,
    TensorRTOptimizationProfile,
    TensorRTPrecisionMode,
    compute_engine_cache_key,
    manifest_path_for,
    read_engine_bytes_verified,
    resolve_precision_mode,
)


def _sample_profile(
    min_b: int = 1, opt_b: int = 16, max_b: int = 32
) -> TensorRTOptimizationProfile:
    return TensorRTOptimizationProfile(
        input_name="input",
        non_batch_shape=(3, 16, 16),
        min_batch=min_b,
        opt_batch=opt_b,
        max_batch=max_b,
    )


def _sample_manifest(
    engine_bytes: bytes,
    *,
    precision: str = "fp32",
    allow_tf32: bool = False,
    fp16_io: bool = False,
    trt_version: str = "11.5.0.63",
    cc: str = "8.9",
    trusted_builder: str = TRUSTED_BUILDER_ID,
    has_custom_plugins: bool = False,
    source_onnx_sha: str | None = None,
    profile: TensorRTOptimizationProfile | None = None,
    signing_key: str | None = None,
) -> TensorRTEngineManifest:
    prof = profile or _sample_profile()
    onnx_sha = source_onnx_sha or ("a" * 64)
    bcfg = TensorRTBuildConfig(
        profile=prof, precision=precision, allow_tf32=allow_tf32, fp16_io=fp16_io
    )
    ck = compute_engine_cache_key(
        source_onnx_sha256=onnx_sha,
        build_config=bcfg,
        tensorrt_version=trt_version,
        cuda_runtime_version="13.2",
        gpu_compute_capability=cc,
    )
    eng_sha = hashlib.sha256(engine_bytes).hexdigest()
    io_dt = "float16" if fp16_io else "float32"
    manifest = TensorRTEngineManifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        trusted_builder=trusted_builder,
        cache_key=ck,
        model_architecture="tiny_conv",
        source_onnx_sha256=onnx_sha,
        source_weights_sha256="b" * 64,
        engine_sha256=eng_sha,
        engine_size_bytes=len(engine_bytes),
        tensorrt_version=trt_version,
        cuda_runtime_version="13.2",
        driver_version="617.80",
        cudnn_version="92600",
        gpu_name="NVIDIA GeForce RTX 4060 Laptop GPU",
        gpu_compute_capability=cc,
        input_name="input",
        input_shape_pattern=(-1, 3, 16, 16),
        input_dtype=io_dt,
        output_name="logits",
        output_shape_pattern=(-1, 10),
        output_dtype=io_dt,
        precision=precision,
        precision_mode=resolve_precision_mode(
            precision=precision, allow_tf32=allow_tf32, fp16_io=fp16_io
        ).value,
        weight_precision=precision,
        intermediate_precision="fp16" if precision == "fp16" else "fp32",
        allow_tf32=allow_tf32,
        strongly_typed=True,
        profile=prof,
        workspace_limit_bytes=bcfg.workspace_limit_bytes,
        builder_opt_level=bcfg.builder_opt_level,
        avg_timing_iterations=1,
        build_duration_s=1.23,
        peak_build_vram_mib=1200.0,
        num_layers=17,
        timing_cache_used=True,
        timing_cache_hit=False,
        created_at_utc="2026-12-26T00:00:00+00:00",
        has_custom_plugins=has_custom_plugins,
        build_warnings=(),
    )
    if signing_key is not None:
        manifest = manifest.signed(signing_key)
    return manifest


def test_precision_modes_and_profile_validation() -> None:
    assert (
        resolve_precision_mode(precision="fp32", allow_tf32=False, fp16_io=False)
        is TensorRTPrecisionMode.FP32_STRICT
    )
    assert (
        resolve_precision_mode(precision="fp32", allow_tf32=True, fp16_io=False)
        is TensorRTPrecisionMode.FP32_TF32
    )
    assert (
        resolve_precision_mode(precision="fp16", allow_tf32=False, fp16_io=False)
        is TensorRTPrecisionMode.FP16_MIXED_FP32_IO
    )
    assert (
        resolve_precision_mode(precision="fp16", allow_tf32=False, fp16_io=True)
        is TensorRTPrecisionMode.FP16_PURE
    )
    with pytest.raises(ValueError, match="Unsupported TensorRT precision"):
        resolve_precision_mode(precision="int8", allow_tf32=False, fp16_io=False)

    prof = _sample_profile(min_b=2, opt_b=4, max_b=8)
    prof.validate_shape((2, 3, 16, 16))
    prof.validate_shape((8, 3, 16, 16))
    for bad_shape in [(1, 3, 16, 16), (9, 3, 16, 16), (4, 3, 32, 32), (4, 16, 16)]:
        with pytest.raises(EngineError) as exc:
            prof.validate_shape(bad_shape)
        assert exc.value.code is EngineErrorCode.INVALID_SHAPE

    with pytest.raises(ValueError, match="workspace_limit_bytes"):
        TensorRTBuildConfig(profile=prof, workspace_limit_bytes=MAX_SAFE_WORKSPACE_LIMIT_BYTES + 1)
    with pytest.raises(ValueError, match="fp16_io=True"):
        TensorRTBuildConfig(profile=prof, precision="fp32", fp16_io=True)


def test_cache_key_uniqueness_and_signature_isolation() -> None:
    p1 = _sample_profile(min_b=1, opt_b=8, max_b=32)
    p2 = _sample_profile(min_b=1, opt_b=16, max_b=32)
    c1 = TensorRTBuildConfig(profile=p1, precision="fp32", allow_tf32=False)
    c2 = TensorRTBuildConfig(profile=p2, precision="fp32", allow_tf32=False)
    c3 = TensorRTBuildConfig(profile=p1, precision="fp32", allow_tf32=True)
    c4 = TensorRTBuildConfig(profile=p1, precision="fp16", fp16_io=False)

    keys = {
        compute_engine_cache_key(
            source_onnx_sha256="a" * 64,
            build_config=c,
            tensorrt_version="11.5.0.63",
            cuda_runtime_version="13.2",
            gpu_compute_capability="8.9",
        )
        for c in (c1, c2, c3, c4)
    }
    assert len(keys) == 4

    # Execution config signatures isolate distinct engines, profiles, TF32, and opt levels.
    sig_a = format_execution_config_signature(
        input_signature="(-1,3,224,224):float32",
        backend="tensorrt",
        device_type="cuda",
        trt_engine_sha256="1" * 64,
        trt_profile_id="1-16-32",
        trt_builder_opt_level=3,
    )
    sig_b = format_execution_config_signature(
        input_signature="(-1,3,224,224):float32",
        backend="tensorrt",
        device_type="cuda",
        trt_engine_sha256="2" * 64,
        trt_profile_id="1-16-32",
        trt_builder_opt_level=3,
    )
    sig_c = format_execution_config_signature(
        input_signature="(-1,3,224,224):float32",
        backend="tensorrt",
        device_type="cuda",
        trt_engine_sha256="1" * 64,
        trt_profile_id="1-8-32",
        trt_builder_opt_level=3,
    )
    assert len({sig_a, sig_b, sig_c}) == 3


def test_manifest_security_and_trust_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = secrets.token_hex(32)
    other_key = secrets.token_hex(32)
    monkeypatch.setenv(MANIFEST_SIGNING_KEY_ENV, key)

    eng = tmp_path / "model.engine"
    raw = b"fake-serialized-trt-engine-payload"
    eng.write_bytes(raw)
    man = _sample_manifest(raw, signing_key=key)
    man_path = manifest_path_for(eng)
    man_path.write_text(man.to_json(), encoding="utf-8")

    # Happy path passes and returns the EXACT verified bytes (zero double-read)
    loaded = TensorRTEngineManifest.from_json_file(man_path)
    verified_bytes = loaded.verify_before_deserialize(
        eng,
        expected_engine_sha256=man.engine_sha256,
        expected_source_onnx_sha256="a" * 64,
        current_tensorrt_version="11.5.0.63",
        current_compute_capability="8.9",
        expected_precision="fp32",
        expected_allow_tf32=False,
        expected_input_name="input",
        expected_input_dtype="float32",
        expected_output_name="logits",
        expected_output_dtype="float32",
    )
    assert verified_bytes == raw

    # CRITICAL: Self-declared constant builder ID + matching SHA-256 WITHOUT server HMAC rejected!
    unsigned = _sample_manifest(raw, signing_key=None)
    with pytest.raises(EngineError, match="unsigned"):
        unsigned.verify_before_deserialize(eng)

    # Forged signature signed with wrong key rejected!
    forged = _sample_manifest(raw, signing_key=other_key)
    with pytest.raises(EngineError, match="HMAC signature verification failed"):
        forged.verify_before_deserialize(eng)

    # Tampered metadata field breaks HMAC even when digest matches!
    tampered_dict = man.to_dict()
    tampered_dict["allow_tf32"] = True
    with pytest.raises(EngineError, match="HMAC signature verification failed"):
        TensorRTEngineManifest.from_dict(tampered_dict).verify_before_deserialize(eng)

    # Missing or short signing key fails closed!
    monkeypatch.delenv(MANIFEST_SIGNING_KEY_ENV, raising=False)
    with pytest.raises(EngineError, match="not configured"):
        man.verify_before_deserialize(eng)
    monkeypatch.setenv(MANIFEST_SIGNING_KEY_ENV, "too-short")
    with pytest.raises(EngineError, match="at least 32"):
        man.verify_before_deserialize(eng)
    monkeypatch.setenv(MANIFEST_SIGNING_KEY_ENV, key)

    # Symlinks disallowed for both engine and manifest (O_NOFOLLOW)
    sym_eng = tmp_path / "sym.engine"
    sym_eng.symlink_to(eng)
    with pytest.raises(EngineError, match="symlink"):
        read_engine_bytes_verified(sym_eng)
    sym_man = tmp_path / "sym.manifest.json"
    sym_man.symlink_to(man_path)
    with pytest.raises(EngineError, match="symlink"):
        TensorRTEngineManifest.from_json_file(sym_man)

    # Untrusted builder rejected
    with pytest.raises(EngineError, match="Untrusted"):
        _sample_manifest(
            raw, trusted_builder="evil.external", signing_key=key
        ).verify_before_deserialize(eng)

    # Custom plugins rejected
    with pytest.raises(EngineError, match="custom plugins"):
        _sample_manifest(raw, has_custom_plugins=True, signing_key=key).verify_before_deserialize(
            eng
        )

    # Version & CC & TF32 & precision mismatches rejected
    with pytest.raises(EngineError, match="TensorRT version mismatch"):
        man.verify_before_deserialize(eng, current_tensorrt_version="10.9.0")
    with pytest.raises(EngineError, match="compute capability mismatch"):
        man.verify_before_deserialize(eng, current_compute_capability="8.6")
    with pytest.raises(EngineError, match="TF32 setting"):
        man.verify_before_deserialize(eng, expected_allow_tf32=True)
    with pytest.raises(EngineError, match="precision"):
        man.verify_before_deserialize(eng, expected_precision="fp16")
    with pytest.raises(EngineError, match="ONNX provenance"):
        man.verify_before_deserialize(eng, expected_source_onnx_sha256="f" * 64)

    # Modified engine binary rejected
    eng.write_bytes(b"corrupted-" + raw[10:])
    with pytest.raises(EngineError, match="SHA-256 mismatch"):
        man.verify_before_deserialize(eng)

    # Missing manifest rejected
    with pytest.raises(EngineError, match="manifest missing"):
        TensorRTEngineManifest.from_json_file(tmp_path / "missing.manifest.json")


def test_engine_cache_atomic_eviction_and_timing_separation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = secrets.token_hex(32)
    monkeypatch.setenv(MANIFEST_SIGNING_KEY_ENV, key)
    cache = TensorRTEngineCache(tmp_path / "trt_cache", max_bytes=120)
    assert cache.engines_dir != cache.timing_cache_dir

    # Stale temp cleanup
    stale = cache.engines_dir / ".interrupted.tmp"
    stale.write_bytes(b"partial")
    assert cache.cleanup_stale_temps() == 1
    assert not stale.exists()

    # Atomic publish + verify hit (unsigned rejected on lookup!)
    b1 = b"A" * 70
    m1 = _sample_manifest(b1, source_onnx_sha="1" * 64, signing_key=key)
    cache.put_atomic(m1.cache_key, engine_bytes=b1, manifest=m1)
    assert (
        cache.get_verified(
            m1.cache_key,
            current_tensorrt_version="11.5.0.63",
            current_compute_capability="8.9",
        )
        is not None
    )
    assert cache.get_verified(m1.cache_key, signing_key=secrets.token_hex(32)) is None

    # Second entry triggers LRU eviction of first entry (70+70=140 > 120)
    b2 = b"B" * 70
    m2 = _sample_manifest(b2, source_onnx_sha="2" * 64, signing_key=key)
    cache.put_atomic(m2.cache_key, engine_bytes=b2, manifest=m2)
    assert cache.get_verified(m1.cache_key) is None
    assert cache.get_verified(m2.cache_key) is not None

    # Timing cache stored separately
    tc = cache.save_timing_cache_atomic(
        tensorrt_version="11.5.0.63", compute_capability="8.9", cache_bytes=b"tc-bytes"
    )
    assert tc.parent == cache.timing_cache_dir
    summary = cache.summary()
    assert summary["engine_count"] == 1
    assert summary["timing_cache_files"] == 1


def test_factory_registry_batch_key_and_trt_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert BackendType.TENSORRT in supported_backends()
    assert backend_for_artifact_format(ArtifactFormat.TENSORRT_ENGINE) is BackendType.TENSORRT
    backend = create_backend(BackendType.TENSORRT)
    assert isinstance(backend, TensorRTBackend)
    assert backend.name == "tensorrt"
    assert not backend.is_loaded
    assert not backend.health_check()

    # Rejects CPU device explicitly (no silent CPU fallback)
    cpu_spec = ModelSpec(
        identity=ModelIdentity(model_id="m", version="1.0.0"),
        architecture="tiny_conv",
        input_spec=TensorSpec("input", (-1, 3, 16, 16), TensorDType.FLOAT32),
        output_spec=TensorSpec("logits", (-1, 10), TensorDType.FLOAT32),
        backend_config=BackendConfig(
            backend=BackendType.TENSORRT,
            device=DeviceKind.CPU,
            artifact_path=str(tmp_path / "x.engine"),
        ),
    )
    with pytest.raises(EngineError) as exc_cpu:
        backend.load(cpu_spec)
    assert exc_cpu.value.code is EngineErrorCode.UNSUPPORTED_DEVICE

    # TensorRT package unavailable raises clean UNSUPPORTED_BACKEND
    key = secrets.token_hex(32)
    monkeypatch.setenv(MANIFEST_SIGNING_KEY_ENV, key)
    eng = tmp_path / "x.engine"
    raw = b"trt-stub-data"
    eng.write_bytes(raw)
    manifest_path_for(eng).write_text(
        _sample_manifest(raw, signing_key=key).to_json(), encoding="utf-8"
    )
    cuda_spec = ModelSpec(
        identity=ModelIdentity(model_id="m", version="1.0.0"),
        architecture="tiny_conv",
        input_spec=TensorSpec("input", (-1, 3, 16, 16), TensorDType.FLOAT32),
        output_spec=TensorSpec("logits", (-1, 10), TensorDType.FLOAT32),
        backend_config=BackendConfig(
            backend=BackendType.TENSORRT,
            device=DeviceKind.CUDA,
            precision=PrecisionPolicy(
                requested=PrecisionKind.FP32,
                execution_mode=ExecutionMode.EXPERIMENTAL,
            ),
            artifact_path=str(eng),
        ),
    )
    monkeypatch.setitem(sys.modules, "tensorrt", None)
    with pytest.raises(EngineError) as exc_no_trt:
        backend.load(cuda_spec)
    assert exc_no_trt.value.code is EngineErrorCode.UNSUPPORTED_BACKEND

    # Unloaded backend rejects validate/warmup/infer/get_metadata cleanly
    with pytest.raises(EngineError):
        backend.get_metadata()
    with pytest.raises(EngineError):
        backend.warmup(1)
    with pytest.raises(EngineError):
        backend.infer(
            TensorPayload("input", (1, 3, 16, 16), TensorDType.FLOAT32, b"\x00" * 3072), 0
        )

    # Batch compatibility keys isolate distinct TensorRT profile IDs and fp16_io modes
    req = MagicMock()
    req.precision = None
    req.execution_mode = None
    req.tensor = TensorPayload("input", (1, 3, 16, 16), TensorDType.FLOAT32, b"\x00" * 3072)
    spec_a = ModelSpec(
        identity=ModelIdentity(model_id="m", version="1.0.0"),
        architecture="tiny_conv",
        input_spec=TensorSpec("input", (-1, 3, 16, 16), TensorDType.FLOAT32),
        output_spec=TensorSpec("logits", (-1, 10), TensorDType.FLOAT32),
        backend_config=BackendConfig(
            backend=BackendType.TENSORRT, device=DeviceKind.CUDA, trt_profile_id="1-8-32"
        ),
    )
    spec_b = ModelSpec(
        identity=ModelIdentity(model_id="m", version="1.0.0"),
        architecture="tiny_conv",
        input_spec=TensorSpec("input", (-1, 3, 16, 16), TensorDType.FLOAT32),
        output_spec=TensorSpec("logits", (-1, 10), TensorDType.FLOAT32),
        backend_config=BackendConfig(
            backend=BackendType.TENSORRT, device=DeviceKind.CUDA, trt_profile_id="1-16-32"
        ),
    )
    assert BatchCompatibilityKey.from_spec_and_request(spec_a, req) != (
        BatchCompatibilityKey.from_spec_and_request(spec_b, req)
    )
    backend.unload()  # idempotent on unloaded backend


def test_onnx_fp16_converter_mixed_and_pure_modes(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    from engine.tensorrt.precision_convert import convert_onnx_fp32_to_fp16

    tiny_onnx = Path("artifacts/onnx/tiny_conv_fp32.onnx")
    generated_tmp = False
    if not tiny_onnx.is_file():
        # Generate a tiny deterministic temporary ONNX fixture for CI without binaries.
        import numpy as np

        from onnx import TensorProto, helper, numpy_helper

        w = numpy_helper.from_array(np.ones((4, 3, 3, 3), dtype=np.float32) * 0.1, name="W")
        b = numpy_helper.from_array(np.zeros((4,), dtype=np.float32), name="B")
        conv = helper.make_node("Conv", ["input", "W", "B"], ["conv_out"], pads=[1, 1, 1, 1])
        relu = helper.make_node("Relu", ["conv_out"], ["logits"])
        graph = helper.make_graph(
            [conv, relu],
            "tiny_ci",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", 3, 16, 16])],
            [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 4, 16, 16])],
            initializer=[w, b],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
        tiny_onnx = tmp_path / "tiny_ci_fp32.onnx"
        onnx.save(model, str(tiny_onnx))
        generated_tmp = True

    mixed_bytes, _ = convert_onnx_fp32_to_fp16(tiny_onnx, fp16_io=False)
    mixed_model = onnx.load_from_string(mixed_bytes)
    assert mixed_model.graph.input[0].type.tensor_type.elem_type == onnx.TensorProto.FLOAT
    assert mixed_model.graph.output[0].type.tensor_type.elem_type == onnx.TensorProto.FLOAT
    assert any(n.op_type == "Cast" for n in mixed_model.graph.node)

    pure_bytes, _ = convert_onnx_fp32_to_fp16(tiny_onnx, fp16_io=True)
    pure_model = onnx.load_from_string(pure_bytes)
    assert pure_model.graph.input[0].type.tensor_type.elem_type == onnx.TensorProto.FLOAT16
    assert pure_model.graph.output[0].type.tensor_type.elem_type == onnx.TensorProto.FLOAT16
    # Verify original FP32 artifact remained untouched.
    orig_model = onnx.load(str(tiny_onnx))
    assert orig_model.graph.input[0].type.tensor_type.elem_type == onnx.TensorProto.FLOAT
    if not generated_tmp:
        assert (
            json.loads(Path("artifacts/onnx/tiny_conv_fp32.manifest.json").read_text())[
                "input_dtype"
            ]
            == "float32"
        )
