"""Deterministic CPU-CI unit tests for TensorRT builder & backend lifecycle/error paths.

Uses tightly scoped in-memory fakes for ``tensorrt`` and ``torch`` CUDA APIs solely to
exercise manifest verification, TF32 flag control, plugin rejection, OOM classification,
timing-cache wiring, subprocess error handling, and memory accounting on hosts without
TensorRT or a GPU installed. Never records fabricated GPU benchmark claims.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import secrets
import subprocess
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

np = pytest.importorskip("numpy")
from engine.backends.tensorrt import TensorRTBackend  # noqa: E402
from engine.contracts.configuration import (  # noqa: E402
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
from engine.contracts.requests import TensorPayload  # noqa: E402
from engine.runtime.exceptions import EngineError, EngineErrorCode  # noqa: E402
from engine.tensorrt import builder as trt_builder  # noqa: E402
from engine.tensorrt.cache import TensorRTEngineCache  # noqa: E402
from engine.tensorrt.contracts import (  # noqa: E402
    MANIFEST_SCHEMA_VERSION,
    MANIFEST_SIGNING_KEY_ENV,
    TRUSTED_BUILDER_ID,
    TensorRTBuildConfig,
    TensorRTEngineManifest,
    TensorRTOptimizationProfile,
    compute_engine_cache_key,
    manifest_path_for,
)


def _make_fake_trt(
    *,
    parse_ok: bool = True,
    has_plugin: bool = False,
    build_returns_none: bool = False,
    deserialize_returns_none: bool = False,
    execute_ok: bool = True,
    execute_raises: BaseException | None = None,
    io_dtype_str: str = "float32",
    output_shape: tuple[int, ...] = (-1, 10),
    input_name: str = "input",
    output_name: str = "logits",
    flags_cleared: list[int] | None = None,
    flags_set: list[int] | None = None,
) -> types.SimpleNamespace:
    class _ILogger:
        class Severity:
            INTERNAL_ERROR = 0
            ERROR = 1
            WARNING = 2
            INFO = 3
            VERBOSE = 4

        def __init__(self) -> None:
            pass

    class _Tensor:
        def __init__(self, name: str, shape: tuple[int, ...], dt: str) -> None:
            self.name = name
            self.shape = shape
            self.dtype = dt

    class _Layer:
        def __init__(self, ltype: int) -> None:
            self.type = ltype

    class _OptProfile:
        def __init__(self) -> None:
            self.shapes: list[Any] = []

        def set_shape(self, name: str, mn: Any, opt: Any, mx: Any) -> None:
            self.shapes.append((name, mn, opt, mx))

    class _TimingCache:
        def __init__(self, data: bytes) -> None:
            self.data = data or b"tc-data"

        def serialize(self) -> bytes:
            return self.data

    class _Config:
        def __init__(self) -> None:
            self.pool_limits: dict[int, int] = {}
            self.builder_optimization_level = 0
            self.avg_timing_iterations = 0
            self.profiles: list[_OptProfile] = []
            self.timing_cache: _TimingCache | None = None

        def set_memory_pool_limit(self, pool: int, limit: int) -> None:
            self.pool_limits[pool] = limit

        def set_flag(self, flag: int) -> None:
            if flags_set is not None:
                flags_set.append(flag)

        def clear_flag(self, flag: int) -> None:
            if flags_cleared is not None:
                flags_cleared.append(flag)

        def add_optimization_profile(self, prof: _OptProfile) -> None:
            self.profiles.append(prof)

        def create_timing_cache(self, data: bytes) -> _TimingCache:
            return _TimingCache(data)

        def set_timing_cache(self, tc: _TimingCache, *, ignore_mismatch: bool) -> None:
            self.timing_cache = tc

    class _Network:
        num_layers = 2

        def get_layer(self, idx: int) -> _Layer:
            if has_plugin and idx == 1:
                return _Layer(99)  # PLUGIN
            return _Layer(1)

        def get_input(self, idx: int) -> _Tensor:
            return _Tensor(input_name, (-1, 3, 16, 16), io_dtype_str)

        def get_output(self, idx: int) -> _Tensor:
            return _Tensor(output_name, output_shape, io_dtype_str)

    class _Builder:
        def __init__(self, logger: Any) -> None:
            self.logger = logger

        def create_network(self) -> _Network:
            return _Network()

        def create_builder_config(self) -> _Config:
            return _Config()

        def create_optimization_profile(self) -> _OptProfile:
            return _OptProfile()

        def build_serialized_network(self, network: Any, config: Any) -> bytes | None:
            if build_returns_none:
                return None
            return b"serialized-trt-engine-bytes"

    class _Parser:
        num_errors = 0 if parse_ok else 1

        def __init__(self, network: Any, logger: Any) -> None:
            pass

        def parse(self, data: bytes) -> bool:
            return parse_ok

        def get_error(self, idx: int) -> str:
            return "parse failure"

    class _Context:
        device_memory_size_v2 = 1024 * 1024

        def __init__(self) -> None:
            self.shapes: dict[str, tuple[int, ...]] = {}
            self.addrs: dict[str, int] = {}

        def set_input_shape(self, name: str, shape: tuple[int, ...]) -> bool:
            self.shapes[name] = shape
            return True

        def set_tensor_address(self, name: str, ptr: int) -> bool:
            self.addrs[name] = ptr
            return True

        def execute_async_v3(self, stream_handle: int) -> bool:
            if execute_raises is not None:
                raise execute_raises
            return execute_ok

    class _Engine:
        device_memory_size_v2 = 2 * 1024 * 1024
        num_io_tensors = 2

        def get_tensor_name(self, idx: int) -> str:
            return input_name if idx == 0 else output_name

        def get_tensor_mode(self, name: str) -> str:
            return "INPUT" if name == input_name else "OUTPUT"

        def create_execution_context(self) -> _Context:
            return _Context()

    class _Runtime:
        def __init__(self, logger: Any) -> None:
            pass

        def deserialize_cuda_engine(self, data: bytes) -> _Engine | None:
            if deserialize_returns_none:
                return None
            return _Engine()

    return types.SimpleNamespace(
        __version__="11.5.0.63",
        float32="float32",
        float16="float16",
        ILogger=_ILogger,
        Builder=_Builder,
        OnnxParser=_Parser,
        Runtime=_Runtime,
        LayerType=types.SimpleNamespace(PLUGIN=99, PLUGIN_V2=100, PLUGIN_V3=101),
        MemoryPoolType=types.SimpleNamespace(WORKSPACE=0),
        BuilderFlag=types.SimpleNamespace(TF32=6),
        TensorIOMode=types.SimpleNamespace(INPUT="INPUT", OUTPUT="OUTPUT"),
    )


def _make_fake_torch() -> types.SimpleNamespace:
    class _FakeTensor:
        def __init__(self, arr: np.ndarray[Any, Any]) -> None:
            self._arr = arr
            self.dtype = str(arr.dtype)

        def data_ptr(self) -> int:
            return 123456

        def numel(self) -> int:
            return int(self._arr.size)

        def element_size(self) -> int:
            return int(self._arr.itemsize)

        def copy_(self, src: _FakeTensor, non_blocking: bool = False) -> _FakeTensor:
            if isinstance(src, _FakeTensor):
                self._arr[...] = src._arr.reshape(self._arr.shape)
            return self

        def numpy(self) -> np.ndarray[Any, Any]:
            return self._arr

        def __getitem__(self, key: Any) -> _FakeTensor:
            return _FakeTensor(self._arr[key])

    class _FakeStream:
        cuda_stream = 7

        def synchronize(self) -> None:
            pass

    class _FakeEvent:
        def __init__(self, enable_timing: bool = True) -> None:
            pass

        def record(self, stream: Any = None) -> None:
            pass

        def elapsed_time(self, other: Any) -> float:
            return 0.25

    class _FakeCudaCtx:
        def __enter__(self) -> None:
            pass

        def __exit__(self, *args: Any) -> None:
            pass

    def _from_numpy(arr: np.ndarray[Any, Any]) -> _FakeTensor:
        return _FakeTensor(arr.copy())

    def _empty(shape: tuple[int, ...], dtype: Any = "float32", device: str = "cpu") -> _FakeTensor:
        dt = np.float16 if "16" in str(dtype) else np.float32
        return _FakeTensor(np.zeros(shape, dtype=dt))

    return types.SimpleNamespace(
        float32="float32",
        float16="float16",
        device=lambda *args: f"cuda:{args[1] if len(args) > 1 else 0}",
        version=types.SimpleNamespace(cuda="13.2"),
        backends=types.SimpleNamespace(cudnn=types.SimpleNamespace(version=lambda: 92600)),
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            get_device_properties=lambda idx: types.SimpleNamespace(
                name="Fake RTX 4060", major=8, minor=9
            ),
            mem_get_info=lambda idx: (6 * 1024**3, 8 * 1024**3),
            synchronize=lambda: None,
            Stream=lambda device=0: _FakeStream(),
            Event=_FakeEvent,
            stream=lambda s: _FakeCtx(s) if False else _FakeCudaCtx(),
        ),
        from_numpy=_from_numpy,
        empty=_empty,
    )


class _FakeCtx:
    def __init__(self, s: Any) -> None:
        self.s = s


def _make_manifest(
    engine_bytes: bytes,
    *,
    cache_key: str,
    onnx_sha: str,
    prof: TensorRTOptimizationProfile,
    precision: str = "fp32",
    allow_tf32: bool = False,
    fp16_io: bool = False,
    signing_key: str | None = None,
) -> TensorRTEngineManifest:
    io_dt = "float16" if fp16_io else "float32"
    man = TensorRTEngineManifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        trusted_builder=TRUSTED_BUILDER_ID,
        cache_key=cache_key,
        model_architecture="tiny_conv",
        source_onnx_sha256=onnx_sha,
        source_weights_sha256="c" * 64,
        engine_sha256=hashlib.sha256(engine_bytes).hexdigest(),
        engine_size_bytes=len(engine_bytes),
        tensorrt_version="11.5.0.63",
        cuda_runtime_version="13.2",
        driver_version="617.80",
        cudnn_version="92600",
        gpu_name="Fake RTX 4060",
        gpu_compute_capability="8.9",
        input_name="input",
        input_shape_pattern=(-1, 3, 16, 16),
        input_dtype=io_dt,
        output_name="logits",
        output_shape_pattern=(-1, 10),
        output_dtype=io_dt,
        precision=precision,
        precision_mode="fp16_pure" if fp16_io else ("fp32_tf32" if allow_tf32 else "fp32_strict"),
        weight_precision=precision,
        intermediate_precision=precision,
        allow_tf32=allow_tf32,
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


def test_builder_tf32_control_cache_hit_and_error_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = secrets.token_hex(32)
    monkeypatch.setenv(MANIFEST_SIGNING_KEY_ENV, key)
    fake_onnx = tmp_path / "m.onnx"
    fake_onnx.write_bytes(b"onnx-stub")
    onnx_sha = hashlib.sha256(b"onnx-stub").hexdigest()
    prof = TensorRTOptimizationProfile("input", (3, 16, 16), 1, 8, 16)
    cache = TensorRTEngineCache(tmp_path / "cache")

    cleared: list[int] = []
    enabled: list[int] = []
    fake_trt = _make_fake_trt(flags_cleared=cleared, flags_set=enabled)
    fake_torch = _make_fake_torch()
    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    fake_inspection = types.SimpleNamespace(
        sha256=onnx_sha,
        inputs=[("input", (-1, 3, 16, 16))],
        outputs=[("logits", (-1, 10))],
    )
    with (
        patch.object(
            trt_builder, "inspect_and_validate_onnx_artifact", return_value=fake_inspection
        ),
        patch.object(trt_builder, "_read_nvml_used_bytes", return_value=1024 * 1024 * 512),
    ):
        bcfg = TensorRTBuildConfig(profile=prof, precision="fp32", allow_tf32=False)
        eng1, _man1, m1, hit1 = trt_builder._build_engine_in_current_process(
            source_onnx=fake_onnx,
            expected_onnx_sha256=onnx_sha,
            source_weights_sha256="w" * 64,
            model_architecture="tiny_conv",
            build_config=bcfg,
            cache=cache,
        )
        assert not hit1 and eng1.is_file()
        assert 6 in cleared and 6 not in enabled  # TF32 explicitly cleared!

        # Second call returns verified cache hit
        _eng2, _man2, m2, hit2 = trt_builder._build_engine_in_current_process(
            source_onnx=fake_onnx,
            expected_onnx_sha256=onnx_sha,
            source_weights_sha256="w" * 64,
            model_architecture="tiny_conv",
            build_config=bcfg,
            cache=cache,
        )
        assert hit2 and m2.cache_key == m1.cache_key

        # Explicit allow_tf32=True sets TF32 flag
        bcfg_tf32 = TensorRTBuildConfig(profile=prof, precision="fp32", allow_tf32=True)
        trt_builder._build_engine_in_current_process(
            source_onnx=fake_onnx,
            expected_onnx_sha256=onnx_sha,
            source_weights_sha256="w" * 64,
            model_architecture="tiny_conv",
            build_config=bcfg_tf32,
            cache=cache,
        )
        assert 6 in enabled

    # Plugin rejection
    monkeypatch.setitem(sys.modules, "tensorrt", _make_fake_trt(has_plugin=True))
    with (
        patch.object(
            trt_builder, "inspect_and_validate_onnx_artifact", return_value=fake_inspection
        ),
        pytest.raises(EngineError, match="plugin layer"),
    ):
        trt_builder._build_engine_in_current_process(
            source_onnx=fake_onnx,
            expected_onnx_sha256=onnx_sha,
            source_weights_sha256="w" * 64,
            model_architecture="tiny_conv",
            build_config=bcfg,
            cache=cache,
            force_rebuild=True,
        )

    # Parse failure and None serialized network
    monkeypatch.setitem(sys.modules, "tensorrt", _make_fake_trt(parse_ok=False))
    with (
        patch.object(
            trt_builder, "inspect_and_validate_onnx_artifact", return_value=fake_inspection
        ),
        pytest.raises(EngineError, match="parser failed"),
    ):
        trt_builder._build_engine_in_current_process(
            source_onnx=fake_onnx,
            expected_onnx_sha256=onnx_sha,
            source_weights_sha256="w" * 64,
            model_architecture="tiny_conv",
            build_config=bcfg,
            cache=cache,
            force_rebuild=True,
        )

    monkeypatch.setitem(sys.modules, "tensorrt", _make_fake_trt(build_returns_none=True))
    with (
        patch.object(
            trt_builder, "inspect_and_validate_onnx_artifact", return_value=fake_inspection
        ),
        pytest.raises(EngineError, match="returned None"),
    ):
        trt_builder._build_engine_in_current_process(
            source_onnx=fake_onnx,
            expected_onnx_sha256=onnx_sha,
            source_weights_sha256="w" * 64,
            model_architecture="tiny_conv",
            build_config=bcfg,
            cache=cache,
            force_rebuild=True,
        )

    # Subprocess wrapper error handling & JSON decode
    fake_proc_ok = subprocess.CompletedProcess(
        args=["py"], returncode=0, stdout=json.dumps({"engine_path": "x.engine"}) + "\n", stderr=""
    )
    with patch.object(subprocess, "run", return_value=fake_proc_ok):
        res = trt_builder.build_engine_subprocess(
            source_onnx=fake_onnx,
            expected_onnx_sha256=onnx_sha,
            source_weights_sha256="w" * 64,
            model_architecture="tiny_conv",
            build_config=bcfg_tf32,
            cache_dir=tmp_path / "cache",
            force_rebuild=True,
        )
        assert res["engine_path"] == "x.engine"

    fake_proc_err = subprocess.CompletedProcess(args=["py"], returncode=1, stdout="", stderr="boom")
    with (
        patch.object(subprocess, "run", return_value=fake_proc_err),
        pytest.raises(EngineError, match="subprocess failed"),
    ):
        trt_builder.build_engine_subprocess(
            source_onnx=fake_onnx,
            expected_onnx_sha256=onnx_sha,
            source_weights_sha256="w" * 64,
            model_architecture="tiny_conv",
            build_config=bcfg,
            cache_dir=tmp_path / "cache",
        )


def test_backend_full_lifecycle_and_error_classification_with_fakes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = secrets.token_hex(32)
    monkeypatch.setenv(MANIFEST_SIGNING_KEY_ENV, key)
    prof = TensorRTOptimizationProfile("input", (3, 16, 16), 1, 8, 16)
    bcfg = TensorRTBuildConfig(profile=prof, precision="fp32", allow_tf32=False)
    ck = compute_engine_cache_key(
        source_onnx_sha256="a" * 64,
        build_config=bcfg,
        tensorrt_version="11.5.0.63",
        cuda_runtime_version="13.2",
        gpu_compute_capability="8.9",
    )
    eng = tmp_path / f"{ck}.engine"
    raw = b"fake-engine-bytes"
    eng.write_bytes(raw)
    man = _make_manifest(raw, cache_key=ck, onnx_sha="a" * 64, prof=prof, signing_key=key)
    manifest_path_for(eng).write_text(man.to_json(), encoding="utf-8")

    monkeypatch.setitem(sys.modules, "tensorrt", _make_fake_trt())
    monkeypatch.setitem(sys.modules, "torch", _make_fake_torch())

    be = TensorRTBackend()
    spec = ModelSpec(
        identity=ModelIdentity("tiny_conv", "1.0.0"),
        architecture="tiny_conv",
        input_spec=TensorSpec("input", (-1, 3, 16, 16), TensorDType.FLOAT32),
        output_spec=TensorSpec("logits", (-1, 10), TensorDType.FLOAT32),
        min_batch_size=1,
        max_batch_size=16,
        backend_config=BackendConfig(
            backend=BackendType.TENSORRT,
            device=DeviceKind.CUDA,
            precision=PrecisionPolicy(
                requested=PrecisionKind.FP32, execution_mode=ExecutionMode.EXPERIMENTAL
            ),
            artifact_path=str(eng),
            artifact_sha256=man.engine_sha256,
            trt_profile_id="1-8-16",
        ),
    )
    meta = be.load(spec)
    assert meta.backend is BackendType.TENSORRT
    assert be.health_check()
    assert be.engine_device_memory_bytes == 2 * 1024 * 1024
    assert be.context_device_memory_bytes == 1024 * 1024
    assert be.io_buffer_bytes > 0
    assert be.tensorrt_version == "11.5.0.63"
    assert be.manifest is not None
    assert be.device_hardware_identity is not None
    assert be.warmup(0) == 0.0
    assert be.warmup(1) >= 0.0
    assert be.get_metadata().identity.model_id == "tiny_conv"
    mem = be.get_memory_usage()
    assert mem.gpu_reserved_mib is None
    assert mem.gpu_allocated_mib is not None

    arr = np.zeros((2, 3, 16, 16), dtype=np.float32)
    out, timing = be.infer(TensorPayload("input", arr.shape, TensorDType.FLOAT32, arr.tobytes()), 0)
    assert out.shape == (2, 10)
    assert timing.model_exec_ms >= 0.0

    # OOM fault injection keeps retryable=True
    with (
        patch.object(be, "_execute_array", side_effect=RuntimeError("CUDA out of memory")),
        pytest.raises(EngineError) as exc_oom,
    ):
        be.infer(TensorPayload("input", arr.shape, TensorDType.FLOAT32, arr.tobytes()), 0)
    assert exc_oom.value.code is EngineErrorCode.OUT_OF_MEMORY
    assert exc_oom.value.retryable is True

    # Non-OOM failure marks backend unhealthy
    with (
        patch.object(be, "_execute_array", side_effect=RuntimeError("launch failure")),
        pytest.raises(EngineError) as exc_be,
    ):
        be.infer(TensorPayload("input", arr.shape, TensorDType.FLOAT32, arr.tobytes()), 0)
    assert exc_be.value.code is EngineErrorCode.BACKEND_ERROR
    assert not be.health_check()
    with pytest.raises(EngineError, match="unhealthy"):
        be.infer(TensorPayload("input", arr.shape, TensorDType.FLOAT32, arr.tobytes()), 0)

    be.unload()
    assert not be.is_loaded

    # Deserialize returning None raises structured error
    monkeypatch.setitem(sys.modules, "tensorrt", _make_fake_trt(deserialize_returns_none=True))
    with pytest.raises(EngineError, match="deserialize_cuda_engine returned None"):
        be.load(spec)

    # execute_async_v3 returning False raises structured error
    monkeypatch.setitem(sys.modules, "tensorrt", _make_fake_trt(execute_ok=False))
    be.load(spec)
    with pytest.raises(EngineError, match="execute_async_v3 returned False"):
        be.infer(TensorPayload("input", arr.shape, TensorDType.FLOAT32, arr.tobytes()), 0)
    be.unload()

    # Load guard edge cases: wrong backend, missing artifact path, profile overflow, warmup OOM
    wrong_be = dataclasses.replace(
        spec,
        backend_config=dataclasses.replace(spec.backend_config, backend=BackendType.PYTORCH),
    )
    with pytest.raises(EngineError) as exc_wb:
        be.load(wrong_be)
    assert exc_wb.value.code is EngineErrorCode.UNSUPPORTED_BACKEND

    no_art = dataclasses.replace(
        spec,
        backend_config=dataclasses.replace(spec.backend_config, artifact_path=None),
    )
    with pytest.raises(EngineError) as exc_na:
        be.load(no_art)
    assert exc_na.value.code is EngineErrorCode.INVALID_INPUT

    too_big_bs = dataclasses.replace(spec, max_batch_size=64)
    monkeypatch.setitem(sys.modules, "tensorrt", _make_fake_trt())
    with pytest.raises(EngineError) as exc_prof:
        be.load(too_big_bs)
    assert exc_prof.value.code is EngineErrorCode.INVALID_SHAPE

    be.load(spec)
    with (
        patch.object(be, "_execute_array", side_effect=RuntimeError("CUDA out of memory")),
        pytest.raises(EngineError) as exc_woom,
    ):
        be.warmup(1)
    assert exc_woom.value.code is EngineErrorCode.OUT_OF_MEMORY
    be.unload()


def test_builder_dtype_and_helper_edges() -> None:
    assert trt_builder._bytes_to_mib(None) is None
    assert trt_builder._bytes_to_mib(1024 * 1024) == 1.0
    fake_trt = _make_fake_trt()
    assert trt_builder._trt_dtype_to_str("float32", fake_trt) == "float32"
    assert trt_builder._trt_dtype_to_str("float16", fake_trt) == "float16"
    with pytest.raises(EngineError):
        trt_builder._trt_dtype_to_str("int8", fake_trt)
    _ = MagicMock()


def test_builder_cli_main_entrypoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    key = secrets.token_hex(32)
    monkeypatch.setenv(MANIFEST_SIGNING_KEY_ENV, key)
    fake_onnx = tmp_path / "m.onnx"
    fake_onnx.write_bytes(b"onnx-stub")
    onnx_sha = hashlib.sha256(b"onnx-stub").hexdigest()
    monkeypatch.setitem(sys.modules, "tensorrt", _make_fake_trt())
    monkeypatch.setitem(sys.modules, "torch", _make_fake_torch())
    fake_inspection = types.SimpleNamespace(
        sha256=onnx_sha,
        inputs=[("input", (-1, 3, 16, 16))],
        outputs=[("logits", (-1, 10))],
    )
    with (
        patch.object(
            trt_builder, "inspect_and_validate_onnx_artifact", return_value=fake_inspection
        ),
        patch.object(trt_builder, "_read_nvml_used_bytes", return_value=None),
    ):
        rc = trt_builder.main(
            [
                "--onnx",
                str(fake_onnx),
                "--onnx-sha256",
                onnx_sha,
                "--weights-sha256",
                "w" * 64,
                "--arch",
                "tiny_conv",
                "--shape",
                "3,16,16",
                "--min-batch",
                "1",
                "--opt-batch",
                "8",
                "--max-batch",
                "16",
                "--cache-dir",
                str(tmp_path / "cache"),
            ]
        )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload["cache_hit"] is False
    assert payload["num_layers"] == 2


def test_tensorrt_evaluation_adapter_roundtrip_with_fakes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from evaluation.adapters.tensorrt import TensorRTEvaluationAdapter

    key = secrets.token_hex(32)
    monkeypatch.setenv(MANIFEST_SIGNING_KEY_ENV, key)
    prof = TensorRTOptimizationProfile("input", (3, 16, 16), 1, 8, 16)
    bcfg = TensorRTBuildConfig(profile=prof, precision="fp32", allow_tf32=False)
    ck = compute_engine_cache_key(
        source_onnx_sha256="a" * 64,
        build_config=bcfg,
        tensorrt_version="11.5.0.63",
        cuda_runtime_version="13.2",
        gpu_compute_capability="8.9",
    )
    eng = tmp_path / f"{ck}.engine"
    raw = b"fake-eval-engine"
    eng.write_bytes(raw)
    man = _make_manifest(raw, cache_key=ck, onnx_sha="a" * 64, prof=prof, signing_key=key)
    manifest_path_for(eng).write_text(man.to_json(), encoding="utf-8")

    adapter = TensorRTEvaluationAdapter(
        model_name="tiny_conv",
        engine_path=str(eng),
        precision="fp32",
        artifact_sha256=man.engine_sha256,
        max_batch_size=16,
        profile_id="1-8-16",
    )
    assert adapter.backend_name == "tensorrt"
    assert adapter.device == "cuda"
    assert adapter.precision == "fp32"
    assert adapter.timing_method == "trt_cuda_events_execute_async_v3"
    assert adapter.preprocessing is not None
    import torchvision.models  # noqa: F401 — ensure torchvision initialized before fake torch

    monkeypatch.setitem(sys.modules, "tensorrt", _make_fake_trt())
    monkeypatch.setitem(sys.modules, "torch", _make_fake_torch())
    adapter.load()
    assert adapter.backend_version == "11.5.0.63"
    assert adapter.model_load_time_s >= 0.0
    batch = np.zeros((2, 3, 16, 16), dtype=np.float32)
    res = adapter.execute_batch(batch, data_load_ms=0.5, preprocess_ms=0.5)
    assert res.logits.shape == (2, 10)
    assert res.logits.dtype == np.float32
    assert adapter.get_peak_memory_mib() == (None, None)
    adapter.unload()


def test_exact_byte_deserialization_prevents_toctou_swap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prove deserialize_cuda_engine receives the exact verified buffer with zero second read."""
    key = secrets.token_hex(32)
    monkeypatch.setenv(MANIFEST_SIGNING_KEY_ENV, key)
    prof = TensorRTOptimizationProfile("input", (3, 16, 16), 1, 8, 16)
    bcfg = TensorRTBuildConfig(profile=prof, precision="fp32", allow_tf32=False)
    ck = compute_engine_cache_key(
        source_onnx_sha256="a" * 64,
        build_config=bcfg,
        tensorrt_version="11.5.0.63",
        cuda_runtime_version="13.2",
        gpu_compute_capability="8.9",
    )
    eng = tmp_path / f"{ck}.engine"
    verified_raw = b"verified-authentic-engine-bytes"
    eng.write_bytes(verified_raw)
    man = _make_manifest(verified_raw, cache_key=ck, onnx_sha="a" * 64, prof=prof, signing_key=key)
    manifest_path_for(eng).write_text(man.to_json(), encoding="utf-8")

    deserialized: list[bytes] = []
    fake_trt = _make_fake_trt()
    orig_runtime_cls = fake_trt.Runtime

    class _CapturingRuntime(orig_runtime_cls):  # type: ignore[misc,valid-type]
        def deserialize_cuda_engine(self, data: bytes) -> Any:
            deserialized.append(bytes(data))
            return super().deserialize_cuda_engine(data)

    fake_trt.Runtime = _CapturingRuntime
    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt)
    monkeypatch.setitem(sys.modules, "torch", _make_fake_torch())

    # Simulate an attacker swapping the file on disk AFTER verify_before_deserialize returns.
    orig_verify = TensorRTEngineManifest.verify_before_deserialize

    def _swap_after_verify(self: TensorRTEngineManifest, path: Path, **kwargs: Any) -> bytes:
        data = orig_verify(self, path, **kwargs)
        path.write_bytes(b"EVIL-SWAPPED-PAYLOAD-AFTER-CHK!")
        return data

    be = TensorRTBackend()
    spec = ModelSpec(
        identity=ModelIdentity("tiny_conv", "1.0.0"),
        architecture="tiny_conv",
        input_spec=TensorSpec("input", (-1, 3, 16, 16), TensorDType.FLOAT32),
        output_spec=TensorSpec("logits", (-1, 10), TensorDType.FLOAT32),
        min_batch_size=1,
        max_batch_size=16,
        backend_config=BackendConfig(
            backend=BackendType.TENSORRT,
            device=DeviceKind.CUDA,
            precision=PrecisionPolicy(
                requested=PrecisionKind.FP32, execution_mode=ExecutionMode.EXPERIMENTAL
            ),
            artifact_path=str(eng),
            artifact_sha256=man.engine_sha256,
            trt_profile_id="1-8-16",
        ),
    )
    with patch.object(TensorRTEngineManifest, "verify_before_deserialize", _swap_after_verify):
        be.load(spec)
    try:
        assert deserialized == [verified_raw]
    finally:
        be.unload()
