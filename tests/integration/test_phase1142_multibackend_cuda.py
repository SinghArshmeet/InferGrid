"""Phase 11.4.2 multi-backend native CUDA integration tests (PyTorch, ORT CUDA, TensorRT 11.5)."""

from __future__ import annotations

import asyncio
import json
import os
import secrets
from pathlib import Path
from typing import Any

import pytest

np = pytest.importorskip("numpy")

from engine.batching.contracts import BatchCompatibilityKey, BatchingConfig  # noqa: E402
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
from engine.contracts.native_exec import (  # noqa: E402
    DEFAULT_PREPROCESSING_ID,
    IMAGENET_DEFAULT_MEAN,
    IMAGENET_DEFAULT_STD,
    InputLayout,
    NativeAccelerationMode,
    NativeExecutionConfig,
    OutputMode,
)
from engine.contracts.requests import InferenceRequest, TensorPayload  # noqa: E402
from engine.native.availability import load_native_module  # noqa: E402
from engine.native.backend_helpers import NativeMemoryBreakdown, NativeWorkspaceHolder  # noqa: E402
from engine.runtime.exceptions import EngineError, EngineErrorCode  # noqa: E402
from engine.runtime.manager import RuntimeManager  # noqa: E402
from engine.runtime.precision import (  # noqa: E402
    ArtifactBatchValidationSnapshot,
    enforce_native_exec_eligibility,
    format_execution_config_signature,
)
from engine.tensorrt.contracts import (  # noqa: E402
    MANIFEST_SCHEMA_VERSION,
    TRUSTED_BUILDER_ID,
    TensorRTEngineManifest,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
ONNX_DIR = REPO_ROOT / "artifacts" / "onnx"
TRT_BUILDS_JSON = REPO_ROOT / "benchmarks" / "results" / "phase-10" / "engine_builds.json"


def _has_all_gpu_backends() -> bool:
    mod = load_native_module()
    if mod is None or not hasattr(mod, "preprocess_fused_cuda"):
        return False
    try:
        import onnxruntime as ort
        import torch

        import tensorrt as _trt  # noqa: F401

        return bool(
            torch.cuda.is_available()
            and "CUDAExecutionProvider" in ort.get_available_providers()
            and (ONNX_DIR / "resnet18_fp32.onnx").is_file()
            and TRT_BUILDS_JSON.is_file()
        )
    except ImportError:
        return False


_REQUIRES_MULTI_GPU = pytest.mark.skipif(
    not _has_all_gpu_backends(),
    reason="CUDA + native ext + ORT CUDA + TensorRT 11.5 + Phase 10 artifacts required",
)


def _make_cfg(mode: NativeAccelerationMode, k: int = 5) -> NativeExecutionConfig | None:
    if mode is NativeAccelerationMode.STANDARD:
        return None
    if mode is NativeAccelerationMode.PREPROCESS_ONLY:
        return NativeExecutionConfig(
            mode=mode,
            input_layout=InputLayout.NHWC_UINT8_RGB,
            preprocessing_id=DEFAULT_PREPROCESSING_ID,
            input_mean=IMAGENET_DEFAULT_MEAN,
            input_std=IMAGENET_DEFAULT_STD,
        )
    if mode is NativeAccelerationMode.POSTPROCESS_ONLY:
        return NativeExecutionConfig(
            mode=mode,
            output_mode=OutputMode.TOPK_PROBS_INDICES,
            top_k=k,
        )
    return NativeExecutionConfig(
        mode=mode,
        input_layout=InputLayout.NHWC_UINT8_RGB,
        preprocessing_id=DEFAULT_PREPROCESSING_ID,
        input_mean=IMAGENET_DEFAULT_MEAN,
        input_std=IMAGENET_DEFAULT_STD,
        output_mode=OutputMode.TOPK_PROBS_INDICES,
        top_k=k,
    )


def prepare_ephemeral_signed_trt_engine(
    build_key: str,
    tmp_dir: Path,
    signing_key: str,
) -> tuple[Path, str, str]:
    """Copy a Phase 10 TRT engine into ``tmp_dir`` with an ephemeral HMAC-signed v2 manifest.

    Preserves historical unsigned manifests untouched and NEVER weakens trust checks.
    """
    builds: dict[str, Any] = json.loads(TRT_BUILDS_JSON.read_text(encoding="utf-8"))
    info = builds[build_key]
    src_engine = Path(info["engine_path"])
    src_manifest = src_engine.with_suffix(".manifest.json")
    raw_man: dict[str, Any] = json.loads(src_manifest.read_text(encoding="utf-8"))

    # Copy engine bytes (preserves O_NOFOLLOW regular-file invariant; no symlink tricks)
    dst_dir = tmp_dir / build_key
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_engine = dst_dir / src_engine.name
    dst_engine.write_bytes(src_engine.read_bytes())

    raw_man["schema_version"] = MANIFEST_SCHEMA_VERSION
    raw_man["trusted_builder"] = TRUSTED_BUILDER_ID
    raw_man.pop("manifest_hmac_sha256", None)
    signed_man = TensorRTEngineManifest.from_dict(raw_man).signed(signing_key)
    dst_man = dst_engine.with_suffix(".manifest.json")
    dst_man.write_text(signed_man.to_json(), encoding="utf-8")
    return dst_engine, signed_man.engine_sha256, signed_man.source_onnx_sha256


def _attach_validation_snapshot(spec: ModelSpec, batch_sizes: frozenset[int]) -> ModelSpec:
    """Attach an ephemeral artifact-specific validation snapshot for STANDARD admission."""
    from dataclasses import replace

    cfg = spec.backend_config
    if cfg.artifact_sha256 is None:
        return spec
    base_sig = f"({','.join(str(d) for d in spec.input_spec.shape)}):{spec.input_spec.dtype.value}"
    sig = format_execution_config_signature(
        input_signature=base_sig,
        backend=cfg.backend.value,
        device_type=cfg.device.value,
        allow_tf32=cfg.precision.allow_tf32,
        onnx_graph_opt_level=cfg.onnx_graph_opt_level,
        onnx_enable_io_binding=cfg.onnx_enable_io_binding,
        onnx_cudnn_conv_algo_search=cfg.onnx_cudnn_conv_algo_search,
        trt_engine_sha256=cfg.artifact_sha256,
        trt_profile_id=cfg.trt_profile_id,
        trt_builder_opt_level=cfg.trt_builder_opt_level,
        trt_fp16_io=cfg.trt_fp16_io,
        normalize_input=spec.normalize_input,
        input_mean=spec.input_mean,
        input_std=spec.input_std,
    )
    snap = ArtifactBatchValidationSnapshot(
        model_id=spec.identity.model_id,
        model_version=spec.identity.version,
        artifact_id=f"test-{cfg.backend.value}",
        artifact_sha256=cfg.artifact_sha256,
        backend=cfg.backend.value,
        backend_version="test",
        device_type=cfg.device.value,
        device_hardware_identity="cuda:0",
        precision=cfg.precision.requested.value,
        input_signature=sig,
        policy_version="combined_v1",
        passed_batch_sizes=batch_sizes,
    )
    return replace(spec, validation_snapshot=snap)


@pytest.mark.unit
def test_multibackend_eligibility_and_workspace_breakdown_cpu() -> None:
    """CPU-safe eligibility checks across PyTorch, ORT, TensorRT + memory breakdown math."""
    comb = _make_cfg(NativeAccelerationMode.COMBINED, k=5)
    assert comb is not None
    for backend_name in ("pytorch", "onnxruntime", "tensorrt"):
        enforce_native_exec_eligibility(
            spec_backend=backend_name,
            device=DeviceKind.CUDA,
            precision=PrecisionKind.FP32,
            allow_tf32=False,
            normalize_input=True,
            spec_input_mean=IMAGENET_DEFAULT_MEAN,
            spec_input_std=IMAGENET_DEFAULT_STD,
            spec_output_classes=1000,
            native_exec=comb,
            execution_mode=ExecutionMode.STANDARD,
        )

    with pytest.raises(EngineError) as exc_bad:
        enforce_native_exec_eligibility(
            spec_backend="unsupported_rt",
            device=DeviceKind.CUDA,
            precision=PrecisionKind.FP32,
            allow_tf32=False,
            normalize_input=False,
            spec_input_mean=(),
            spec_input_std=(),
            spec_output_classes=1000,
            native_exec=comb,
            execution_mode=ExecutionMode.STANDARD,
        )
    assert exc_bad.value.code is EngineErrorCode.UNSUPPORTED_BACKEND

    holder = NativeWorkspaceHolder()
    empty_bd = holder.memory_breakdown()
    assert empty_bd == NativeMemoryBreakdown()
    assert empty_bd.total_gpu_bytes == 0 and empty_bd.total_native_cuda_bytes == 0
    holder.release()


@_REQUIRES_MULTI_GPU
def test_ort_and_trt_all_four_native_modes_parity_and_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify ORT CUDA (DLPack I/O) and TensorRT 11.5 across all 4 modes via real worker IPC."""
    sig_key = secrets.token_hex(32)
    monkeypatch.setenv("INFERGRID_TRT_MANIFEST_SIGNING_KEY", sig_key)

    trt_eng, trt_sha, src_onnx_sha = prepare_ephemeral_signed_trt_engine(
        "resnet18_fp32_strict", tmp_path, sig_key
    )
    onnx_path = ONNX_DIR / "resnet18_fp32.onnx"
    onnx_man = json.loads((ONNX_DIR / "resnet18_fp32.manifest.json").read_text(encoding="utf-8"))

    specs = {
        "pytorch": ModelSpec(
            identity=ModelIdentity("r18_pt", "1.0.0"),
            architecture="resnet18",
            input_spec=TensorSpec("input", (-1, 3, 224, 224), TensorDType.FLOAT32),
            output_spec=TensorSpec("logits", (-1, 1000), TensorDType.FLOAT32),
            min_batch_size=1,
            max_batch_size=32,
            normalize_input=True,
            input_mean=IMAGENET_DEFAULT_MEAN,
            input_std=IMAGENET_DEFAULT_STD,
            backend_config=BackendConfig(
                backend=BackendType.PYTORCH,
                device=DeviceKind.CUDA,
                precision=PrecisionPolicy(PrecisionKind.FP32, allow_tf32=False),
                warmup_iterations=1,
                use_pretrained=True,
            ),
        ),
        "onnxruntime": ModelSpec(
            identity=ModelIdentity("r18_ort", "1.0.0"),
            architecture="resnet18",
            input_spec=TensorSpec("input", (-1, 3, 224, 224), TensorDType.FLOAT32),
            output_spec=TensorSpec("logits", (-1, 1000), TensorDType.FLOAT32),
            min_batch_size=1,
            max_batch_size=32,
            normalize_input=True,
            input_mean=IMAGENET_DEFAULT_MEAN,
            input_std=IMAGENET_DEFAULT_STD,
            backend_config=BackendConfig(
                backend=BackendType.ONNXRUNTIME,
                device=DeviceKind.CUDA,
                precision=PrecisionPolicy(PrecisionKind.FP32, allow_tf32=False),
                warmup_iterations=1,
                artifact_path=str(onnx_path),
                artifact_sha256=str(onnx_man["artifact_sha256"]),
                onnx_enable_io_binding=True,
                onnx_cudnn_conv_algo_search="DEFAULT",
            ),
        ),
        "tensorrt": ModelSpec(
            identity=ModelIdentity("r18_trt", "1.0.0"),
            architecture="resnet18",
            input_spec=TensorSpec("input", (-1, 3, 224, 224), TensorDType.FLOAT32),
            output_spec=TensorSpec("logits", (-1, 1000), TensorDType.FLOAT32),
            min_batch_size=1,
            max_batch_size=32,
            normalize_input=True,
            input_mean=IMAGENET_DEFAULT_MEAN,
            input_std=IMAGENET_DEFAULT_STD,
            backend_config=BackendConfig(
                backend=BackendType.TENSORRT,
                device=DeviceKind.CUDA,
                precision=PrecisionPolicy(PrecisionKind.FP32, allow_tf32=False),
                warmup_iterations=1,
                artifact_path=str(trt_eng),
                artifact_sha256=trt_sha,
                trt_source_onnx_sha256=src_onnx_sha,
                trt_profile_id="dynamic_b1_32",
            ),
        ),
    }

    rng = np.random.default_rng(11420)
    u8 = rng.integers(0, 256, (4, 224, 224, 3), dtype=np.uint8)
    f32 = np.ascontiguousarray(u8.astype(np.float32).transpose(0, 3, 1, 2) / 255.0)
    p_u8 = TensorPayload("input", u8.shape, TensorDType.UINT8, u8.tobytes())
    p_f32 = TensorPayload("input", f32.shape, TensorDType.FLOAT32, f32.tobytes())

    rt = RuntimeManager()
    rt.start()
    try:
        for bname, raw_spec in specs.items():
            # Keep unsigned historical TRT tests separate; worker inherits signing key env.
            spec = _attach_validation_snapshot(raw_spec, frozenset({4}))
            rt.load_model(spec)
            try:
                r_std = rt.infer(InferenceRequest(f"{bname}-std", spec.identity, p_f32))
                r_pre = rt.infer(
                    InferenceRequest(
                        f"{bname}-pre",
                        spec.identity,
                        p_u8,
                        native_exec=_make_cfg(NativeAccelerationMode.PREPROCESS_ONLY),
                    )
                )
                r_post = rt.infer(
                    InferenceRequest(
                        f"{bname}-post",
                        spec.identity,
                        p_f32,
                        native_exec=_make_cfg(NativeAccelerationMode.POSTPROCESS_ONLY),
                    )
                )
                r_comb = rt.infer(
                    InferenceRequest(
                        f"{bname}-comb",
                        spec.identity,
                        p_u8,
                        native_exec=_make_cfg(NativeAccelerationMode.COMBINED),
                    )
                )
                lg_std = np.frombuffer(r_std.output.data, dtype=np.float32).reshape(4, 1000)
                lg_pre = np.frombuffer(r_pre.output.data, dtype=np.float32).reshape(4, 1000)
                np.testing.assert_allclose(lg_pre, lg_std, atol=1e-5, rtol=1e-4)

                ref_idx = np.argsort(-lg_std, axis=-1, kind="stable")[:, :5]
                for r in (r_post, r_comb):
                    assert r.classification_output is not None
                    got_i = np.frombuffer(
                        r.classification_output.indices_data, dtype=np.int64
                    ).reshape(4, 5)
                    np.testing.assert_array_equal(got_i, ref_idx)
                    assert r.timing.output_bytes == 4 * 5 * 12
                assert r_comb.timing.input_bytes * 4 == r_std.timing.input_bytes
            finally:
                rt.unload_model(spec.identity)
    finally:
        rt.shutdown()


@_REQUIRES_MULTI_GPU
async def test_mixed_backend_and_native_mode_batching_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ensure PyTorch, ORT, and TRT requests with distinct native modes never merge."""
    sig_key = secrets.token_hex(32)
    monkeypatch.setenv("INFERGRID_TRT_MANIFEST_SIGNING_KEY", sig_key)
    trt_eng, trt_sha, src_onnx_sha = prepare_ephemeral_signed_trt_engine(
        "resnet18_fp32_strict", tmp_path, sig_key
    )
    onnx_path = ONNX_DIR / "resnet18_fp32.onnx"
    onnx_man = json.loads((ONNX_DIR / "resnet18_fp32.manifest.json").read_text(encoding="utf-8"))

    sp_pt = ModelSpec(
        identity=ModelIdentity("m_pt", "1.0.0"),
        architecture="resnet18",
        input_spec=TensorSpec("input", (-1, 3, 224, 224), TensorDType.FLOAT32),
        output_spec=TensorSpec("logits", (-1, 1000), TensorDType.FLOAT32),
        min_batch_size=1,
        max_batch_size=8,
        normalize_input=True,
        input_mean=IMAGENET_DEFAULT_MEAN,
        input_std=IMAGENET_DEFAULT_STD,
        backend_config=BackendConfig(
            backend=BackendType.PYTORCH,
            device=DeviceKind.CUDA,
            precision=PrecisionPolicy(PrecisionKind.FP32, allow_tf32=False),
            warmup_iterations=1,
            use_pretrained=True,
        ),
    )
    sp_ort = ModelSpec(
        identity=ModelIdentity("m_ort", "1.0.0"),
        architecture="resnet18",
        input_spec=TensorSpec("input", (-1, 3, 224, 224), TensorDType.FLOAT32),
        output_spec=TensorSpec("logits", (-1, 1000), TensorDType.FLOAT32),
        min_batch_size=1,
        max_batch_size=8,
        normalize_input=True,
        input_mean=IMAGENET_DEFAULT_MEAN,
        input_std=IMAGENET_DEFAULT_STD,
        backend_config=BackendConfig(
            backend=BackendType.ONNXRUNTIME,
            device=DeviceKind.CUDA,
            precision=PrecisionPolicy(PrecisionKind.FP32, allow_tf32=False),
            warmup_iterations=1,
            artifact_path=str(onnx_path),
            artifact_sha256=str(onnx_man["artifact_sha256"]),
            onnx_enable_io_binding=True,
            onnx_cudnn_conv_algo_search="DEFAULT",
        ),
    )
    sp_trt = ModelSpec(
        identity=ModelIdentity("m_trt", "1.0.0"),
        architecture="resnet18",
        input_spec=TensorSpec("input", (-1, 3, 224, 224), TensorDType.FLOAT32),
        output_spec=TensorSpec("logits", (-1, 1000), TensorDType.FLOAT32),
        min_batch_size=1,
        max_batch_size=8,
        normalize_input=True,
        input_mean=IMAGENET_DEFAULT_MEAN,
        input_std=IMAGENET_DEFAULT_STD,
        backend_config=BackendConfig(
            backend=BackendType.TENSORRT,
            device=DeviceKind.CUDA,
            precision=PrecisionPolicy(PrecisionKind.FP32, allow_tf32=False),
            warmup_iterations=1,
            artifact_path=str(trt_eng),
            artifact_sha256=trt_sha,
            trt_source_onnx_sha256=src_onnx_sha,
            trt_profile_id="dynamic_b1_32",
        ),
    )

    sp_ort = _attach_validation_snapshot(sp_ort, frozenset(range(1, 9)))
    sp_trt = _attach_validation_snapshot(sp_trt, frozenset(range(1, 9)))

    u8 = np.zeros((1, 224, 224, 3), dtype=np.uint8)
    p_u8 = TensorPayload("input", u8.shape, TensorDType.UINT8, u8.tobytes())
    comb = _make_cfg(NativeAccelerationMode.COMBINED, k=5)

    rt = RuntimeManager(
        batching_config=BatchingConfig(
            enabled=True,
            max_batch_size=8,
            preferred_batch_sizes=(2, 4, 8),
            max_queue_delay_ms=5.0,
            max_in_flight_batches=3,
        )
    )
    rt.start()
    try:
        for sp in (sp_pt, sp_ort, sp_trt):
            rt.load_model(sp)
        # Keys must be strictly distinct
        r_pt = InferenceRequest("mb-pt", sp_pt.identity, p_u8, native_exec=comb)
        r_ort = InferenceRequest("mb-ort", sp_ort.identity, p_u8, native_exec=comb)
        r_trt = InferenceRequest("mb-trt", sp_trt.identity, p_u8, native_exec=comb)
        k_set = {
            BatchCompatibilityKey.from_spec_and_request(sp_pt, r_pt),
            BatchCompatibilityKey.from_spec_and_request(sp_ort, r_ort),
            BatchCompatibilityKey.from_spec_and_request(sp_trt, r_trt),
        }
        assert len(k_set) == 3

        o_pt, o_ort, o_trt = await asyncio.gather(
            rt.async_infer(r_pt), rt.async_infer(r_ort), rt.async_infer(r_trt)
        )
        assert len({o_pt.batch_id, o_ort.batch_id, o_trt.batch_id}) == 3
        assert o_pt.classification_output is not None and o_ort.classification_output is not None
        assert o_trt.classification_output is not None
        assert os.environ.get("INFERGRID_TRT_MANIFEST_SIGNING_KEY") == sig_key
    finally:
        rt.shutdown()
