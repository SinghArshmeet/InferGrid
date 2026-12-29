"""Phase 11.4.1 unit, contract, batching, failure, and live CUDA worker integration tests."""

from __future__ import annotations

import asyncio
from unittest.mock import patch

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
    CompactTopKOutput,
    InputLayout,
    NativeAccelerationMode,
    NativeExecutionConfig,
    OutputMode,
    estimate_native_workspace_bytes,
)
from engine.contracts.requests import InferenceRequest, TensorPayload  # noqa: E402
from engine.contracts.responses import InferenceTiming  # noqa: E402
from engine.native.availability import load_native_module  # noqa: E402
from engine.runtime.exceptions import EngineError, EngineErrorCode  # noqa: E402
from engine.runtime.manager import RuntimeManager  # noqa: E402
from engine.runtime.precision import enforce_native_exec_eligibility  # noqa: E402
from engine.runtime.validation import validate_input_payload  # noqa: E402
from engine.workers.protocol import (  # noqa: E402
    model_spec_from_dict,
    model_spec_to_dict,
    timing_from_dict,
    timing_to_dict,
)


def _has_cuda_and_native() -> bool:
    mod = load_native_module()
    if mod is None or not hasattr(mod, "preprocess_fused_cuda"):
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


_REQUIRES_CUDA_NATIVE = pytest.mark.skipif(
    not _has_cuda_and_native(),
    reason="CUDA or optional _infergrid_cuda extension unavailable",
)


def _make_pre_cfg() -> NativeExecutionConfig:
    return NativeExecutionConfig(
        mode=NativeAccelerationMode.PREPROCESS_ONLY,
        input_layout=InputLayout.NHWC_UINT8_RGB,
        preprocessing_id=DEFAULT_PREPROCESSING_ID,
        input_mean=IMAGENET_DEFAULT_MEAN,
        input_std=IMAGENET_DEFAULT_STD,
    )


def _make_post_cfg(k: int = 5) -> NativeExecutionConfig:
    return NativeExecutionConfig(
        mode=NativeAccelerationMode.POSTPROCESS_ONLY,
        output_mode=OutputMode.TOPK_PROBS_INDICES,
        top_k=k,
    )


def _make_combined_cfg(k: int = 5) -> NativeExecutionConfig:
    return NativeExecutionConfig(
        mode=NativeAccelerationMode.COMBINED,
        input_layout=InputLayout.NHWC_UINT8_RGB,
        preprocessing_id=DEFAULT_PREPROCESSING_ID,
        input_mean=IMAGENET_DEFAULT_MEAN,
        input_std=IMAGENET_DEFAULT_STD,
        output_mode=OutputMode.TOPK_PROBS_INDICES,
        top_k=k,
    )


def _make_spec(
    *,
    arch: str = "tiny_conv",
    classes: int = 10,
    h: int = 32,
    w: int = 32,
    device: DeviceKind = DeviceKind.CUDA,
    backend: BackendType = BackendType.PYTORCH,
    precision: PrecisionKind = PrecisionKind.FP32,
    allow_tf32: bool = False,
    normalize_input: bool = True,
    use_pretrained: bool = False,
    native_exec: NativeExecutionConfig | None = None,
    instance_id: str | None = None,
) -> ModelSpec:
    return ModelSpec(
        identity=ModelIdentity(model_id=arch, version="1.0.0", instance_id=instance_id),
        architecture=arch,
        input_spec=TensorSpec("input", (-1, 3, h, w), TensorDType.FLOAT32),
        output_spec=TensorSpec("logits", (-1, classes), TensorDType.FLOAT32),
        min_batch_size=1,
        max_batch_size=32,
        normalize_input=normalize_input,
        input_mean=IMAGENET_DEFAULT_MEAN if normalize_input else (),
        input_std=IMAGENET_DEFAULT_STD if normalize_input else (),
        backend_config=BackendConfig(
            backend=backend,
            device=device,
            precision=PrecisionPolicy(requested=precision, allow_tf32=allow_tf32),
            warmup_iterations=1,
            use_pretrained=use_pretrained,
        ),
        native_exec=native_exec,
    )


@pytest.mark.unit
def test_native_execution_contracts_and_validation_cpu() -> None:
    """Validate all 4 modes, invalid combinations, serialization, and byte estimation."""
    std = NativeExecutionConfig()
    assert not std.is_accelerated and not std.uses_native_preprocess
    assert not std.uses_native_postprocess

    pre = _make_pre_cfg()
    post = _make_post_cfg(5)
    comb = _make_combined_cfg(5)
    for cfg in (std, pre, post, comb):
        assert NativeExecutionConfig.from_dict(cfg.to_dict()) == cfg

    # Reject inconsistent combinations
    for bad_kwargs in (
        {"contract_version": "v99"},
        {"block_size": 30},
        {"block_size": 96},
        {"mode": NativeAccelerationMode.PREPROCESS_ONLY},
        {
            "mode": NativeAccelerationMode.PREPROCESS_ONLY,
            "input_layout": InputLayout.NHWC_UINT8_RGB,
            "preprocessing_id": "",
            "input_mean": IMAGENET_DEFAULT_MEAN,
            "input_std": IMAGENET_DEFAULT_STD,
        },
        {
            "mode": NativeAccelerationMode.PREPROCESS_ONLY,
            "input_layout": InputLayout.NHWC_UINT8_RGB,
            "preprocessing_id": "x",
            "input_mean": (0.5, 0.5),
            "input_std": IMAGENET_DEFAULT_STD,
        },
        {
            "mode": NativeAccelerationMode.PREPROCESS_ONLY,
            "input_layout": InputLayout.NHWC_UINT8_RGB,
            "preprocessing_id": "x",
            "input_mean": IMAGENET_DEFAULT_MEAN,
            "input_std": (0.2, 0.0, 0.2),
        },
        {"input_layout": InputLayout.NHWC_UINT8_RGB},
        {"mode": NativeAccelerationMode.POSTPROCESS_ONLY},
        {
            "mode": NativeAccelerationMode.POSTPROCESS_ONLY,
            "output_mode": OutputMode.TOPK_PROBS_INDICES,
            "top_k": 0,
        },
        {
            "mode": NativeAccelerationMode.POSTPROCESS_ONLY,
            "output_mode": OutputMode.TOPK_PROBS_INDICES,
            "top_k": 65,
        },
        {"output_mode": OutputMode.TOPK_PROBS_INDICES, "top_k": 5},
        {"top_k": 5},
    ):
        with pytest.raises(ValueError):
            NativeExecutionConfig(**bad_kwargs)  # type: ignore[arg-type]

    # CompactTopKOutput validation
    p_b = np.full((2, 3), 0.2, dtype=np.float32).tobytes()
    i_b = np.array([[0, 1, 2], [2, 1, 0]], dtype=np.int64).tobytes()
    co = CompactTopKOutput(
        batch_size=2, k=3, full_classes=10, probabilities_data=p_b, indices_data=i_b
    )
    assert co.total_bytes == 2 * 3 * 12
    with pytest.raises(ValueError):
        CompactTopKOutput(
            batch_size=2, k=3, full_classes=10, probabilities_data=b"bad", indices_data=i_b
        )
    with pytest.raises(ValueError):
        CompactTopKOutput(
            batch_size=2, k=3, full_classes=2, probabilities_data=p_b, indices_data=i_b
        )

    # Workspace byte accounting
    assert (
        estimate_native_workspace_bytes(
            native_exec=std, batch_size=32, input_chw=(3, 224, 224), num_classes=1000
        )
        == 0
    )
    ws_comb = estimate_native_workspace_bytes(
        native_exec=comb, batch_size=4, input_chw=(3, 224, 224), num_classes=1000
    )
    # PostprocessWorkspace allocates alloc_k = min(max(k, 16), 64) for warp-friendly Top-K
    assert ws_comb == (
        4 * 3 * 224 * 224 + 2 * 4 * 3 * 224 * 224 * 4 + 2 * 4 * 1000 * 4 + 4 * 16 * 12
    )

    # IPC protocol round-trip with native_exec & additive timing fields
    spec = _make_spec(native_exec=comb)
    assert model_spec_from_dict(model_spec_to_dict(spec)).native_exec == comb
    tm = InferenceTiming(
        admission_timestamp_ns=123,
        preprocess_ms=0.5,
        postprocess_ms=0.2,
        input_bytes=100,
        output_bytes=60,
        native_mode="combined",
        workspace_reused=True,
    )
    assert timing_from_dict(timing_to_dict(tm)) == tm


@pytest.mark.unit
def test_native_eligibility_input_validation_and_batch_keys_cpu() -> None:
    """Reject unsupported backends/devices/precisions/dtypes/mismatched norm & isolate keys."""
    comb = _make_combined_cfg(5)
    pre = _make_pre_cfg()
    post = _make_post_cfg(5)
    post1 = _make_post_cfg(1)

    for backend, dev, prec, tf32, mean, classes, expected_code in (
        (
            "unknown_backend",
            DeviceKind.CUDA,
            PrecisionKind.FP32,
            False,
            IMAGENET_DEFAULT_MEAN,
            10,
            EngineErrorCode.UNSUPPORTED_BACKEND,
        ),
        (
            "jax",
            DeviceKind.CUDA,
            PrecisionKind.FP32,
            False,
            IMAGENET_DEFAULT_MEAN,
            10,
            EngineErrorCode.UNSUPPORTED_BACKEND,
        ),
        (
            "pytorch",
            DeviceKind.CPU,
            PrecisionKind.FP32,
            False,
            IMAGENET_DEFAULT_MEAN,
            10,
            EngineErrorCode.UNSUPPORTED_DEVICE,
        ),
        (
            "pytorch",
            DeviceKind.CUDA,
            PrecisionKind.FP16,
            False,
            IMAGENET_DEFAULT_MEAN,
            10,
            EngineErrorCode.UNSUPPORTED_PRECISION,
        ),
        (
            "pytorch",
            DeviceKind.CUDA,
            PrecisionKind.FP32,
            True,
            IMAGENET_DEFAULT_MEAN,
            10,
            EngineErrorCode.PRECISION_NOT_VALIDATED,
        ),
        (
            "pytorch",
            DeviceKind.CUDA,
            PrecisionKind.FP32,
            False,
            (0.5, 0.5, 0.5),
            10,
            EngineErrorCode.INVALID_INPUT,
        ),
        (
            "pytorch",
            DeviceKind.CUDA,
            PrecisionKind.FP32,
            False,
            IMAGENET_DEFAULT_MEAN,
            3,
            EngineErrorCode.INVALID_INPUT,
        ),
    ):
        with pytest.raises(EngineError) as exc:
            enforce_native_exec_eligibility(
                spec_backend=backend,
                device=dev,
                precision=prec,
                allow_tf32=tf32,
                normalize_input=True,
                spec_input_mean=mean,
                spec_input_std=IMAGENET_DEFAULT_STD,
                spec_output_classes=classes,
                native_exec=comb,
                execution_mode=ExecutionMode.STANDARD,
            )
        assert exc.value.code is expected_code

    # Input validation: reject pre-normalized FP32 under PREPROCESS_ONLY
    spec = _make_spec(h=32, w=32, classes=10)
    u8_ok = TensorPayload(
        "input",
        (2, 32, 32, 3),
        TensorDType.UINT8,
        np.zeros((2, 32, 32, 3), dtype=np.uint8).tobytes(),
    )
    f32_ok = TensorPayload(
        "input",
        (2, 3, 32, 32),
        TensorDType.FLOAT32,
        np.zeros((2, 3, 32, 32), dtype=np.float32).tobytes(),
    )
    validate_input_payload(spec, u8_ok, native_exec=pre)
    with pytest.raises(EngineError) as e_dt:
        validate_input_payload(spec, f32_ok, native_exec=pre)
    assert e_dt.value.code is EngineErrorCode.UNSUPPORTED_DTYPE
    with pytest.raises(EngineError) as e_sh:
        validate_input_payload(
            spec,
            TensorPayload(
                "input",
                (2, 16, 16, 3),
                TensorDType.UINT8,
                np.zeros((2, 16, 16, 3), dtype=np.uint8).tobytes(),
            ),
            native_exec=pre,
        )
    assert e_sh.value.code is EngineErrorCode.INVALID_SHAPE

    # Batch compatibility keys never merge incompatible native modes or Top-K values
    r_std = InferenceRequest("r1", spec.identity, f32_ok)
    r_pre = InferenceRequest("r2", spec.identity, u8_ok, native_exec=pre)
    r_post5 = InferenceRequest("r3", spec.identity, f32_ok, native_exec=post)
    r_post1 = InferenceRequest("r4", spec.identity, f32_ok, native_exec=post1)
    r_comb = InferenceRequest("r5", spec.identity, u8_ok, native_exec=comb)
    keys = [
        BatchCompatibilityKey.from_spec_and_request(spec, r)
        for r in (r_std, r_pre, r_post5, r_post1, r_comb)
    ]
    assert len(set(keys)) == 5


@pytest.mark.unit
def test_pytorch_backend_missing_extension_and_nonfinite_rejection_cpu() -> None:
    """Confirm no silent fallback when native extension is missing on CPU test path."""
    from engine.backends.pytorch import PyTorchBackend

    spec = _make_spec(device=DeviceKind.CPU, normalize_input=False)
    be = PyTorchBackend()
    be.load(spec)
    try:
        t_in = TensorPayload(
            "input",
            (1, 3, 32, 32),
            TensorDType.FLOAT32,
            np.zeros((1, 3, 32, 32), dtype=np.float32).tobytes(),
        )
        with pytest.raises(EngineError) as exc:
            be.infer_with_native(t_in, 0, native_exec=_make_post_cfg(5))
        assert exc.value.code is EngineErrorCode.UNSUPPORTED_DEVICE
    finally:
        be.unload()

    with patch("engine.native.preprocess.load_native_module", return_value=None):
        from engine.native.preprocess import PreprocessWorkspace

        with pytest.raises(EngineError) as e_missing:
            PreprocessWorkspace(16)
        assert e_missing.value.code is EngineErrorCode.UNSUPPORTED_BACKEND


@_REQUIRES_CUDA_NATIVE
def test_worker_all_four_native_modes_parity_and_transfer_reduction() -> None:
    """Verify STANDARD, PREPROCESS_ONLY, POSTPROCESS_ONLY, and COMBINED via real worker IPC."""
    spec = _make_spec(arch="tiny_conv", classes=10, h=32, w=32, normalize_input=True)
    rng = np.random.default_rng(1141)
    u8 = rng.integers(0, 256, size=(4, 32, 32, 3), dtype=np.uint8)
    # Unnormalized [0, 1] NCHW FP32 input (model normalizes once via spec.normalize_input=True).
    f32_nchw = np.ascontiguousarray(u8.astype(np.float32).transpose(0, 3, 1, 2) / 255.0)

    p_f32 = TensorPayload("input", f32_nchw.shape, TensorDType.FLOAT32, f32_nchw.tobytes())
    p_u8 = TensorPayload("input", u8.shape, TensorDType.UINT8, u8.tobytes())

    rt = RuntimeManager()
    rt.start()
    try:
        rt.load_model(spec)
        r_std = rt.infer(InferenceRequest("std-1", spec.identity, p_f32))
        r_pre1 = rt.infer(
            InferenceRequest("pre-1", spec.identity, p_u8, native_exec=_make_pre_cfg())
        )
        r_pre2 = rt.infer(
            InferenceRequest("pre-2", spec.identity, p_u8, native_exec=_make_pre_cfg())
        )
        r_post1 = rt.infer(
            InferenceRequest("post-1", spec.identity, p_f32, native_exec=_make_post_cfg(5))
        )
        r_comb = rt.infer(
            InferenceRequest("comb-1", spec.identity, p_u8, native_exec=_make_combined_cfg(5))
        )

        # Parity checks
        lg_std = np.frombuffer(r_std.output.data, dtype=np.float32).reshape(4, 10)
        lg_pre = np.frombuffer(r_pre1.output.data, dtype=np.float32).reshape(4, 10)
        np.testing.assert_allclose(lg_pre, lg_std, atol=1e-5, rtol=1e-4)

        # Reference FP64 softmax + deterministic Top-5
        x64 = lg_std.astype(np.float64)
        x64 -= x64.max(axis=-1, keepdims=True)
        e = np.exp(x64)
        ref_probs = (e / e.sum(axis=-1, keepdims=True)).astype(np.float32)
        ref_idx = np.argsort(-lg_std, axis=-1, kind="stable")[:, :5]
        ref_topk_p = np.take_along_axis(ref_probs, ref_idx, axis=-1)

        for r in (r_post1, r_comb):
            assert r.classification_output is not None
            got_p = np.frombuffer(
                r.classification_output.probabilities_data, dtype=np.float32
            ).reshape(4, 5)
            got_i = np.frombuffer(r.classification_output.indices_data, dtype=np.int64).reshape(
                4, 5
            )
            np.testing.assert_array_equal(got_i, ref_idx)
            np.testing.assert_allclose(got_p, ref_topk_p, atol=1e-5, rtol=1e-4)

        # Transfer size reductions & workspace reuse
        assert r_comb.timing.input_bytes * 4 == r_std.timing.input_bytes
        assert r_comb.timing.output_bytes == 4 * 5 * 12
        assert r_std.timing.output_bytes == 4 * 10 * 4
        assert r_pre1.timing.workspace_reused is False
        assert r_pre2.timing.workspace_reused is True
        assert r_comb.timing.workspace_reused is True

        # Unload cleans up workspaces cleanly and reload recovers
        rt.unload_model(spec.identity)
        rt.load_model(spec)
        r_after = rt.infer(
            InferenceRequest("after-reload", spec.identity, p_u8, native_exec=_make_combined_cfg(5))
        )
        assert r_after.classification_output is not None

        # Crash & restart recovery
        rt.restart_worker()
        rt.load_model(spec)
        r_crash = rt.infer(
            InferenceRequest(
                "after-restart", spec.identity, p_u8, native_exec=_make_combined_cfg(5)
            )
        )
        assert r_crash.classification_output is not None
    finally:
        rt.shutdown()


@_REQUIRES_CUDA_NATIVE
async def test_mixed_dynamic_batching_and_compact_splitting_gpu() -> None:
    """Verify mixed STANDARD/PRE/POST/COMBINED requests never merge and split accurately."""
    spec = _make_spec(arch="tiny_conv", classes=10, h=32, w=32, normalize_input=True)
    rng = np.random.default_rng(1142)
    u8_a = rng.integers(0, 256, size=(1, 32, 32, 3), dtype=np.uint8)
    u8_b = rng.integers(0, 256, size=(1, 32, 32, 3), dtype=np.uint8)
    f32_a = np.ascontiguousarray(u8_a.astype(np.float32).transpose(0, 3, 1, 2) / 255.0)

    rt = RuntimeManager(
        batching_config=BatchingConfig(
            enabled=True,
            max_batch_size=8,
            preferred_batch_sizes=(2, 4, 8),
            max_queue_delay_ms=10.0,
            max_in_flight_batches=2,
        )
    )
    rt.start()
    try:
        rt.load_model(spec)
        reqs = [
            InferenceRequest(
                "mix-std",
                spec.identity,
                TensorPayload("input", f32_a.shape, TensorDType.FLOAT32, f32_a.tobytes()),
            ),
            InferenceRequest(
                "mix-c1",
                spec.identity,
                TensorPayload("input", u8_a.shape, TensorDType.UINT8, u8_a.tobytes()),
                native_exec=_make_combined_cfg(5),
            ),
            InferenceRequest(
                "mix-c2",
                spec.identity,
                TensorPayload("input", u8_b.shape, TensorDType.UINT8, u8_b.tobytes()),
                native_exec=_make_combined_cfg(5),
            ),
            InferenceRequest(
                "mix-k1",
                spec.identity,
                TensorPayload("input", u8_a.shape, TensorDType.UINT8, u8_a.tobytes()),
                native_exec=_make_combined_cfg(1),
            ),
        ]
        res_std, res_c1, res_c2, res_k1 = await asyncio.gather(*(rt.async_infer(r) for r in reqs))
        assert res_std.classification_output is None and res_std.output.shape == (1, 10)
        assert res_c1.classification_output is not None and res_c1.classification_output.k == 5
        assert res_c2.classification_output is not None and res_c2.classification_output.k == 5
        assert res_k1.classification_output is not None and res_k1.classification_output.k == 1
        assert res_c1.batch_id == res_c2.batch_id
        assert res_c1.batch_id != res_std.batch_id
        assert res_c1.batch_id != res_k1.batch_id
        assert res_c1.batch_size == 2
        assert res_k1.batch_size == 1
    finally:
        rt.shutdown()


@_REQUIRES_CUDA_NATIVE
def test_backend_nonfinite_unselected_logit_and_oom_recovery_gpu() -> None:
    """Confirm fail-closed rejection of unselected -Inf logit & clean simulated CUDA OOM."""
    import torch
    from engine.backends.pytorch import PyTorchBackend

    spec = _make_spec(arch="tiny_conv", classes=10, h=32, w=32, normalize_input=True)
    be = PyTorchBackend()
    be.load(spec)
    try:
        u8 = np.zeros((2, 32, 32, 3), dtype=np.uint8)
        payload = TensorPayload("input", u8.shape, TensorDType.UINT8, u8.tobytes())

        # Unselected -Inf logit inside full row MUST fail closed!
        orig_model = be._model

        class _NegInfModel(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                out = torch.zeros((x.shape[0], 10), dtype=torch.float32, device=x.device)
                out[:, 0] = 5.0
                out[1, 9] = float("-inf")
                return out

        be._model = _NegInfModel()
        with pytest.raises(EngineError) as exc_nf:
            be.infer_with_native(payload, 0, native_exec=_make_combined_cfg(3))
        assert exc_nf.value.code is EngineErrorCode.BACKEND_ERROR

        # Simulated CUDA OOM releases cleanly and subsequent valid inference succeeds
        class _OomModel(torch.nn.Module):
            def forward(self, _x: torch.Tensor) -> torch.Tensor:
                raise torch.OutOfMemoryError("simulated CUDA OOM")

        be._model = _OomModel()
        with pytest.raises(EngineError) as exc_oom:
            be.infer_with_native(payload, 0, native_exec=_make_combined_cfg(3))
        assert exc_oom.value.code is EngineErrorCode.OUT_OF_MEMORY

        be._model = orig_model
        out_ok, tm_ok, co_ok = be.infer_with_native(payload, 0, native_exec=_make_combined_cfg(3))
        # First successful postprocess allocates post_ws (rejected calls did not).
        assert out_ok.shape == (2, 3) and co_ok is not None and tm_ok.workspace_reused is False
        out_ok2, tm_ok2, co_ok2 = be.infer_with_native(
            payload, 0, native_exec=_make_combined_cfg(3)
        )
        assert out_ok2.shape == (2, 3) and co_ok2 is not None and tm_ok2.workspace_reused is True
    finally:
        be.unload()
