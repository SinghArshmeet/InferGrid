"""Phase 11.7.1 deterministic regression tests for final pre-merge review fixes.

Covers:
  1. Full-precision compact normalization signature (<= 128 chars incl. TRT),
     extract_normalization_config(), hot-path SQL model_metadata propagation,
     and RuntimeManager / DynamicBatchScheduler signature enforcement.
  2. Component-wise persistent GPU VRAM accounting: sequential PREPROCESS_ONLY
     + POSTPROCESS_ONLY retention, zero double-subtraction after fresh CUDA
     device_free_bytes snapshots, pre-dispatch rollback with concurrent owners,
     and direct infer() admission enforcement.
  3. Fail-closed native preprocessing eligibility (disabled/missing metadata,
     wrong-length/non-finite/non-positive std, custom vs mismatched constants).
  4. Public PreprocessWorkspace API does not expose copy_output_to_device_ptr().
"""

from __future__ import annotations

import math
from uuid import uuid4

import pytest

np = pytest.importorskip("numpy")

from backend.database.repositories.inference_hot_path import (  # noqa: E402
    build_validation_snapshot_from_entries,
    materialize_descriptor_from_context_row,
)
from backend.services.metadata_cache import (  # noqa: E402
    ImmutableArtifactDescriptor,
    ImmutableMetadataCache,
)
from engine.batching.contracts import BatchCompatibilityKey, BatchingConfig  # noqa: E402
from engine.batching.scheduler import DynamicBatchScheduler  # noqa: E402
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
    estimate_native_workspace_components,
)
from engine.contracts.requests import InferenceRequest, TensorPayload  # noqa: E402
from engine.memory.contracts import GpuMemorySnapshot, MemoryManagementConfig  # noqa: E402
from engine.native.preprocess import PreprocessWorkspace  # noqa: E402
from engine.runtime.exceptions import EngineError, EngineErrorCode  # noqa: E402
from engine.runtime.manager import RuntimeManager  # noqa: E402
from engine.runtime.precision import (  # noqa: E402
    ArtifactBatchValidationSnapshot,
    enforce_native_exec_eligibility,
    extract_normalization_config,
    format_execution_config_signature,
)
from engine.telemetry.timing import now_ns  # noqa: E402
from engine.workers.protocol import (  # noqa: E402
    IPCCommand,
    IPCMessage,
    gpu_memory_snapshot_to_dict,
)


def _make_spec(
    *,
    backend: BackendType = BackendType.PYTORCH,
    normalize_input: bool = True,
    input_mean: tuple[float, ...] = IMAGENET_DEFAULT_MEAN,
    input_std: tuple[float, ...] = IMAGENET_DEFAULT_STD,
    num_classes: int = 1000,
    max_batch: int = 32,
    artifact_sha: str | None = None,
    snapshot: ArtifactBatchValidationSnapshot | None = None,
) -> ModelSpec:
    return ModelSpec(
        identity=ModelIdentity("p1171_model", "1.0.0"),
        architecture="resnet18",
        input_spec=TensorSpec("input", (-1, 3, 224, 224), TensorDType.FLOAT32),
        output_spec=TensorSpec("logits", (-1, num_classes), TensorDType.FLOAT32),
        min_batch_size=1,
        max_batch_size=max_batch,
        normalize_input=normalize_input,
        input_mean=input_mean if normalize_input else (),
        input_std=input_std if normalize_input else (),
        backend_config=BackendConfig(
            backend=backend,
            device=DeviceKind.CUDA,
            precision=PrecisionPolicy(PrecisionKind.FP32, allow_tf32=False),
            artifact_sha256=artifact_sha,
            trt_profile_id="dynamic_1_32" if backend is BackendType.TENSORRT else None,
        ),
        validation_snapshot=snapshot,
    )


@pytest.mark.unit
def test_normalization_signature_precision_length_and_hot_path() -> None:
    assert extract_normalization_config(None) == (False, (), ())
    assert extract_normalization_config({"normalize_input": False}) == (False, (), ())
    assert extract_normalization_config(
        {
            "normalize_input": True,
            "input_mean": [0.5, 0.5, 0.5],
            "input_std": [0.25, 0.25, 0.25],
        }
    ) == (True, (0.5, 0.5, 0.5), (0.25, 0.25, 0.25))

    # Full IEEE-754 precision distinguishes values that .6g would collapse!
    s_a = format_execution_config_signature(
        input_signature="(-1,3,224,224):float32",
        backend="pytorch",
        device_type="cuda",
        normalize_input=True,
        input_mean=(0.48500001, 0.456, 0.406),
        input_std=IMAGENET_DEFAULT_STD,
    )
    s_b = format_execution_config_signature(
        input_signature="(-1,3,224,224):float32",
        backend="pytorch",
        device_type="cuda",
        normalize_input=True,
        input_mean=(0.48500002, 0.456, 0.406),
        input_std=IMAGENET_DEFAULT_STD,
    )
    assert s_a != s_b
    assert len(s_a) <= 128

    # Worst-case TensorRT + ORT CUDA normalized signatures fit VARCHAR(128).
    trt_sig = format_execution_config_signature(
        input_signature="(-1,3,224,224):float32",
        backend="tensorrt",
        device_type="cuda",
        allow_tf32=False,
        trt_engine_sha256="a" * 64,
        trt_profile_id="p" * 32,
        trt_builder_opt_level=3,
        trt_fp16_io=False,
        normalize_input=True,
        input_mean=IMAGENET_DEFAULT_MEAN,
        input_std=IMAGENET_DEFAULT_STD,
    )
    assert len(trt_sig) <= 128
    with pytest.raises(ValueError, match="exceeds database limit"):
        format_execution_config_signature(
            input_signature="(-1,3,224,224):float32",
            backend="tensorrt",
            device_type="cuda",
            trt_engine_sha256="a" * 64,
            trt_profile_id="p" * 80,
            normalize_input=True,
            input_mean=IMAGENET_DEFAULT_MEAN,
            input_std=IMAGENET_DEFAULT_STD,
        )

    ort_sig = format_execution_config_signature(
        input_signature="(-1,3,224,224):float32",
        backend="onnxruntime",
        device_type="cuda",
        allow_tf32=False,
        onnx_graph_opt_level="all",
        onnx_enable_io_binding=True,
        onnx_cudnn_conv_algo_search="DEFAULT",
        normalize_input=True,
        input_mean=IMAGENET_DEFAULT_MEAN,
        input_std=IMAGENET_DEFAULT_STD,
    )
    assert len(ort_sig) <= 128

    # Hot-path descriptor materialization caches immutable model_metadata safely.
    mid, vid, aid = uuid4(), uuid4(), uuid4()
    sha = "b" * 64
    meta = {
        "normalize_input": True,
        "input_mean": list(IMAGENET_DEFAULT_MEAN),
        "input_std": list(IMAGENET_DEFAULT_STD),
    }
    cache = ImmutableMetadataCache()
    expected_norm_sig = format_execution_config_signature(
        input_signature="(-1,3,224,224):float32",
        backend="pytorch",
        device_type="cuda",
        normalize_input=True,
        input_mean=IMAGENET_DEFAULT_MEAN,
        input_std=IMAGENET_DEFAULT_STD,
    )
    row = {
        "model_id": mid,
        "dep_id": uuid4(),
        "model_version_id": vid,
        "artifact_id": aid,
        "sha256_digest": sha,
        "version": "1.0.0",
        "framework": "pytorch",
        "input_schema": {"name": "input", "shape": [-1, 3, 224, 224], "dtype": "float32"},
        "output_schema": {"name": "logits", "shape": [-1, 1000], "dtype": "float32"},
        "artifact_format": "pytorch_state_dict",
        "size_bytes": 100,
        "model_metadata": meta,
        "normalized_name": "p1171_model",
        "backend": "pytorch",
        "backend_version": "2.15.0+cu132",
        "device_type": "cuda",
        "device_identity": "cuda:0",
        "precision": "fp32",
        "validation_policy_version": "combined_v1",
        "deployment_config": {},
        "validation_entries": [
            f"1|validated_pass|{expected_norm_sig}",
            "2|validated_pass|(-1,3,224,224):float32",  # legacy unnormalized must NOT match!
        ],
    }
    desc = materialize_descriptor_from_context_row(row, model_id=mid, metadata_cache=cache)
    assert isinstance(desc, ImmutableArtifactDescriptor)
    assert desc.model_metadata == meta
    sig_hot, snap_hot = build_validation_snapshot_from_entries(data=row, descriptor=desc)
    assert "|norm=" in sig_hot
    assert snap_hot.passed_batch_sizes == frozenset({1})  # legacy BS=2 rejected!

    # Scheduler and RuntimeManager direct path both reject legacy unnormalized snapshots.
    legacy_snap = ArtifactBatchValidationSnapshot(
        model_id="p1171_model",
        model_version="1.0.0",
        artifact_id=str(aid),
        artifact_sha256=sha,
        backend="pytorch",
        backend_version="2.15.0+cu132",
        device_type="cuda",
        device_hardware_identity="cuda:0",
        precision="fp32",
        input_signature="(-1,3,224,224):float32",
        policy_version="combined_v1",
        passed_batch_sizes=frozenset({1}),
    )
    spec = _make_spec(artifact_sha=sha, snapshot=legacy_snap)
    req = InferenceRequest(
        "req-norm-check",
        spec.identity,
        TensorPayload("input", (1, 3, 224, 224), TensorDType.FLOAT32, b"\x00" * 602112),
    )
    rt = RuntimeManager()
    with rt._lock:
        rt._loaded_specs[spec.identity.key] = spec
    with pytest.raises(EngineError) as exc_direct:
        rt._prepare_infer(req)
    assert exc_direct.value.code is EngineErrorCode.PRECISION_NOT_VALIDATED

    async def _noop(*_a: object, **_kw: object) -> object:
        raise AssertionError("should not dispatch")

    sched = DynamicBatchScheduler(BatchingConfig(enabled=True), _noop)  # type: ignore[arg-type]
    ck = BatchCompatibilityKey.from_spec_and_request(spec, req)
    with pytest.raises(EngineError) as exc_sched:
        sched._check_prefix_eligibility(
            compat_key=ck,
            spec=spec,
            snapshots=(legacy_snap,),
            total_samples=1,
            total_input_bytes=602112,
        )
    assert exc_sched.value.code is EngineErrorCode.PRECISION_NOT_VALIDATED


@pytest.mark.unit
def test_persistent_vram_sequential_components_no_double_sub_and_rollback() -> None:
    pre_cfg = NativeExecutionConfig(
        mode=NativeAccelerationMode.PREPROCESS_ONLY,
        input_layout=InputLayout.NHWC_UINT8_RGB,
        preprocessing_id=DEFAULT_PREPROCESSING_ID,
        input_mean=IMAGENET_DEFAULT_MEAN,
        input_std=IMAGENET_DEFAULT_STD,
        output_mode=OutputMode.FULL_LOGITS,
    )
    post_cfg = NativeExecutionConfig(
        mode=NativeAccelerationMode.POSTPROCESS_ONLY,
        input_layout=InputLayout.NCHW_FLOAT,
        output_mode=OutputMode.TOPK_PROBS_INDICES,
        top_k=5,
    )
    spec = _make_spec(num_classes=1000, max_batch=32)
    pre_b, _, _ = estimate_native_workspace_components(
        native_exec=pre_cfg,
        batch_size=1,
        alloc_batch_size=32,
        input_chw=(3, 224, 224),
        num_classes=1000,
    )
    _, _, post_b = estimate_native_workspace_components(
        native_exec=post_cfg,
        batch_size=1,
        alloc_batch_size=32,
        input_chw=(3, 224, 224),
        num_classes=1000,
    )
    assert pre_b + post_b == 43_614_208

    req_pre = InferenceRequest(
        "r-pre",
        spec.identity,
        TensorPayload("input", (1, 224, 224, 3), TensorDType.UINT8, b"\x00" * 150528),
        native_exec=pre_cfg,
    )
    req_post = InferenceRequest(
        "r-post",
        spec.identity,
        TensorPayload("input", (1, 3, 224, 224), TensorDType.FLOAT32, b"\x00" * 602112),
        native_exec=post_cfg,
    )
    ck_pre = BatchCompatibilityKey.from_spec_and_request(spec, req_pre)
    ck_post = BatchCompatibilityKey.from_spec_and_request(spec, req_post)

    # Sequential PREPROCESS_ONLY then POSTPROCESS_ONLY MUST retain BOTH allocations!
    rt = RuntimeManager(memory_config=MemoryManagementConfig(enabled=True, gpu_headroom_bytes=0))
    now = now_ns()
    base_snap = GpuMemorySnapshot(
        monotonic_ns=now,
        device_index=0,
        device_name="fake-gpu",
        device_total_bytes=1024 * 1024 * 1024,
        device_free_bytes=120 * 1024 * 1024,
        allocator_allocated_bytes=0,
        allocator_reserved_bytes=0,
        worker_generation=1,
    )
    snap_dict = gpu_memory_snapshot_to_dict(base_snap)

    class _FakeClient:
        def call_sync(self, cmd: IPCCommand, *_a: object, **_kw: object) -> IPCMessage:
            assert cmd is IPCCommand.GET_GPU_MEMORY_SNAPSHOT
            return IPCMessage(header={"ok": True, "payload": {"snapshot": snap_dict}})

    rt._supervisor._generation = 1  # type: ignore[attr-defined]
    rt._supervisor._client = _FakeClient()  # type: ignore[attr-defined]
    rt._supervisor.is_alive = lambda: True  # type: ignore[method-assign]
    with rt._lock:
        rt._cached_gpu_snapshot = base_snap

    ok_pre, _ = rt._reserve_batch_memory(ck_pre, spec, 1, 150528, "pre-1")
    assert ok_pre
    assert rt.persistent_native_workspace_bytes == pre_b
    assert rt.unreflected_native_workspace_bytes == pre_b
    rt._finalize_request_id("batch-pre-1")

    ok_post, _ = rt._reserve_batch_memory(ck_post, spec, 1, 602112, "post-1")
    assert ok_post
    assert rt.persistent_native_workspace_bytes == pre_b + post_b
    assert rt.unreflected_native_workspace_bytes == pre_b + post_b
    rt._finalize_request_id("batch-post-1")

    # Concurrent pre-dispatch rollback preserves the surviving owner's reservation!
    rt_rb = RuntimeManager(
        memory_config=MemoryManagementConfig(enabled=True, synthetic_budget_bytes=200 * 1024 * 1024)
    )
    ok_a, _ = rt_rb._reserve_batch_memory(ck_pre, spec, 1, 150528, "a")
    ok_b, _ = rt_rb._reserve_batch_memory(ck_pre, spec, 1, 150528, "b")
    assert ok_a and ok_b
    rt_rb._release_workspace("batch-a")
    assert rt_rb.persistent_native_workspace_bytes == pre_b  # still owned by b!
    rt_rb._release_workspace("batch-b")
    assert rt_rb.persistent_native_workspace_bytes == 0  # cleanly rolled back!

    # Fresh snapshot reflecting committed pre+post clears unreflected bytes
    # (zero double subtraction!).
    rt.get_gpu_memory_snapshot(refresh=True)
    assert rt.persistent_native_workspace_bytes == pre_b + post_b
    assert rt.unreflected_native_workspace_bytes == 0

    # With device_free_bytes = 50 MiB (after native 41.6 MiB already subtracted by CUDA),
    # a 30 MiB transient batch MUST still fit (would fail if 41.6 MiB were double-subtracted!).
    with rt._lock:
        rt._cached_gpu_snapshot = GpuMemorySnapshot(
            monotonic_ns=now_ns(),
            device_index=0,
            device_name="fake-gpu",
            device_total_bytes=1024 * 1024 * 1024,
            device_free_bytes=50 * 1024 * 1024,
            allocator_allocated_bytes=0,
            allocator_reserved_bytes=0,
            worker_generation=1,
        )
    ok_after, reason_after = rt._check_batch_memory_budget(ck_pre, spec, 1, 150528)
    assert ok_after, reason_after

    # Direct infer() admission enforces tight synthetic budget and rolls back accepted->rejected.
    rt_dir = RuntimeManager(
        memory_config=MemoryManagementConfig(enabled=True, synthetic_budget_bytes=16 * 1024 * 1024)
    )
    with rt_dir._lock:
        rt_dir._loaded_specs[spec.identity.key] = spec
    before = rt_dir._counters.snapshot(loaded_models=1)
    with pytest.raises(EngineError) as exc_dir:
        rt_dir._prepare_infer(req_pre)
    assert exc_dir.value.code is EngineErrorCode.OUT_OF_MEMORY
    after = rt_dir._counters.snapshot(loaded_models=1)
    assert after.accepted == before.accepted
    assert after.rejected == before.rejected + 1
    assert rt_dir.persistent_native_workspace_bytes == 0


@pytest.mark.unit
def test_native_preprocess_eligibility_rejects_disabled_invalid_and_mismatched() -> None:
    custom_mean = (0.5, 0.5, 0.5)
    custom_std = (0.25, 0.25, 0.25)
    pre_default = NativeExecutionConfig(
        mode=NativeAccelerationMode.PREPROCESS_ONLY,
        input_layout=InputLayout.NHWC_UINT8_RGB,
        preprocessing_id=DEFAULT_PREPROCESSING_ID,
        input_mean=IMAGENET_DEFAULT_MEAN,
        input_std=IMAGENET_DEFAULT_STD,
        output_mode=OutputMode.FULL_LOGITS,
    )
    pre_custom = NativeExecutionConfig(
        mode=NativeAccelerationMode.PREPROCESS_ONLY,
        input_layout=InputLayout.NHWC_UINT8_RGB,
        preprocessing_id=DEFAULT_PREPROCESSING_ID,
        input_mean=custom_mean,
        input_std=custom_std,
        output_mode=OutputMode.FULL_LOGITS,
    )

    # Disabled / missing normalization metadata MUST fail closed!
    for norm_flag, mean, std in (
        (False, (), ()),
        (False, IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
        (True, (), ()),
        (True, (0.5, 0.5), custom_std),
        (True, (math.nan, 0.5, 0.5), custom_std),
        (True, custom_mean, (0.0, 0.25, 0.25)),
        (True, custom_mean, (-0.1, 0.25, 0.25)),
        (True, custom_mean, custom_std),  # mismatches pre_default
    ):
        with pytest.raises(EngineError) as exc:
            enforce_native_exec_eligibility(
                spec_backend="pytorch",
                device=DeviceKind.CUDA,
                precision=PrecisionKind.FP32,
                allow_tf32=False,
                normalize_input=norm_flag,
                spec_input_mean=mean,
                spec_input_std=std,
                spec_output_classes=1000,
                native_exec=pre_default,
                execution_mode=ExecutionMode.STANDARD,
            )
        assert exc.value.code is EngineErrorCode.INVALID_INPUT

    # Exact matching custom normalization constants are accepted cleanly.
    enforce_native_exec_eligibility(
        spec_backend="pytorch",
        device=DeviceKind.CUDA,
        precision=PrecisionKind.FP32,
        allow_tf32=False,
        normalize_input=True,
        spec_input_mean=custom_mean,
        spec_input_std=custom_std,
        spec_output_classes=1000,
        native_exec=pre_custom,
        execution_mode=ExecutionMode.STANDARD,
    )

    # Raw GPU pointer escape hatch MUST NOT be publicly exposed.
    assert not hasattr(PreprocessWorkspace, "copy_output_to_device_ptr")
    assert hasattr(PreprocessWorkspace, "copy_output_to_torch_tensor")
    assert hasattr(PreprocessWorkspace, "run_fused_to_torch_tensor")
