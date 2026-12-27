"""Unit tests for engine contracts, lifecycle, precision, validation, and IPC framing."""

from __future__ import annotations

import math
import multiprocessing as mp
import struct
import threading
from unittest.mock import patch

import pytest
from engine.backends.factory import create_backend, supported_backends
from engine.contracts import (
    BackendConfig,
    BackendType,
    DeviceKind,
    ExecutionMode,
    InferenceBackend,
    ModelIdentity,
    ModelLifecycleState,
    ModelSpec,
    PrecisionKind,
    PrecisionPolicy,
    TensorDType,
    TensorPayload,
    TensorSpec,
)
from engine.runtime import (
    ALLOWED_TRANSITIONS,
    EngineError,
    EngineErrorCode,
    ModelLifecycleController,
    enforce_precision_eligibility,
)
from engine.runtime.validation import validate_input_payload, validate_output_payload
from engine.telemetry import RuntimeCounters, elapsed_ms, now_ns
from engine.workers.client import WorkerClient
from engine.workers.protocol import (
    IPCCommand,
    decode_frame,
    encode_frame,
    model_spec_from_dict,
    model_spec_to_dict,
    send_ipc_message,
)


def _tiny_spec(
    *,
    model_id: str = "tiny",
    version: str = "1",
    device: DeviceKind = DeviceKind.CPU,
    precision: PrecisionKind = PrecisionKind.FP32,
    execution_mode: ExecutionMode = ExecutionMode.STANDARD,
    max_input_bytes: int = 1024 * 1024,
) -> ModelSpec:
    return ModelSpec(
        identity=ModelIdentity(model_id=model_id, version=version),
        architecture="tiny_conv",
        input_spec=TensorSpec(name="input", shape=(-1, 3, 8, 8), dtype=TensorDType.FLOAT32),
        output_spec=TensorSpec(name="logits", shape=(-1, 10), dtype=TensorDType.FLOAT32),
        min_batch_size=1,
        max_batch_size=8,
        max_input_bytes=max_input_bytes,
        backend_config=BackendConfig(
            backend=BackendType.PYTORCH,
            device=device,
            precision=PrecisionPolicy(requested=precision, execution_mode=execution_mode),
            warmup_iterations=1,
            use_pretrained=False,
        ),
    )


def _make_payload(shape: tuple[int, ...], value: float = 0.5) -> TensorPayload:
    count = math.prod(shape)
    data = struct.pack(f"<{count}f", *([value] * count))
    return TensorPayload(name="input", shape=shape, dtype=TensorDType.FLOAT32, data=data)


@pytest.mark.unit
def test_backend_factory_and_abc_compliance() -> None:
    assert BackendType.PYTORCH in supported_backends()
    backend = create_backend(BackendType.PYTORCH)
    assert isinstance(backend, InferenceBackend)
    assert backend.name == "pytorch"
    assert backend.is_loaded is False
    # Calling unload on an unloaded backend must be safe/idempotent.
    backend.unload()
    assert backend.health_check() is False

    # ONNX Runtime backend is registered and ABC-compliant as of Phase 9.
    assert BackendType.ONNXRUNTIME in supported_backends()
    ort_backend = create_backend(BackendType.ONNXRUNTIME)
    assert isinstance(ort_backend, InferenceBackend)
    assert ort_backend.name == "onnxruntime"
    assert ort_backend.is_loaded is False
    ort_backend.unload()
    assert ort_backend.health_check() is False

    # Native TensorRT backend is registered and ABC-compliant as of Phase 10.
    assert BackendType.TENSORRT in supported_backends()
    trt_backend = create_backend(BackendType.TENSORRT)
    assert isinstance(trt_backend, InferenceBackend)
    assert trt_backend.name == "tensorrt"
    assert trt_backend.is_loaded is False
    trt_backend.unload()
    assert trt_backend.health_check() is False


@pytest.mark.unit
def test_contract_validation_and_codecs() -> None:
    spec = _tiny_spec()
    encoded = model_spec_to_dict(spec)
    decoded = model_spec_from_dict(encoded)
    assert decoded == spec

    with pytest.raises(ValueError, match="model_id"):
        ModelIdentity(model_id="  ", version="1")
    with pytest.raises(ValueError, match="invalid tensor dimension"):
        TensorSpec(name="x", shape=(0, 3), dtype=TensorDType.FLOAT32)
    with pytest.raises(ValueError, match="byte length mismatch"):
        TensorPayload(name="x", shape=(1, 2), dtype=TensorDType.FLOAT32, data=b"1234")


@pytest.mark.unit
def test_lifecycle_valid_and_invalid_transitions() -> None:
    ctrl = ModelLifecycleController("tiny:1")
    assert ctrl.state is ModelLifecycleState.UNLOADED

    ctrl.transition(ModelLifecycleState.LOADING)
    ctrl.transition(ModelLifecycleState.WARMING)
    ctrl.transition(ModelLifecycleState.READY)
    ctrl.transition(ModelLifecycleState.DRAINING)
    ctrl.transition(ModelLifecycleState.UNLOADED)
    assert ctrl.state is ModelLifecycleState.UNLOADED

    # Invalid jump UNLOADED -> READY
    with pytest.raises(EngineError) as exc:
        ctrl.transition(ModelLifecycleState.READY)
    assert exc.value.code is EngineErrorCode.INVALID_STATE_TRANSITION

    # Failed -> explicit recovery reload
    ctrl.transition(ModelLifecycleState.LOADING)
    ctrl.transition(ModelLifecycleState.FAILED, error="warmup crash")
    assert ctrl.last_error == "warmup crash"
    ctrl.transition(ModelLifecycleState.LOADING)
    assert ctrl.last_error is None
    assert ModelLifecycleState.READY not in ALLOWED_TRANSITIONS[ModelLifecycleState.FAILED]


@pytest.mark.unit
def test_precision_eligibility_preserves_phase25_findings() -> None:
    # CPU FP16 always rejected
    with pytest.raises(EngineError) as exc_cpu:
        enforce_precision_eligibility(
            architecture="resnet18",
            device=DeviceKind.CPU,
            precision=PrecisionKind.FP16,
            batch_size=1,
            execution_mode=ExecutionMode.STANDARD,
        )
    assert exc_cpu.value.code is EngineErrorCode.UNSUPPORTED_PRECISION

    # ResNet-50 CUDA FP16 bs=16 passes combined_v1
    rec_16 = enforce_precision_eligibility(
        architecture="resnet50",
        device=DeviceKind.CUDA,
        precision=PrecisionKind.FP16,
        batch_size=16,
        execution_mode=ExecutionMode.STANDARD,
    )
    assert rec_16 is not None

    # ResNet-50 CUDA FP16 bs=32 FAILED combined_v1 -> rejected in STANDARD mode!
    with pytest.raises(EngineError) as exc_fail:
        enforce_precision_eligibility(
            architecture="resnet50",
            device=DeviceKind.CUDA,
            precision=PrecisionKind.FP16,
            batch_size=32,
            execution_mode=ExecutionMode.STANDARD,
        )
    assert exc_fail.value.code is EngineErrorCode.PRECISION_NOT_VALIDATED

    # Allowed only with explicit EXPERIMENTAL opt-in
    rec_exp = enforce_precision_eligibility(
        architecture="resnet50",
        device=DeviceKind.CUDA,
        precision=PrecisionKind.FP16,
        batch_size=32,
        execution_mode=ExecutionMode.EXPERIMENTAL,
    )
    assert rec_exp is not None and rec_exp.diagnostic_status.value == "validated_fail"

    # Unvalidated model/batch rejected in STANDARD mode
    with pytest.raises(EngineError) as exc_unval:
        enforce_precision_eligibility(
            architecture="resnet50",
            device=DeviceKind.CUDA,
            precision=PrecisionKind.FP32,
            batch_size=64,
            execution_mode=ExecutionMode.STANDARD,
        )
    assert exc_unval.value.code is EngineErrorCode.PRECISION_NOT_VALIDATED


@pytest.mark.unit
def test_input_and_output_validation_rejects_bad_payloads() -> None:
    spec = _tiny_spec(max_input_bytes=64 * 1024)
    valid = _make_payload((2, 3, 8, 8))
    validate_input_payload(spec, valid)

    # Wrong shape / batch bounds
    with pytest.raises(EngineError) as exc_shape:
        validate_input_payload(spec, _make_payload((16, 3, 8, 8)))
    assert exc_shape.value.code is EngineErrorCode.INVALID_SHAPE

    with pytest.raises(EngineError) as exc_rank:
        validate_input_payload(spec, _make_payload((1, 3, 8)))
    assert exc_rank.value.code is EngineErrorCode.INVALID_SHAPE

    # Wrong dtype
    f16_bytes = struct.pack("<192e", *([0.5] * 192))
    with pytest.raises(EngineError) as exc_dtype:
        validate_input_payload(
            spec,
            TensorPayload(
                name="input", shape=(1, 3, 8, 8), dtype=TensorDType.FLOAT16, data=f16_bytes
            ),
        )
    assert exc_dtype.value.code is EngineErrorCode.UNSUPPORTED_DTYPE

    # Oversized input
    small_spec = _tiny_spec(max_input_bytes=100)
    with pytest.raises(EngineError) as exc_size:
        validate_input_payload(small_spec, _make_payload((1, 3, 8, 8)))
    assert exc_size.value.code is EngineErrorCode.INVALID_INPUT

    # NaN & Inf rejected
    with pytest.raises(EngineError) as exc_nan:
        validate_input_payload(spec, _make_payload((1, 3, 8, 8), value=float("nan")))
    assert exc_nan.value.code is EngineErrorCode.INVALID_INPUT

    with pytest.raises(EngineError) as exc_inf:
        validate_input_payload(spec, _make_payload((1, 3, 8, 8), value=float("inf")))
    assert exc_inf.value.code is EngineErrorCode.INVALID_INPUT

    # Output validation mismatch
    bad_out = TensorPayload(
        name="logits",
        shape=(1, 5),
        dtype=TensorDType.FLOAT32,
        data=struct.pack("<5f", 0.1, 0.2, 0.3, 0.4, 0.5),
    )
    with pytest.raises(EngineError) as exc_out:
        validate_output_payload(spec.output_spec, 1, bad_out)
    assert exc_out.value.code is EngineErrorCode.BACKEND_ERROR


@pytest.mark.unit
def test_ipc_framing_roundtrip_and_malformed_rejection() -> None:
    raw = b"\x01\x02\x03\x04" * 8
    frame = encode_frame({"msg_id": "m1", "cmd": "infer"}, raw)
    msg = decode_frame(frame)
    assert msg.header == {"msg_id": "m1", "cmd": "infer"}
    assert msg.binary == raw

    with pytest.raises(EngineError):
        decode_frame(b"\x00")
    with pytest.raises(EngineError):
        decode_frame(struct.pack("!I", 100) + b"{}")


@pytest.mark.unit
def test_worker_client_queue_overflow_and_late_response_dropped() -> None:
    ctx = mp.get_context("spawn")
    a, b = ctx.Pipe(duplex=True)
    entered = threading.Event()
    gate = threading.Event()
    real_send = send_ipc_message

    def blocked_send(conn, header, binary=b""):  # type: ignore[no-untyped-def]
        entered.set()
        gate.wait(timeout=2.0)
        real_send(conn, header, binary)

    with patch("engine.workers.client.send_ipc_message", side_effect=blocked_send):
        client = WorkerClient(a, max_queue_size=1, max_outstanding=2)
        try:
            id1, fut1 = client.submit(IPCCommand.HEALTH_CHECK, {})
            assert entered.wait(timeout=2.0), "sender thread did not pick up first item"
            # Queue is now completely empty while item 1 is blocked in send_loop.
            client.submit(IPCCommand.HEALTH_CHECK, {})
            # Next item overflows the capacity=1 bounded queue immediately.
            with pytest.raises(EngineError) as exc_full:
                client.submit(IPCCommand.HEALTH_CHECK, {})
            assert exc_full.value.code is EngineErrorCode.QUEUE_FULL

            # Cancel id1 before releasing gate -> late response must be dropped cleanly.
            client.cancel_pending(id1)
            gate.set()

            # Peer replies to cancelled id1 -> receiver drops it without error or leak.
            send_ipc_message(b, {"msg_id": id1, "ok": True, "payload": {"late": True}})
            assert fut1.cancelled()
            assert client.pending_count <= 1
        finally:
            gate.set()
            client.close()
            b.close()


@pytest.mark.unit
def test_telemetry_timing_and_counters() -> None:
    t0 = now_ns()
    dt = elapsed_ms(t0)
    assert dt >= 0.0

    counters = RuntimeCounters()
    counters.inc_accepted()
    counters.inc_accepted()
    counters.inc_accepted()
    counters.inc_rejected()
    counters.mark_succeeded()
    counters.mark_failed()
    counters.mark_timed_out()
    snap = counters.snapshot(loaded_models=2)
    assert snap.accepted == 3
    assert snap.rejected == 1
    assert snap.succeeded == 1
    assert snap.failed == 1
    assert snap.timed_out == 1
    assert snap.pending == 0
    assert snap.loaded_models == 2


@pytest.mark.unit
def test_pytorch_backend_warmup_failure_and_simulated_oom() -> None:
    torch = pytest.importorskip("torch")
    from engine.backends.pytorch import PyTorchBackend

    spec = _tiny_spec()
    backend = PyTorchBackend()
    backend.load(spec)

    # Simulated warm-up failure raises EngineError cleanly
    with (
        patch.object(backend, "_model", side_effect=RuntimeError("bad kernel")),
        pytest.raises(EngineError) as exc_wu,
    ):
        backend.warmup(2)
    assert exc_wu.value.code is EngineErrorCode.BACKEND_ERROR

    # Simulated OOM during infer propagates OUT_OF_MEMORY
    with (
        patch.object(backend, "_model", side_effect=torch.OutOfMemoryError("sim oom")),
        pytest.raises(EngineError) as exc_oom,
    ):
        backend.infer(_make_payload((1, 3, 8, 8)), now_ns())
    assert exc_oom.value.code is EngineErrorCode.OUT_OF_MEMORY
    backend.unload()


@pytest.mark.unit
def test_worker_state_in_process_lifecycle_and_error_paths() -> None:
    pytest.importorskip("torch")
    from engine.workers.process import _WorkerState
    from engine.workers.protocol import model_identity_to_dict, tensor_header_from_payload

    ws = _WorkerState()
    spec = _tiny_spec(model_id="inproc", version="v1")
    spec_dict = model_spec_to_dict(spec)
    id_dict = model_identity_to_dict(spec.identity)

    # Load -> READY
    load_res, _ = ws.handle_load_model({"spec": spec_dict})
    assert load_res["status"]["state"] == ModelLifecycleState.READY.value

    # Duplicate load on READY rejected
    with pytest.raises(EngineError) as exc_dup:
        ws.handle_load_model({"spec": spec_dict})
    assert exc_dup.value.code is EngineErrorCode.MODEL_ALREADY_LOADED

    # List & get_status & health_check
    assert len(ws.handle_list_models()["models"]) == 1
    st = ws.handle_get_status({"identity": id_dict})
    assert st["status"]["state"] == ModelLifecycleState.READY.value
    hc = ws.handle_health_check()
    assert hc["loaded_models"] == 1
    assert hc["ready_models"] == 1

    # Valid inference
    p = _make_payload((1, 3, 8, 8))
    inf_res, inf_bin = ws.handle_infer(
        {
            "request_id": "r1",
            "identity": id_dict,
            "admission_timestamp_ns": now_ns(),
            "deadline_ms": 5000.0,
            "precision": None,
            "execution_mode": None,
            "tensor": tensor_header_from_payload(p),
        },
        p.data,
    )
    assert inf_res["request_id"] == "r1"
    assert len(inf_bin) == 10 * 4

    # Expired deadline rejected before GPU/CPU execution
    with pytest.raises(EngineError) as exc_dl:
        ws.handle_infer(
            {
                "request_id": "r-exp",
                "identity": id_dict,
                "admission_timestamp_ns": now_ns() - 10_000_000_000,
                "deadline_ms": 1.0,
                "precision": None,
                "execution_mode": None,
                "tensor": tensor_header_from_payload(p),
            },
            p.data,
        )
    assert exc_dl.value.code is EngineErrorCode.REQUEST_TIMEOUT

    # Precision mismatch rejected without silent switch
    with pytest.raises(EngineError) as exc_pm:
        ws.handle_infer(
            {
                "request_id": "r-pm",
                "identity": id_dict,
                "admission_timestamp_ns": now_ns(),
                "deadline_ms": None,
                "precision": "fp16",
                "execution_mode": None,
                "tensor": tensor_header_from_payload(p),
            },
            p.data,
        )
    assert exc_pm.value.code is EngineErrorCode.UNSUPPORTED_PRECISION

    # Missing model errors
    missing_id = {"model_id": "ghost", "version": "0"}
    with pytest.raises(EngineError) as exc_ms:
        ws.handle_get_status({"identity": missing_id})
    assert exc_ms.value.code is EngineErrorCode.MODEL_NOT_FOUND
    with pytest.raises(EngineError) as exc_mi:
        ws.handle_infer({"identity": missing_id}, b"")
    assert exc_mi.value.code is EngineErrorCode.MODEL_NOT_FOUND

    # Unload idempotent + shutdown_all
    assert ws.handle_unload_model({"identity": id_dict})["unloaded"] is True
    assert ws.handle_unload_model({"identity": id_dict})["unloaded"] is False

    # Failed load transitions slot to FAILED and supports explicit recovery reload
    bad_spec = _tiny_spec(
        model_id="recover", version="v1", device=DeviceKind.CPU, precision=PrecisionKind.FP16
    )
    with pytest.raises(EngineError) as exc_bad:
        ws.handle_load_model({"spec": model_spec_to_dict(bad_spec)})
    assert exc_bad.value.code is EngineErrorCode.UNSUPPORTED_PRECISION
    assert (
        ws.handle_get_status({"identity": model_identity_to_dict(bad_spec.identity)})["status"][
            "state"
        ]
        == "failed"
    )

    good_spec = _tiny_spec(
        model_id="recover", version="v1", device=DeviceKind.CPU, precision=PrecisionKind.FP32
    )
    rec_res, _ = ws.handle_load_model({"spec": model_spec_to_dict(good_spec)})
    assert rec_res["status"]["state"] == ModelLifecycleState.READY.value

    ws.shutdown_all()
    assert ws.handle_list_models()["models"] == []


@pytest.mark.unit
def test_pytorch_backend_direct_validation_and_normalization() -> None:
    torch = pytest.importorskip("torch")
    from engine.backends.pytorch import PyTorchBackend

    norm_spec = ModelSpec(
        identity=ModelIdentity(model_id="tiny_norm", version="1"),
        architecture="tiny_conv",
        input_spec=TensorSpec(name="input", shape=(-1, 3, 8, 8), dtype=TensorDType.FLOAT32),
        output_spec=TensorSpec(name="logits", shape=(-1, 10), dtype=TensorDType.FLOAT32),
        min_batch_size=1,
        max_batch_size=4,
        normalize_input=True,
        input_mean=(0.485, 0.456, 0.406),
        input_std=(0.229, 0.224, 0.225),
        backend_config=BackendConfig(
            backend=BackendType.PYTORCH,
            device=DeviceKind.CPU,
            precision=PrecisionPolicy(requested=PrecisionKind.FP32),
            warmup_iterations=1,
            use_pretrained=False,
        ),
    )
    be = PyTorchBackend()
    # Operations before load must fail with MODEL_NOT_READY
    with pytest.raises(EngineError) as exc_nr:
        be.validate(_make_payload((1, 3, 8, 8)))
    assert exc_nr.value.code is EngineErrorCode.MODEL_NOT_READY
    with pytest.raises(EngineError):
        be.warmup(1)
    with pytest.raises(EngineError):
        be.get_metadata()

    meta = be.load(norm_spec)
    assert meta.parameter_count > 0
    assert be.health_check() is True
    out, timing = be.infer(_make_payload((1, 3, 8, 8)), now_ns())
    assert out.shape == (1, 10)
    assert timing.model_exec_ms >= 0.0
    assert be.get_memory_usage().cpu_rss_mib is not None

    # Duplicate load rejected
    with pytest.raises(EngineError) as exc_dup:
        be.load(norm_spec)
    assert exc_dup.value.code is EngineErrorCode.MODEL_ALREADY_LOADED

    # Unsupported architecture rejected cleanly
    be.unload()
    bad_arch = ModelSpec(
        identity=ModelIdentity(model_id="bad", version="1"),
        architecture="not_a_real_model",
        input_spec=TensorSpec(name="input", shape=(-1, 3, 8, 8), dtype=TensorDType.FLOAT32),
        output_spec=TensorSpec(name="logits", shape=(-1, 10), dtype=TensorDType.FLOAT32),
    )
    with pytest.raises(EngineError) as exc_arch:
        be.load(bad_arch)
    assert exc_arch.value.code is EngineErrorCode.BACKEND_ERROR

    if torch.cuda.is_available():
        cuda_spec = ModelSpec(
            identity=ModelIdentity(model_id="tiny_cuda_dir", version="1"),
            architecture="tiny_conv",
            input_spec=TensorSpec(name="input", shape=(-1, 3, 8, 8), dtype=TensorDType.FLOAT32),
            output_spec=TensorSpec(name="logits", shape=(-1, 10), dtype=TensorDType.FLOAT32),
            backend_config=BackendConfig(
                backend=BackendType.PYTORCH,
                device=DeviceKind.CUDA,
                precision=PrecisionPolicy(requested=PrecisionKind.FP32),
                warmup_iterations=1,
                use_pretrained=False,
            ),
        )
        be.load(cuda_spec)
        be.warmup(1)
        cout, ctim = be.infer(_make_payload((1, 3, 8, 8)), now_ns())
        assert cout.shape == (1, 10)
        assert ctim.model_exec_ms > 0.0
        mem = be.get_memory_usage()
        assert mem.gpu_allocated_mib is not None and mem.gpu_allocated_mib > 0.0
        be.unload()


@pytest.mark.unit
def test_invalid_contract_configurations_rejected() -> None:
    with pytest.raises(ValueError, match="model_id"):
        ModelIdentity(model_id="  ", version="1.0")
    with pytest.raises(ValueError, match="version"):
        ModelIdentity(model_id="resnet", version="")
    with pytest.raises(ValueError, match="tensor name"):
        TensorSpec(name=" ", shape=(1, 3), dtype=TensorDType.FLOAT32)
    with pytest.raises(ValueError, match="tensor shape"):
        TensorSpec(name="x", shape=(), dtype=TensorDType.FLOAT32)
    with pytest.raises(ValueError, match="invalid tensor dimension"):
        TensorSpec(name="x", shape=(0, 3), dtype=TensorDType.FLOAT32)
    with pytest.raises(ValueError, match="invalid tensor dimension"):
        TensorSpec(name="x", shape=(-2, 3), dtype=TensorDType.FLOAT32)

    with pytest.raises(ValueError, match="device_index"):
        BackendConfig(device_index=-1)
    with pytest.raises(ValueError, match="warmup_iterations"):
        BackendConfig(warmup_iterations=-1)
    with pytest.raises(ValueError, match="cpu_threads"):
        BackendConfig(cpu_threads=0)

    ts = TensorSpec(name="input", shape=(-1, 3, 8, 8), dtype=TensorDType.FLOAT32)
    out = TensorSpec(name="logits", shape=(-1, 10), dtype=TensorDType.FLOAT32)
    ident = ModelIdentity(model_id="m", version="1")
    with pytest.raises(ValueError, match="architecture"):
        ModelSpec(identity=ident, architecture="  ", input_spec=ts, output_spec=out)
    with pytest.raises(ValueError, match="batch size"):
        ModelSpec(
            identity=ident,
            architecture="tiny_conv",
            input_spec=ts,
            output_spec=out,
            min_batch_size=4,
            max_batch_size=2,
        )
    with pytest.raises(ValueError, match="max_input_bytes"):
        ModelSpec(
            identity=ident,
            architecture="tiny_conv",
            input_spec=ts,
            output_spec=out,
            max_input_bytes=0,
        )
    with pytest.raises(ValueError, match="required"):
        ModelSpec(
            identity=ident,
            architecture="tiny_conv",
            input_spec=ts,
            output_spec=out,
            normalize_input=True,
        )
    with pytest.raises(ValueError, match="same length"):
        ModelSpec(
            identity=ident,
            architecture="tiny_conv",
            input_spec=ts,
            output_spec=out,
            normalize_input=True,
            input_mean=(0.5,),
            input_std=(0.2, 0.2),
        )
    with pytest.raises(ValueError, match="strictly positive"):
        ModelSpec(
            identity=ident,
            architecture="tiny_conv",
            input_spec=ts,
            output_spec=out,
            normalize_input=True,
            input_mean=(0.5,),
            input_std=(0.0,),
        )


@pytest.mark.unit
def test_validation_error_paths_and_pure_python_fallback() -> None:
    import builtins
    import sys
    from unittest.mock import patch

    from engine.runtime.validation import validate_output_payload

    spec = ModelSpec(
        identity=ModelIdentity(model_id="tiny", version="1"),
        architecture="tiny_conv",
        input_spec=TensorSpec(name="input", shape=(-1, 3, 4, 4), dtype=TensorDType.FLOAT32),
        output_spec=TensorSpec(name="logits", shape=(-1, 5), dtype=TensorDType.FLOAT32),
        min_batch_size=1,
        max_batch_size=4,
        max_input_bytes=1024,
    )

    # Oversized payload rejected before inference
    with pytest.raises(EngineError) as exc_big:
        validate_input_payload(spec, _make_payload((4, 3, 4, 4)))  # 768 bytes ok
        validate_input_payload(
            ModelSpec(
                identity=spec.identity,
                architecture=spec.architecture,
                input_spec=spec.input_spec,
                output_spec=spec.output_spec,
                max_input_bytes=16,
            ),
            _make_payload((1, 3, 4, 4)),
        )
    assert exc_big.value.code is EngineErrorCode.INVALID_INPUT

    # Rank mismatch and dimension mismatch rejected
    with pytest.raises(EngineError) as exc_rank:
        validate_input_payload(spec, _make_payload((1, 3, 4)))
    assert exc_rank.value.code is EngineErrorCode.INVALID_SHAPE
    with pytest.raises(EngineError) as exc_dim:
        validate_input_payload(spec, _make_payload((1, 2, 4, 4)))
    assert exc_dim.value.code is EngineErrorCode.INVALID_SHAPE

    # Output validation catches dtype and shape/batch mismatch
    with pytest.raises(EngineError) as exc_odtype:
        bad_dt = TensorPayload(
            name="logits",
            shape=(2, 5),
            dtype=TensorDType.FLOAT16,
            data=struct.pack("<10e", *([0.0] * 10)),
        )
        validate_output_payload(spec.output_spec, 2, bad_dt)
    assert exc_odtype.value.code is EngineErrorCode.BACKEND_ERROR
    with pytest.raises(EngineError) as exc_oshape:
        bad_shape = TensorPayload(
            name="logits",
            shape=(1, 5),
            dtype=TensorDType.FLOAT32,
            data=struct.pack("<5f", *([0.0] * 5)),
        )
        validate_output_payload(spec.output_spec, 2, bad_shape)
    assert exc_oshape.value.code is EngineErrorCode.BACKEND_ERROR

    # Pure-Python fallback finiteness check when NumPy is unavailable
    real_import = builtins.__import__

    def fake_no_numpy(name: str, *args: object, **kwargs: object) -> object:
        if name == "numpy":
            raise ImportError("no numpy")
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    nan_payload = TensorPayload(
        name="input",
        shape=(1, 3, 4, 4),
        dtype=TensorDType.FLOAT32,
        data=struct.pack("<48f", *([float("nan")] + [0.0] * 47)),
    )
    with patch.dict(sys.modules, {"numpy": None}), patch("builtins.__import__", fake_no_numpy):
        with pytest.raises(EngineError) as exc_nan:
            validate_input_payload(spec, nan_payload)
        assert exc_nan.value.code is EngineErrorCode.INVALID_INPUT


@pytest.mark.unit
@pytest.mark.asyncio
async def test_runtime_manager_stopped_errors_and_counter_accounting() -> None:
    import asyncio
    from concurrent.futures import Future
    from unittest.mock import MagicMock

    from engine.contracts.requests import InferenceRequest
    from engine.runtime.manager import RuntimeManager, _unwrap_response
    from engine.workers.protocol import IPCMessage

    # _unwrap_response preserves known error codes and maps unknown codes to BACKEND_ERROR
    err_known = IPCMessage(
        header={"ok": False, "error": {"code": "QUEUE_FULL", "message": "full", "retryable": True}}
    )
    with pytest.raises(EngineError) as exc_k:
        _unwrap_response(err_known)
    assert exc_k.value.code is EngineErrorCode.QUEUE_FULL
    assert exc_k.value.retryable is True

    err_unknown = IPCMessage(
        header={"ok": False, "error": {"code": "FUTURE_UNKNOWN_CODE", "message": "boom"}}
    )
    with pytest.raises(EngineError) as exc_u:
        _unwrap_response(err_unknown)
    assert exc_u.value.code is EngineErrorCode.BACKEND_ERROR

    mgr = RuntimeManager(max_queue_size=2, default_timeout_s=0.1)
    # Stopped runtime health_check & _require_client error
    stopped_health = mgr.health_check()
    assert stopped_health.status == "stopped"
    assert stopped_health.worker_alive is False
    with pytest.raises(EngineError) as exc_unavail:
        mgr.list_models()
    assert exc_unavail.value.code is EngineErrorCode.WORKER_UNAVAILABLE

    # Deterministic cancellation & queue-full accounting in async_infer without worker sleeps
    spec = ModelSpec(
        identity=ModelIdentity(model_id="acct", version="1"),
        architecture="tiny_conv",
        input_spec=TensorSpec(name="input", shape=(-1, 3, 4, 4), dtype=TensorDType.FLOAT32),
        output_spec=TensorSpec(name="logits", shape=(-1, 5), dtype=TensorDType.FLOAT32),
    )
    fake_client = MagicMock()
    fake_client.queue_depth = 0
    fake_client.queue_capacity = 2
    pending_fut: Future[IPCMessage] = Future()
    fake_client.submit.return_value = ("msg-cancel", pending_fut)
    mgr._supervisor._client = fake_client
    mgr._supervisor.is_alive = lambda: True  # type: ignore[method-assign]
    mgr._started = True
    mgr._loaded_specs[spec.identity.key] = spec

    req_cancel = InferenceRequest(
        request_id="req-c1", model=spec.identity, tensor=_make_payload((1, 3, 4, 4))
    )
    task = asyncio.create_task(mgr.async_infer(req_cancel, timeout_s=5.0))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    fake_client.cancel_pending.assert_called_with("msg-cancel")
    assert mgr._counters.snapshot(loaded_models=1).cancelled == 1

    # Queue-full rolls accepted back to rejected
    fake_client.submit.side_effect = EngineError(EngineErrorCode.QUEUE_FULL, "full")
    req_full = InferenceRequest(
        request_id="req-q1", model=spec.identity, tensor=_make_payload((1, 3, 4, 4))
    )
    with pytest.raises(EngineError) as exc_qf:
        await mgr.async_infer(req_full, timeout_s=1.0)
    assert exc_qf.value.code is EngineErrorCode.QUEUE_FULL
    snap = mgr._counters.snapshot(loaded_models=1)
    assert snap.rejected == 1
    assert snap.failed == 0
    mgr._supervisor._client = None
    mgr._started = False
    mgr._loaded_specs.clear()

    # Degraded health_check when started but worker is dead or health call fails
    mgr._started = True
    mgr._supervisor.is_alive = lambda: False  # type: ignore[method-assign]
    degraded = mgr.health_check()
    assert degraded.status == "degraded"
    assert degraded.worker_alive is False

    mgr._supervisor._client = fake_client
    mgr._supervisor.is_alive = lambda: True  # type: ignore[method-assign]
    fake_client.call_sync.side_effect = EngineError(EngineErrorCode.REQUEST_TIMEOUT, "timeout")
    degraded_timeout = mgr.health_check()
    assert degraded_timeout.status == "degraded"
    mgr._supervisor._client = None
    mgr._started = False
