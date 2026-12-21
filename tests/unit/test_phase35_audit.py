"""Phase 3.5 unit tests: IPC protocol hardening, admission bounds, and counters."""

from __future__ import annotations

import multiprocessing as mp
import struct
import threading
from unittest.mock import patch

import pytest
from engine.contracts import (
    DeviceKind,
    ExecutionMode,
    ModelIdentity,
    ModelSpec,
    PrecisionKind,
    TensorDType,
    TensorPayload,
    TensorSpec,
)
from engine.runtime import EngineError, EngineErrorCode, enforce_precision_eligibility
from engine.runtime.validation import validate_input_payload
from engine.telemetry import RuntimeCounters
from engine.workers import protocol
from engine.workers.client import WorkerClient
from engine.workers.protocol import (
    IPCCommand,
    decode_frame,
    encode_frame,
    recv_ipc_message,
    send_ipc_message,
)


@pytest.mark.unit
def test_ipc_protocol_defensive_parsing() -> None:
    # Empty frame
    with pytest.raises(EngineError):
        decode_frame(b"")
    # Truncated prefix
    with pytest.raises(EngineError):
        decode_frame(b"\x00\x01")
    # Zero header length
    with pytest.raises(EngineError):
        decode_frame(struct.pack("!I", 0))
    # Truncated header
    with pytest.raises(EngineError):
        decode_frame(struct.pack("!I", 20) + b'{"a":1}')
    # Invalid UTF-8
    bad_utf8 = b"\xff\xfe"
    with pytest.raises(EngineError):
        decode_frame(struct.pack("!I", len(bad_utf8)) + bad_utf8)
    # Invalid JSON
    bad_json = b"{not-json"
    with pytest.raises(EngineError):
        decode_frame(struct.pack("!I", len(bad_json)) + bad_json)
    # Non-dict JSON header
    list_json = b"[1, 2, 3]"
    with pytest.raises(EngineError):
        decode_frame(struct.pack("!I", len(list_json)) + list_json)
    # Oversized frame rejected before encoding/decoding
    with patch.object(protocol, "MAX_FRAME_BYTES", 32):
        with pytest.raises(EngineError) as exc_enc:
            encode_frame({"msg_id": "1", "pad": "x" * 64})
        assert exc_enc.value.code is EngineErrorCode.INVALID_INPUT

        big_frame = struct.pack("!I", 4) + b"{}" + b"\x00" * 64
        with pytest.raises(EngineError) as exc_dec:
            decode_frame(big_frame)
        assert exc_dec.value.code is EngineErrorCode.INVALID_INPUT


@pytest.mark.unit
def test_ipc_eof_and_oversized_recv() -> None:
    ctx = mp.get_context("spawn")
    a, b = ctx.Pipe(duplex=True)
    b.close()
    with pytest.raises(EOFError):
        recv_ipc_message(a)
    a.close()

    # Wrong payload shape/dtype/bytes caught cleanly
    with pytest.raises(ValueError, match="byte length mismatch"):
        TensorPayload(name="x", shape=(1, 4), dtype=TensorDType.FLOAT32, data=b"\x00" * 8)
    with pytest.raises(ValueError, match="positive ints"):
        TensorPayload(name="x", shape=(0, 4), dtype=TensorDType.FLOAT32, data=b"")

    spec = ModelSpec(
        identity=ModelIdentity(model_id="m", version="1"),
        architecture="tiny_conv",
        input_spec=TensorSpec(name="input", shape=(-1, 3, 4, 4), dtype=TensorDType.FLOAT32),
        output_spec=TensorSpec(name="logits", shape=(-1, 10), dtype=TensorDType.FLOAT32),
        max_input_bytes=4096,
    )
    nan_bytes = struct.pack("<48f", *([float("nan")] * 48))
    with pytest.raises(EngineError) as exc_nan:
        validate_input_payload(
            spec,
            TensorPayload(
                name="input", shape=(1, 3, 4, 4), dtype=TensorDType.FLOAT32, data=nan_bytes
            ),
        )
    assert exc_nan.value.code is EngineErrorCode.INVALID_INPUT


@pytest.mark.unit
def test_worker_client_hard_outstanding_bound_and_broken_pipe() -> None:
    ctx = mp.get_context("spawn")
    a, b = ctx.Pipe(duplex=True)
    entered = threading.Event()
    gate = threading.Event()
    real_send = send_ipc_message

    def blocked_send(conn, header, binary=b""):  # type: ignore[no-untyped-def]
        entered.set()
        gate.wait(timeout=2.0)
        real_send(conn, header, binary)

    # max_queue_size=4, max_outstanding=1 -> even with empty queue, 2nd call MUST be rejected!
    with patch("engine.workers.client.send_ipc_message", side_effect=blocked_send):
        client = WorkerClient(a, max_queue_size=4, max_outstanding=1)
        try:
            id1, fut1 = client.submit(IPCCommand.HEALTH_CHECK, {})
            assert entered.wait(timeout=2.0)
            assert client.queue_depth == 0
            assert client.pending_count == 1
            with pytest.raises(EngineError) as exc_full:
                client.submit(IPCCommand.HEALTH_CHECK, {})
            assert exc_full.value.code is EngineErrorCode.QUEUE_FULL
            assert client.pending_count == 1

            # Late response after cancel is dropped cleanly; counter unaffected.
            client.cancel_pending(id1)
            gate.set()
            send_ipc_message(b, {"msg_id": id1, "ok": True, "payload": {"stale": True}})
            assert fut1.cancelled()
            assert client.pending_count == 0
        finally:
            gate.set()
            client.close()
            b.close()

    # Broken pipe fails pending futures immediately with WORKER_UNAVAILABLE (no hang)
    a2, b2 = ctx.Pipe(duplex=True)
    client2 = WorkerClient(a2, max_queue_size=4)
    try:
        _id2, fut2 = client2.submit(IPCCommand.HEALTH_CHECK, {})
        b2.close()
        with pytest.raises(EngineError) as exc_pipe:
            fut2.result(timeout=3.0)
        assert exc_pipe.value.code is EngineErrorCode.WORKER_UNAVAILABLE
        assert client2.pending_count == 0
    finally:
        client2.close()


@pytest.mark.unit
def test_runtime_counters_exact_terminal_invariants() -> None:
    c = RuntimeCounters()
    c.inc_accepted()
    c.rollback_accepted_to_rejected()  # e.g., QUEUE_FULL before enqueue
    c.inc_accepted()
    c.mark_succeeded()
    c.inc_accepted()
    c.mark_failed()
    c.inc_accepted()
    c.mark_timed_out()
    c.inc_accepted()
    c.mark_cancelled()
    c.inc_rejected()

    snap = c.snapshot(loaded_models=1)
    assert snap.pending == 0
    assert snap.accepted == snap.succeeded + snap.failed + snap.timed_out + snap.cancelled
    assert snap.accepted == 4
    assert snap.rejected == 2


@pytest.mark.unit
def test_precision_policy_strict_defaults_preserved() -> None:
    # Unvalidated batch size rejected under STANDARD
    with pytest.raises(EngineError) as exc_u:
        enforce_precision_eligibility(
            architecture="resnet18",
            device=DeviceKind.CUDA,
            precision=PrecisionKind.FP32,
            batch_size=64,
            execution_mode=ExecutionMode.STANDARD,
        )
    assert exc_u.value.code is EngineErrorCode.PRECISION_NOT_VALIDATED

    # Known Phase 2.5 failure remains blocked under STANDARD
    with pytest.raises(EngineError) as exc_f:
        enforce_precision_eligibility(
            architecture="resnet50",
            device=DeviceKind.CUDA,
            precision=PrecisionKind.FP16,
            batch_size=32,
            execution_mode=ExecutionMode.STANDARD,
        )
    assert exc_f.value.code is EngineErrorCode.PRECISION_NOT_VALIDATED
