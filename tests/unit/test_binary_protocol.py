"""Fast unit tests for binary tensor HTTP protocol parsing, validation, and responses."""

from __future__ import annotations

import struct
from uuid import uuid4

import pytest
from backend.api.binary_protocol import (
    BINARY_CONTENT_TYPE,
    build_binary_response,
    parse_binary_metadata,
    read_exact_binary_body,
    validate_binary_content_type,
    validate_binary_finite,
    wants_binary_response,
)
from backend.services.inference import LoadedModelProvenance
from engine.contracts.configuration import ModelIdentity, PrecisionKind, TensorDType
from engine.contracts.requests import TensorPayload
from engine.contracts.responses import InferenceResponse, InferenceTiming
from fastapi import HTTPException
from starlette.requests import Request


def _make_request(
    headers: list[tuple[str, str]],
    body: bytes = b"",
    *,
    chunks: list[bytes] | None = None,
) -> Request:
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/inference/x/binary",
        "headers": [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in headers],
    }
    queue = list(chunks) if chunks is not None else [body]

    async def _receive() -> dict[str, object]:
        if not queue:
            return {"type": "http.request", "body": b"", "more_body": False}
        part = queue.pop(0)
        return {"type": "http.request", "body": part, "more_body": bool(queue)}

    return Request(scope, _receive)


def test_content_type_and_accept_validation() -> None:
    ok_req = _make_request([("content-type", "application/octet-stream")])
    validate_binary_content_type(ok_req)

    ok_param = _make_request([("content-type", "application/octet-stream; charset=binary")])
    validate_binary_content_type(ok_param)

    for bad_ct in ("application/json", "multipart/form-data", ""):
        req = _make_request([("content-type", bad_ct)]) if bad_ct else _make_request([])
        with pytest.raises(HTTPException) as exc:
            validate_binary_content_type(req)
        assert exc.value.status_code == 415

    assert wants_binary_response(_make_request([("accept", "application/octet-stream")])) is True
    assert wants_binary_response(_make_request([("accept", "application/json")])) is False
    assert wants_binary_response(_make_request([])) is False


def test_parse_binary_metadata_valid_and_invalid_cases() -> None:
    dep_id = uuid4()
    art_id = uuid4()
    sha = "a" * 64
    valid = _make_request(
        [
            ("x-tensor-shape", "1,3,2,2"),
            ("x-tensor-dtype", "float32"),
            ("x-tensor-byte-order", "little"),
            ("x-tensor-name", "input"),
            ("x-model-version", "1.0.0"),
            ("x-deployment-id", str(dep_id)),
            ("x-artifact-id", str(art_id)),
            ("x-artifact-sha256", sha),
            ("x-precision", "fp32"),
            ("x-timeout-ms", "5000"),
            ("content-length", "48"),
        ]
    )
    meta = parse_binary_metadata(valid, max_inference_bytes=1024)
    assert meta.shape == (1, 3, 2, 2)
    assert meta.dtype is TensorDType.FLOAT32
    assert meta.expected_bytes == 48
    assert meta.deployment_id == dep_id
    assert meta.artifact_sha256 == sha

    # Missing shape -> 400
    with pytest.raises(HTTPException) as e1:
        parse_binary_metadata(
            _make_request([("x-tensor-dtype", "float32")]), max_inference_bytes=1024
        )
    assert e1.value.status_code == 400

    # Duplicate header -> 400
    with pytest.raises(HTTPException) as e2:
        parse_binary_metadata(
            _make_request(
                [
                    ("x-tensor-shape", "1,4"),
                    ("x-tensor-shape", "1,4"),
                    ("x-tensor-dtype", "float32"),
                ]
            ),
            max_inference_bytes=1024,
        )
    assert e2.value.status_code == 400

    # Invalid dtype -> 422
    with pytest.raises(HTTPException) as e3:
        parse_binary_metadata(
            _make_request([("x-tensor-shape", "1,4"), ("x-tensor-dtype", "int64")]),
            max_inference_bytes=1024,
        )
    assert e3.value.status_code == 422

    # Big-endian rejected -> 400
    with pytest.raises(HTTPException) as e4:
        parse_binary_metadata(
            _make_request(
                [
                    ("x-tensor-shape", "1,4"),
                    ("x-tensor-dtype", "float32"),
                    ("x-tensor-byte-order", "big"),
                ]
            ),
            max_inference_bytes=1024,
        )
    assert e4.value.status_code == 400

    # Oversized dimensions -> 413
    with pytest.raises(HTTPException) as e5:
        parse_binary_metadata(
            _make_request([("x-tensor-shape", "100,100,100"), ("x-tensor-dtype", "float32")]),
            max_inference_bytes=1024,
        )
    assert e5.value.status_code == 413

    # Content-Length mismatch -> 400
    with pytest.raises(HTTPException) as e6:
        parse_binary_metadata(
            _make_request(
                [
                    ("x-tensor-shape", "1,4"),
                    ("x-tensor-dtype", "float32"),
                    ("content-length", "20"),
                ]
            ),
            max_inference_bytes=1024,
        )
    assert e6.value.status_code == 400

    # Negative dimension -> 422
    with pytest.raises(HTTPException) as e7:
        parse_binary_metadata(
            _make_request([("x-tensor-shape", "1,-3"), ("x-tensor-dtype", "float32")]),
            max_inference_bytes=1024,
        )
    assert e7.value.status_code == 422


async def test_streaming_binary_body_and_finiteness_checks() -> None:
    good = struct.pack("<4f", 1.0, 2.0, -3.5, 0.25)
    got = await read_exact_binary_body(
        _make_request([], chunks=[good[:8], good[8:]]),
        expected_bytes=16,
        max_inference_bytes=64,
    )
    assert got == good
    validate_binary_finite(got, TensorDType.FLOAT32)

    # Empty body -> 400
    with pytest.raises(HTTPException) as e_empty:
        await read_exact_binary_body(
            _make_request([], body=b""), expected_bytes=16, max_inference_bytes=64
        )
    assert e_empty.value.status_code == 400

    # Truncated -> 400
    with pytest.raises(HTTPException) as e_trunc:
        await read_exact_binary_body(
            _make_request([], body=good[:12]), expected_bytes=16, max_inference_bytes=64
        )
    assert e_trunc.value.status_code == 400

    # Trailing bytes -> 400
    with pytest.raises(HTTPException) as e_trail:
        await read_exact_binary_body(
            _make_request([], body=good + b"\x00"), expected_bytes=16, max_inference_bytes=64
        )
    assert e_trail.value.status_code == 400

    # Oversized -> 413
    with pytest.raises(HTTPException) as e_big:
        await read_exact_binary_body(
            _make_request([], body=b"\x00" * 65), expected_bytes=100, max_inference_bytes=64
        )
    assert e_big.value.status_code == 413

    # NaN / Inf rejected -> 400
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad_bytes = struct.pack("<4f", 1.0, bad_val, 0.0, 1.0)
        with pytest.raises(HTTPException) as e_fin:
            validate_binary_finite(bad_bytes, TensorDType.FLOAT32)
        assert e_fin.value.status_code == 400


def test_build_binary_response_metadata_and_payload() -> None:
    mid = uuid4()
    dep_id = uuid4()
    art_id = uuid4()
    out_bytes = struct.pack("<4f", 0.1, 0.2, 0.3, 0.4)
    infer_resp = InferenceResponse(
        request_id="req-bin-1",
        model=ModelIdentity(model_id="m", version="1.0.0", instance_id="dep-1"),
        backend="pytorch",
        device="cpu",
        precision=PrecisionKind.FP32,
        output=TensorPayload(
            name="output", shape=(1, 4), dtype=TensorDType.FLOAT32, data=out_bytes
        ),
        timing=InferenceTiming(
            admission_timestamp_ns=1000,
            queue_wait_ms=1.2,
            model_exec_ms=3.4,
            worker_total_ms=5.6,
            total_ms=7.8,
        ),
        batch_id="batch-abc",
        batch_size=4,
        batch_queue_wait_ms=1.1,
        batch_exec_ms=3.4,
        is_batched=True,
    )
    prov = LoadedModelProvenance(
        model_id=mid,
        normalized_name="m",
        version_id=uuid4(),
        version="1.0.0",
        artifact_id=art_id,
        artifact_sha256="b" * 64,
        device="cpu",
        precision="fp32",
    )
    resp = build_binary_response(
        infer_resp=infer_resp,
        model_id=mid,
        version="1.0.0",
        deployment_id=dep_id,
        used_prov=prov,
    )
    assert resp.status_code == 200
    assert resp.media_type == BINARY_CONTENT_TYPE
    assert resp.body == out_bytes
    assert resp.headers["x-request-id"] == "req-bin-1"
    assert resp.headers["x-output-shape"] == "1,4"
    assert resp.headers["x-output-dtype"] == "float32"
    assert resp.headers["x-output-byte-order"] == "little"
    assert resp.headers["x-batch-size"] == "4"
    assert resp.headers["x-is-batched"] == "true"
    assert resp.headers["x-deployment-id"] == str(dep_id)
    assert resp.headers["x-artifact-id"] == str(art_id)
