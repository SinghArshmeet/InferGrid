"""Binary tensor HTTP transport protocol helpers (contiguous little-endian).

Trust boundary:
- Rejects pickle and arbitrary object deserialization completely.
- Uses explicit, duplicate-free HTTP headers for shape/dtype/provenance metadata.
- Streams body bytes with strict expected-length and memory-cap enforcement.
- Never converts raw input tensors into Python ``list[float]``.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from uuid import UUID

from engine.contracts.configuration import TensorDType
from engine.contracts.responses import InferenceResponse
from fastapi import HTTPException, Request, Response, status

from backend.services.inference import LoadedModelProvenance

try:
    import numpy as _np
except ImportError:
    _np = None  # type: ignore[assignment]

BINARY_CONTENT_TYPE = "application/octet-stream"
MAX_TENSOR_RANK = 8
MAX_HEADER_LEN = 256

# Request headers
HDR_TENSOR_SHAPE = "x-tensor-shape"
HDR_TENSOR_DTYPE = "x-tensor-dtype"
HDR_TENSOR_BYTE_ORDER = "x-tensor-byte-order"
HDR_TENSOR_NAME = "x-tensor-name"
HDR_MODEL_VERSION = "x-model-version"
HDR_DEPLOYMENT_ID = "x-deployment-id"
HDR_ARTIFACT_ID = "x-artifact-id"
HDR_ARTIFACT_SHA256 = "x-artifact-sha256"
HDR_PRECISION = "x-precision"
HDR_TIMEOUT_MS = "x-timeout-ms"
HDR_REQUEST_ID = "x-request-id"

_ALL_META_HEADERS = (
    HDR_TENSOR_SHAPE,
    HDR_TENSOR_DTYPE,
    HDR_TENSOR_BYTE_ORDER,
    HDR_TENSOR_NAME,
    HDR_MODEL_VERSION,
    HDR_DEPLOYMENT_ID,
    HDR_ARTIFACT_ID,
    HDR_ARTIFACT_SHA256,
    HDR_PRECISION,
    HDR_TIMEOUT_MS,
)


@dataclass(frozen=True)
class BinaryInferenceMetadata:
    """Validated metadata parsed from HTTP headers for a binary tensor request."""

    shape: tuple[int, ...]
    dtype: TensorDType
    byte_order: str
    tensor_name: str
    expected_bytes: int
    version: str | None
    deployment_id: UUID | None
    artifact_id: UUID | None
    artifact_sha256: str | None
    precision: str | None
    timeout_ms: int | None
    request_id: str | None


def _single_header(request: Request, name: str, *, required: bool = False) -> str | None:
    values = request.headers.getlist(name)
    if len(values) > 1:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Duplicate header '{name}' is not permitted.",
        )
    if not values:
        if required:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Missing required header '{name}'.",
            )
        return None
    val = values[0].strip()
    if not val:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Header '{name}' must not be empty.",
        )
    if len(val) > MAX_HEADER_LEN:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Header '{name}' exceeds maximum length ({MAX_HEADER_LEN}).",
        )
    return val


def validate_binary_content_type(request: Request) -> None:
    """Require strict ``application/octet-stream`` Content-Type header."""
    raw = request.headers.get("content-type", "")
    media_type = raw.split(";", 1)[0].strip().lower()
    if media_type != BINARY_CONTENT_TYPE:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                f"Unsupported Content-Type '{media_type or 'missing'}'; "
                f"expected '{BINARY_CONTENT_TYPE}'."
            ),
        )


def parse_binary_metadata(
    request: Request,
    *,
    max_inference_bytes: int,
) -> BinaryInferenceMetadata:
    """Parse and strictly validate binary inference request headers."""
    # Reject any duplicate metadata headers upfront.
    for hdr in _ALL_META_HEADERS:
        if len(request.headers.getlist(hdr)) > 1:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Duplicate header '{hdr}' is not permitted.",
            )

    raw_shape = _single_header(request, HDR_TENSOR_SHAPE, required=True)
    assert raw_shape is not None  # noqa: S101 — guaranteed by required=True
    parts = [p.strip() for p in raw_shape.split(",")]
    if not parts or len(parts) > MAX_TENSOR_RANK:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Tensor rank must be between 1 and {MAX_TENSOR_RANK}.",
        )
    dims: list[int] = []
    for p in parts:
        try:
            d = int(p)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid dimension '{p}' in '{HDR_TENSOR_SHAPE}'.",
            ) from exc
        if d <= 0:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="All tensor shape dimensions must be positive integers.",
            )
        dims.append(d)
    shape = tuple(dims)

    raw_dtype = (_single_header(request, HDR_TENSOR_DTYPE, required=True) or "").lower()
    try:
        dtype = TensorDType(raw_dtype)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Unsupported tensor dtype '{raw_dtype}'. Supported: float32, float16.",
        ) from exc

    raw_order = (_single_header(request, HDR_TENSOR_BYTE_ORDER) or "little").lower()
    if raw_order not in {"little", "<"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported byte order '{raw_order}'; only 'little' endian is supported.",
        )

    # Checked byte-length computation before reading any body bytes.
    try:
        elem_count = math.prod(shape)
        expected_bytes = elem_count * dtype.itemsize
    except (OverflowError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="Tensor dimensions overflow maximum allowed payload size.",
        ) from exc
    if expected_bytes <= 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Tensor payload byte length must be positive.",
        )
    if expected_bytes > max_inference_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=(
                f"Expected tensor size ({expected_bytes} bytes) exceeds maximum allowed "
                f"size ({max_inference_bytes} bytes)."
            ),
        )

    # Check declared Content-Length early before allocating body buffer.
    raw_cl = request.headers.get("content-length")
    if raw_cl is not None:
        try:
            declared_len = int(raw_cl.strip())
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid Content-Length header.",
            ) from exc
        if declared_len > max_inference_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail="Request body exceeds maximum allowed size.",
            )
        if declared_len != expected_bytes:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Content-Length ({declared_len}) does not match expected tensor "
                    f"byte length ({expected_bytes})."
                ),
            )

    tensor_name = _single_header(request, HDR_TENSOR_NAME) or "input"
    if len(tensor_name) > 64:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Header '{HDR_TENSOR_NAME}' exceeds 64 characters.",
        )

    version = _single_header(request, HDR_MODEL_VERSION)
    if version is not None and len(version) > 32:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Header '{HDR_MODEL_VERSION}' exceeds 32 characters.",
        )

    dep_raw = _single_header(request, HDR_DEPLOYMENT_ID)
    dep_id: UUID | None = None
    if dep_raw is not None:
        try:
            dep_id = UUID(dep_raw)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid UUID in '{HDR_DEPLOYMENT_ID}'.",
            ) from exc

    art_raw = _single_header(request, HDR_ARTIFACT_ID)
    art_id: UUID | None = None
    if art_raw is not None:
        try:
            art_id = UUID(art_raw)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid UUID in '{HDR_ARTIFACT_ID}'.",
            ) from exc

    art_sha = _single_header(request, HDR_ARTIFACT_SHA256)
    if art_sha is not None:
        art_sha = art_sha.lower()
        if len(art_sha) != 64 or any(c not in "0123456789abcdef" for c in art_sha):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Header '{HDR_ARTIFACT_SHA256}' must be a 64-character hex string.",
            )

    prec = _single_header(request, HDR_PRECISION)
    if prec is not None:
        prec = prec.lower()
        if prec not in {"fp32", "fp16"}:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid precision '{prec}'; expected 'fp32' or 'fp16'.",
            )

    to_raw = _single_header(request, HDR_TIMEOUT_MS)
    timeout_ms: int | None = None
    if to_raw is not None:
        try:
            timeout_ms = int(to_raw)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid integer in '{HDR_TIMEOUT_MS}'.",
            ) from exc
        if timeout_ms < 10 or timeout_ms > 60000:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Header '{HDR_TIMEOUT_MS}' must be in [10, 60000].",
            )

    req_id = _single_header(request, HDR_REQUEST_ID)
    return BinaryInferenceMetadata(
        shape=shape,
        dtype=dtype,
        byte_order="little",
        tensor_name=tensor_name,
        expected_bytes=expected_bytes,
        version=version,
        deployment_id=dep_id,
        artifact_id=art_id,
        artifact_sha256=art_sha,
        precision=prec,
        timeout_ms=timeout_ms,
        request_id=req_id,
    )


async def read_exact_binary_body(
    request: Request,
    *,
    expected_bytes: int,
    max_inference_bytes: int,
) -> bytes:
    """Stream request body enforcing both ``max_inference_bytes`` and exact byte length.

    Uses a single-chunk fast path to avoid allocating and double-copying a
    ``bytearray`` when the body arrives in one ASGI ``http.request`` message.
    """
    first_chunk: bytes | None = None
    buf: bytearray | None = None
    total_len = 0
    async for chunk in request.stream():
        if not chunk:
            continue
        new_len = total_len + len(chunk)
        if new_len > max_inference_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail="Request body exceeds maximum allowed size.",
            )
        if new_len > expected_bytes:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Request body exceeds expected tensor byte length ({expected_bytes} bytes); "
                    "unexpected trailing bytes."
                ),
            )
        if first_chunk is None and buf is None:
            first_chunk = chunk
            total_len = new_len
        else:
            if buf is None:
                buf = bytearray(first_chunk or b"")
                first_chunk = None
            buf.extend(chunk)
            total_len = new_len

    if total_len == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Binary request body must not be empty.",
        )
    if total_len != expected_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Truncated binary tensor body: received {total_len} bytes, "
                f"expected {expected_bytes} bytes."
            ),
        )
    return first_chunk if first_chunk is not None else bytes(buf or b"")


def validate_binary_finite(raw_bytes: bytes, dtype: TensorDType) -> None:
    """Reject NaN/Inf values without converting raw bytes to a Python float list."""
    if _np is not None:
        np_dtype = _np.dtype("<f4") if dtype is TensorDType.FLOAT32 else _np.dtype("<f2")
        arr = _np.frombuffer(raw_bytes, dtype=np_dtype)
        if not bool(_np.isfinite(arr).all()):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Input tensor contains NaN or Inf values.",
            )
        return

    count = len(raw_bytes) // dtype.itemsize
    for val in struct.unpack(f"<{count}{dtype.struct_format}", raw_bytes):
        if not math.isfinite(val):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Input tensor contains NaN or Inf values.",
            )


def wants_binary_response(request: Request) -> bool:
    """Return True only when caller explicitly requests ``application/octet-stream``."""
    accept = request.headers.get("accept", "")
    for item in accept.split(","):
        media = item.split(";", 1)[0].strip().lower()
        if media == BINARY_CONTENT_TYPE:
            return True
    return False


def build_binary_response(
    *,
    infer_resp: InferenceResponse,
    model_id: UUID,
    version: str,
    deployment_id: UUID | None,
    used_prov: LoadedModelProvenance | None,
) -> Response:
    """Build a raw little-endian binary response carrying full provenance headers."""
    t = infer_resp.timing
    headers: dict[str, str] = {
        "X-Request-ID": infer_resp.request_id,
        "X-Model-Id": str(model_id),
        "X-Model-Version": version,
        "X-Backend": infer_resp.backend,
        "X-Device": infer_resp.device,
        "X-Precision": infer_resp.precision.value,
        "X-Output-Shape": ",".join(str(d) for d in infer_resp.output.shape),
        "X-Output-DType": infer_resp.output.dtype.value,
        "X-Output-Byte-Order": "little",
        "X-Batch-Size": str(infer_resp.batch_size),
        "X-Is-Batched": "true" if infer_resp.is_batched else "false",
        "X-Queue-Wait-Ms": f"{t.queue_wait_ms:.4f}",
        "X-Model-Exec-Ms": f"{t.model_exec_ms:.4f}",
        "X-Worker-Total-Ms": f"{t.worker_total_ms:.4f}",
        "X-Runtime-Total-Ms": f"{t.total_ms:.4f}",
    }
    if deployment_id is not None:
        headers["X-Deployment-Id"] = str(deployment_id)
    if used_prov is not None:
        headers["X-Artifact-Id"] = str(used_prov.artifact_id)
        headers["X-Artifact-Sha256"] = used_prov.artifact_sha256
    if infer_resp.batch_id is not None:
        headers["X-Batch-Id"] = infer_resp.batch_id
    if infer_resp.batch_queue_wait_ms is not None:
        headers["X-Batch-Queue-Wait-Ms"] = f"{infer_resp.batch_queue_wait_ms:.4f}"
    if infer_resp.batch_exec_ms is not None:
        headers["X-Batch-Exec-Ms"] = f"{infer_resp.batch_exec_ms:.4f}"
    return Response(
        content=infer_resp.output.data,
        status_code=status.HTTP_200_OK,
        media_type=BINARY_CONTENT_TYPE,
        headers=headers,
    )
