"""Reusable Python client example for InferGrid binary tensor inference.

Never embeds real credentials: pass ``token`` or ``api_key`` from your environment.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import httpx
import numpy as np


@dataclass(frozen=True)
class BinaryInferenceResult:
    """Parsed output tensor and provenance metadata from InferGrid binary responses."""

    request_id: str
    model_id: str
    version: str
    deployment_id: str | None
    artifact_sha256: str | None
    backend: str
    device: str
    precision: str
    output: np.ndarray[Any, Any]
    batch_size: int
    is_batched: bool
    runtime_total_ms: float
    model_exec_ms: float


def encode_little_endian_tensor(array: np.ndarray[Any, Any]) -> tuple[bytes, str, str]:
    """Ensure contiguous C-order little-endian FP32/FP16 bytes without Python float lists."""
    if array.dtype in (np.float32, np.float16):
        le_dtype = np.dtype("<f4") if array.dtype == np.float32 else np.dtype("<f2")
        dtype_name = "float32" if array.dtype == np.float32 else "float16"
    else:
        raise ValueError(f"Unsupported dtype {array.dtype}; expected float32 or float16.")
    contiguous = np.ascontiguousarray(array, dtype=le_dtype)
    shape_hdr = ",".join(str(d) for d in contiguous.shape)
    return contiguous.tobytes(), shape_hdr, dtype_name


def parse_binary_response(response: httpx.Response) -> BinaryInferenceResult:
    """Reconstruct contiguous little-endian NumPy output tensor from response headers & body."""
    response.raise_for_status()
    hdr = response.headers
    shape = tuple(int(d) for d in hdr["x-output-shape"].split(","))
    dtype_name = hdr["x-output-dtype"].lower()
    np_dtype = np.dtype("<f4") if dtype_name == "float32" else np.dtype("<f2")
    arr = np.frombuffer(response.content, dtype=np_dtype).reshape(shape).copy()
    return BinaryInferenceResult(
        request_id=hdr["x-request-id"],
        model_id=hdr["x-model-id"],
        version=hdr["x-model-version"],
        deployment_id=hdr.get("x-deployment-id"),
        artifact_sha256=hdr.get("x-artifact-sha256"),
        backend=hdr["x-backend"],
        device=hdr["x-device"],
        precision=hdr["x-precision"],
        output=arr,
        batch_size=int(hdr.get("x-batch-size", "1")),
        is_batched=hdr.get("x-is-batched", "false").lower() == "true",
        runtime_total_ms=float(hdr.get("x-runtime-total-ms", "0.0")),
        model_exec_ms=float(hdr.get("x-model-exec-ms", "0.0")),
    )


async def infer_binary(
    client: httpx.AsyncClient,
    model_id: str,
    tensor: np.ndarray[Any, Any],
    *,
    token: str | None = None,
    api_key: str | None = None,
    deployment_id: str | None = None,
    version: str | None = None,
    want_binary_output: bool = True,
) -> BinaryInferenceResult | dict[str, Any]:
    """Execute one authenticated binary inference request."""
    raw, shape_hdr, dtype_name = encode_little_endian_tensor(tensor)
    headers: dict[str, str] = {
        "Content-Type": "application/octet-stream",
        "Accept": "application/octet-stream" if want_binary_output else "application/json",
        "X-Tensor-Shape": shape_hdr,
        "X-Tensor-DType": dtype_name,
        "X-Tensor-Byte-Order": "little",
    }
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    elif api_key is not None:
        headers["X-API-Key"] = api_key
    if deployment_id is not None:
        headers["X-Deployment-Id"] = deployment_id
    if version is not None:
        headers["X-Model-Version"] = version

    resp = await client.post(f"/api/v1/inference/{model_id}/binary", headers=headers, content=raw)
    if want_binary_output:
        return parse_binary_response(resp)
    resp.raise_for_status()
    parsed: dict[str, Any] = resp.json()
    return parsed


async def verify_concurrent_parity(
    base_url: str,
    model_id: str,
    tensors: list[np.ndarray[Any, Any]],
    *,
    token: str,
) -> None:
    """Example verifying JSON vs binary output parity across concurrent requests."""
    headers = {"Authorization": f"Bearer {token}"}
    async with httpx.AsyncClient(base_url=base_url, timeout=30.0) as client:
        bin_results = await asyncio.gather(
            *[
                infer_binary(client, model_id, t, token=token, want_binary_output=True)
                for t in tensors
            ]
        )
        for idx, (t, br) in enumerate(zip(tensors, bin_results, strict=True)):
            assert isinstance(br, BinaryInferenceResult)  # noqa: S101 — example check
            jr = await client.post(
                f"/api/v1/inference/{model_id}",
                headers=headers,
                json={
                    "tensor_name": "input",
                    "shape": list(t.shape),
                    "dtype": "float32",
                    "data": t.reshape(-1).tolist(),
                },
            )
            jr.raise_for_status()
            j_arr = np.asarray(jr.json()["output_data"], dtype=np.float32).reshape(br.output.shape)
            max_err = float(np.max(np.abs(br.output - j_arr)))
            print(f"[{idx}] batch={br.batch_size} max_abs_err={max_err:.3e}")
