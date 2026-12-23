# Binary Tensor HTTP Transport Protocol (Phase 7.3)

## Endpoint
`POST /api/v1/inference/{model_id}/binary`

The legacy JSON endpoint `POST /api/v1/inference/{model_id}` remains unchanged and fully compatible. Both endpoints share `_execute_admitted_inference()`, enforcing identical auth, RBAC, ownership, Redis rate limiting, deployment routing, artifact provenance, precision validation, execution leases, dynamic batching, and error mapping.

## Request Specification

- **Required `Content-Type`:** `application/octet-stream` (other media types return `415 Unsupported Media Type`).
- **Body:** Contiguous C-order little-endian raw tensor bytes (no pickle, no framing header, no JSON float list).
- **Streaming bounds:** `RequestSizeLimitMiddleware` and `read_exact_binary_body()` reject oversized (`413`), empty (`400`), truncated (`400`), and trailing-byte (`400`) payloads without unbounded buffering.
- **Duplicate headers:** Any duplicate metadata header returns `400 Bad Request`.

| Header | Required | Example | Description |
|---|---|---|---|
| `X-Tensor-Shape` | Yes | `1,3,224,224` | Comma-separated positive ints (rank 1–8) |
| `X-Tensor-DType` | Yes | `float32` | `float32` or `float16` (where model contract permits) |
| `X-Tensor-Byte-Order` | No | `little` | Must be `little` / `<` (default `little`) |
| `X-Tensor-Name` | No | `input` | Input tensor name (default `input`) |
| `X-Model-Version` | No | `1.0.0` | Explicit immutable version selector |
| `X-Deployment-Id` | No | `<uuid>` | Explicit serving deployment selector |
| `X-Artifact-Id` | No | `<uuid>` | Explicit registered artifact UUID |
| `X-Artifact-Sha256` | No | `<64 hex>` | Expected artifact digest |
| `X-Precision` | No | `fp32` | Requested precision (`fp32` / `fp16`) |
| `X-Timeout-Ms` | No | `5000` | Caller timeout in `[10, 60000]` ms |
| `X-Request-ID` | No | `<id>` | Correlation ID |
| `Accept` | No | `application/octet-stream` | Optional raw binary response; default JSON |

## Response Specification

When `Accept: application/octet-stream` is sent:
- `200 OK`, `Content-Type: application/octet-stream`
- Body: contiguous C-order little-endian raw output tensor bytes.
- Provenance/timing headers: `X-Request-ID`, `X-Model-Id`, `X-Model-Version`, `X-Deployment-Id`, `X-Artifact-Id`, `X-Artifact-Sha256`, `X-Backend`, `X-Device`, `X-Precision`, `X-Output-Shape`, `X-Output-DType`, `X-Output-Byte-Order`, `X-Batch-Id`, `X-Batch-Size`, `X-Is-Batched`, `X-Queue-Wait-Ms`, `X-Model-Exec-Ms`, `X-Worker-Total-Ms`, `X-Runtime-Total-Ms`, `X-Batch-Queue-Wait-Ms`, `X-Batch-Exec-Ms`.

## Python Client Parsing

```python
import numpy as np

shape = tuple(int(d) for d in response.headers["x-output-shape"].split(","))
dtype = np.dtype("<f4") if response.headers["x-output-dtype"] == "float32" else np.dtype("<f2")
output = np.frombuffer(response.content, dtype=dtype).reshape(shape).copy()
```

See [binary_client_example.py](../../scripts/binary_client_example.py) for the complete authenticated async helper.

## Buffer Ownership & Copy Semantics
- We **do not** claim end-to-end zero-copy: ASGI streams chunks into a Python `bytearray`, converts to immutable `bytes` for `TensorPayload`, concatenates compatible batch bytes via `b"".join(...)`, and transmits over the local IPC pipe.
- NumPy `np.frombuffer(raw_bytes, dtype="<f4")` validates finiteness (`np.isfinite`) without copying or converting to Python float lists.
