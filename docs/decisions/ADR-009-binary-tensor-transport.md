# ADR 0009: Header-Described Binary Tensor HTTP Transport

- **Status:** Accepted (Phase 7.3)
- **Date:** 2026-12-22
- **Context:** Phase 7.2 profiling measured `2,954,796` JSON bytes and `64.48 ms`/req of server-side codec CPU (`56.09 ms` in `json.loads()`) for a single `(1, 3, 224, 224)` FP32 image tensor, capping authenticated HTTP throughput at `~9.3–10.7 rps` regardless of model or dynamic batching.

## Decision

1. Add `POST /api/v1/inference/{model_id}/binary` accepting `Content-Type: application/octet-stream` with raw contiguous C-order little-endian FP32/FP16 bytes and explicit duplicate-checked HTTP headers for shape, dtype, byte order, version, deployment, and artifact provenance.
2. Preserve `POST /api/v1/inference/{model_id}` (JSON) untouched and route both endpoints through a single shared `_execute_admitted_inference()` helper.
3. Support optional raw binary output via `Accept: application/octet-stream` carrying full provenance and batch timing metadata in response headers.
4. Reject non-little-endian byte orders, duplicate headers, mismatched `Content-Length`, empty/truncated/trailing/oversized bodies, and NaN/Inf values using buffer-based NumPy `np.frombuffer()` validation (`0.134 ms` vs `61.162 ms`).

## Alternatives Considered

- **Custom length-prefixed JSON+binary HTTP framing / multipart:** adds framing complexity with no benefit over standard HTTP headers + `application/octet-stream` for single-tensor requests.
- **Pickle / Arrow / gRPC:** Pickle is unsafe (arbitrary code execution); Arrow/gRPC add heavy new dependencies out of scope for Phase 7.3.

## Consequences

- **Positive:** `79.62%` smaller FP32 input payloads (`2.95 MB -> 602 KB`), `456×` faster server input decode/validate (`61.16 ms -> 0.13 ms`), `1,277×` faster client encode (`99.60 ms -> 0.08 ms`), and mixed JSON+binary requests share the exact same dynamic batches seamlessly.
- **Trade-off:** Binary requests require clients to send strict explicit headers (`X-Tensor-Shape`, `X-Tensor-DType`) and little-endian contiguous layout.
