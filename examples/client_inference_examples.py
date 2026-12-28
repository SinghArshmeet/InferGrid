"""Reproducible Python client examples for InferGrid authenticated HTTP inference.

Covers:
  1. Capability discovery (GET /api/v1/inference/capabilities)
  2. Standard backward-compatible FP32 binary inference (full logits)
  3. Native UINT8 RGB NHWC preprocessing with full-logit output
  4. Combined native UINT8 preprocessing + compact Top-5 output (60 B/image)

Reads all configuration from environment variables (never hardcode secrets):
  - INFERGRID_BASE_URL   (default: http://127.0.0.1:8000)
  - INFERGRID_API_KEY    (required scoped API key with models:read + inference:execute)
  - INFERGRID_MODEL_ID   (required UUID of a deployed model)
"""

from __future__ import annotations

import os
import sys
from typing import Any

import httpx
import numpy as np

DEFAULT_PREPROC_ID = "imagenet_rgb_u8_to_nchw_f32_v1"


def parse_compact_topk_binary(body: bytes, headers: httpx.Headers) -> tuple[Any, Any]:
    """Decode InferGrid ``probs_f32_le_then_indices_i64_le`` compact Top-K binary body."""
    batch_sz = int(headers["X-Batch-Size"])
    top_k = int(headers["X-Top-K"])
    probs_bytes = int(headers["X-Output-Probs-Bytes"])
    idx_bytes = int(headers["X-Output-Indices-Bytes"])
    if len(body) != probs_bytes + idx_bytes:
        raise ValueError(f"Body length {len(body)} != {probs_bytes} + {idx_bytes}")
    probs = np.frombuffer(body[:probs_bytes], dtype="<f4").reshape(batch_sz, top_k)
    indices = np.frombuffer(body[probs_bytes:], dtype="<i8").reshape(batch_sz, top_k)
    return probs, indices


def main() -> None:
    base_url = os.environ.get("INFERGRID_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
    api_key = os.environ.get("INFERGRID_API_KEY", "").strip()
    model_id = os.environ.get("INFERGRID_MODEL_ID", "").strip()
    if not api_key or not model_id:
        print(
            "Set INFERGRID_API_KEY and INFERGRID_MODEL_ID environment variables.", file=sys.stderr
        )
        sys.exit(2)

    auth_headers = {"X-API-Key": api_key}
    rng = np.random.default_rng(42)
    u8_nhwc = rng.integers(0, 256, (1, 224, 224, 3), dtype=np.uint8)
    f32_nchw = np.ascontiguousarray(u8_nhwc.astype(np.float32).transpose(0, 3, 1, 2) / 255.0)

    with httpx.Client(base_url=base_url, timeout=30.0) as client:
        # 1. Capability discovery
        caps = client.get("/api/v1/inference/capabilities", headers=auth_headers)
        caps.raise_for_status()
        print("Capabilities:", caps.json())

        # 2. Standard FP32 binary -> full logits
        r_std = client.post(
            f"/api/v1/inference/{model_id}/binary",
            headers={
                **auth_headers,
                "Content-Type": "application/octet-stream",
                "Accept": "application/octet-stream",
                "X-Tensor-Shape": "1,3,224,224",
                "X-Tensor-DType": "float32",
                "X-Tensor-Byte-Order": "little",
            },
            content=f32_nchw.tobytes(),
        )
        r_std.raise_for_status()
        print(
            f"Standard binary: {len(r_std.content)} B output, mode={r_std.headers['X-Output-Mode']}"
        )

        # 3. Native UINT8 preprocess_only -> full logits
        r_pre = client.post(
            f"/api/v1/inference/{model_id}/binary",
            headers={
                **auth_headers,
                "Content-Type": "application/octet-stream",
                "Accept": "application/octet-stream",
                "X-Tensor-Shape": "1,224,224,3",
                "X-Tensor-DType": "uint8",
                "X-Tensor-Byte-Order": "little",
                "X-Native-Contract-Version": "v1",
                "X-Native-Mode": "preprocess_only",
                "X-Tensor-Layout": "nhwc_uint8_rgb",
                "X-Preprocessing-Id": DEFAULT_PREPROC_ID,
            },
            content=u8_nhwc.tobytes(),
        )
        r_pre.raise_for_status()
        print(
            f"Preprocess-only: {len(r_pre.content)} B output, mode={r_pre.headers['X-Output-Mode']}"
        )

        # 4. Combined native UINT8 -> compact Top-5 (60 B output)
        r_comb = client.post(
            f"/api/v1/inference/{model_id}/binary",
            headers={
                **auth_headers,
                "Content-Type": "application/octet-stream",
                "Accept": "application/octet-stream",
                "X-Tensor-Shape": "1,224,224,3",
                "X-Tensor-DType": "uint8",
                "X-Tensor-Byte-Order": "little",
                "X-Native-Contract-Version": "v1",
                "X-Native-Mode": "combined",
                "X-Tensor-Layout": "nhwc_uint8_rgb",
                "X-Preprocessing-Id": DEFAULT_PREPROC_ID,
                "X-Output-Mode": "topk_probs_indices",
                "X-Top-K": "5",
            },
            content=u8_nhwc.tobytes(),
        )
        r_comb.raise_for_status()
        probs, indices = parse_compact_topk_binary(r_comb.content, r_comb.headers)
        print(
            f"Combined compact: {len(r_comb.content)} B output, "
            f"top-5 idx={indices[0].tolist()}, p={probs[0].tolist()}"
        )


if __name__ == "__main__":
    main()
