# HTTP Native CUDA Inference API Guide (Phase 11.4.3)

InferGrid extends `POST /api/v1/inference/{model_id}/binary` with **optional, versioned (`v1`), opt-in native CUDA execution headers** while preserving 100% backward compatibility with existing JSON (`POST /api/v1/inference/{model_id}`) and FP32 binary clients. `STANDARD` execution remains the default.

---

## 1. Capability Discovery

`GET /api/v1/inference/capabilities` (authenticated, `api` rate-limited, zero secrets or raw pointers):
- `native_contract_version`: `"v1"`
- `default_mode`: `"standard"`
- `supported_native_modes`: `["standard", "preprocess_only", "postprocess_only", "combined"]`
- `supported_input_layouts`: `["nchw_float", "nhwc_uint8_rgb"]`
- `supported_output_modes`: `["full_logits", "topk_probs_indices"]`
- `supported_input_dtypes`: `["float32", "float16", "uint8"]` (`uint8` requires native preprocessing)
- `supported_preprocessing_ids`: `["imagenet_rgb_u8_to_nchw_f32_v1"]`
- `eligible_backends`: `["pytorch", "onnxruntime", "tensorrt"]` (requires `CUDA + FP32 + allow_tf32=False`)
- `top_k_min`: `1`, `top_k_max`: `64`
- `compact_binary_format`: `"probs_f32_le_then_indices_i64_le"`

---

## 2. Optional Request Headers (`POST /api/v1/inference/{model_id}/binary`)

| Header | Required | Values / Bounds | Default |
|---|---|---|---|
| `X-Native-Contract-Version` | No | `"v1"` | `"v1"` |
| `X-Native-Mode` | No | `standard`, `preprocess_only`, `postprocess_only`, `combined` | `standard` |
| `X-Tensor-Layout` | With native preprocess | `nchw_float`, `nhwc_uint8_rgb` | `nchw_float` |
| `X-Preprocessing-Id` | No | `imagenet_rgb_u8_to_nchw_f32_v1` | `imagenet_rgb_u8_to_nchw_f32_v1` |
| `X-Output-Mode` | With native postprocess | `full_logits`, `topk_probs_indices` | `full_logits` |
| `X-Top-K` | With `topk_probs_indices` | Integer in `[1, 64]` | `None` |

**Strict Coupling Rules (fail-closed `400`/`422`):**
- `float32` requests are **never** reinterpreted as `uint8`.
- `x-tensor-dtype: uint8` is rejected unless `x-native-mode` is `preprocess_only` or `combined` AND `x-tensor-layout` is `nhwc_uint8_rgb` AND `shape` is rank-4 `[B, H, W, 3]`.
- Duplicate headers, invalid UUIDs, unsupported preprocessing IDs, out-of-range `X-Top-K`, overflowing dimensions, mismatched `Content-Length`, and truncated/trailing bodies are rejected before allocation or worker dispatch.

---

## 3. Response Formats

### Compact Binary (`Accept: application/octet-stream` with `output_mode=topk_probs_indices`)
Body contains contiguous little-endian `[B, K]` `float32` probabilities (`B * K * 4` bytes) immediately followed by `[B, K]` `int64` class indices (`B * K * 8` bytes). Headers include:
- `X-Output-Mode: topk_probs_indices`
- `X-Output-DType: topk_probs_f32_indices_i64`
- `X-Output-Format: probs_f32_le_then_indices_i64_le`
- `X-Top-K`, `X-Output-Full-Classes`, `X-Output-Probs-Bytes`, `X-Output-Indices-Bytes`
- `X-Normalization-Mode: full_distribution_online_softmax`
- `X-Tie-Breaking: lower_index_wins`

### JSON (`Accept: application/json`)
Legacy fields remain unchanged. Optional fields populated on compact classification responses: `native_mode`, `output_mode`, `top_k`, `full_classes`, `topk_probabilities`, `topk_indices`, and timing fields `native_preprocess_ms` / `native_postprocess_ms`.

---

## 4. Security & Isolation Guarantees
- Identical authentication (JWT / scoped API key), immediate revocation, RBAC, ownership, and atomic Redis rate-limiting (`api` + `inference`) across standard and accelerated requests.
- FastAPI never initializes CUDA; all native CUDA execution stays strictly inside the spawned worker process.
- No raw GPU device pointers are ever accepted or returned.
- See runnable client examples in [client_inference_examples.py](../../examples/client_inference_examples.py).
