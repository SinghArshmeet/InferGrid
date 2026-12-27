# Phase 10 Security, Trust Boundary, Compatibility & Limitations Audit

## 1. Compatibility Matrix (Verified on Target Hardware)

| Component | Verified Value | Notes |
|---|---|---|
| OS / Platform | WSL2 Ubuntu (`64-bit`), `940 GiB` free disk on `/` | Native Linux filesystem |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU (`sm_89`, Ada Lovelace) | `8,187.5 MiB` total VRAM |
| NVIDIA Driver | `617.80` | Meets CUDA 13.x WSL2 requirements |
| PyTorch | `2.15.0+cu132` (`CUDA 13.2`, `cuDNN 92600`) | Unchanged / zero downgrades |
| ONNX Runtime | `1.32.0` (`CUDAExecutionProvider`, `CPUExecutionProvider`, `TensorrtExecutionProvider`) | Unchanged / zero downgrades |
| TensorRT | `tensorrt-cu13==11.5.0.63` (+ `-bindings`, `-libs`) | Isolated `[dependency-groups] tensorrt` via explicit `nvidia-pypi` index |
| CPU-Only CI | No `tensorrt`, no `torch`, no CUDA required | Lazy imports verified inside isolated `cpu-venv` |
| Database Schema | PostgreSQL 16 (Alembic head `0003`) | **Zero DB migrations** (`artifact_format='tensorrt_engine'` & JSONB `deployment_config` already supported) |

## 2. Verified TensorRT 11.5 API Differences (No Stale Assumptions)
- `trt.BuilderFlag.FP16` and `trt.BuilderFlag.INT8` are **removed**.
- `builder.platform_has_fast_fp16` and `builder.platform_has_tf32` are **removed**.
- `trt.BuilderFlag.TF32` exists and **defaults to ON (`cfg.flags == 64`)**.
- InferGrid explicitly calls `clear_flag(trt.BuilderFlag.TF32)` whenever `allow_tf32=False`, ensuring `fp32_strict` produces true IEEE FP32 outputs (`18/18` `combined_v1` PASS across `tiny_conv`, `resnet18`, `resnet50`!).

## 3. Binary Engine Trust Boundary & Security Controls (Hardened in Phase 10.2)
Serialized TensorRT `.engine` plans are opaque native binaries and are **never** treated as safe arbitrary uploads. Phase 10.2 separates **artifact integrity** (SHA-256) from **trusted provenance** (server HMAC-SHA256) and **exact-byte deserialization** (single `O_NOFOLLOW` read):

| Risk | Mitigation Implemented | Verification |
|---|---|---|
| Self-declared manifest / forged constant `trusted_builder` | Server-controlled `INFERGRID_TRT_MANIFEST_SIGNING_KEY` (`>= 32` chars, zero hardcoded secrets); `trt_manifest_v2` signs canonical JSON of all manifest fields via HMAC-SHA256; unsigned or wrong-key manifests **fail closed** even when `trusted_builder` and `engine_sha256` match | Unit tests (`test_manifest_security_and_trust_rejection`, `test_register_trt_artifact_rejects_missing_or_tampered_manifest`) |
| TOCTOU file replacement between verify and load | `read_engine_bytes_verified()` opens with `os.O_RDONLY \| os.O_NOFOLLOW`, reads the file **once** into memory, verifies `len`/`sha256`/HMAC on that buffer, and passes those **exact bytes** to `deserialize_cuda_engine()` | `test_exact_byte_deserialization_prevents_toctou_swap` + symlink tests |
| Unauthorized sidecar replacement / ingestion TOCTOU | `register_artifact()` stages the **exact verified bytes** into `LocalArtifactStore` (never re-reads caller `source_path`), and `_write_trt_manifest_sidecar()` uses atomic no-overwrite `os.link()` + dir `fsync` (refusing replacement even under concurrent multi-process races) | `test_register_trt_artifact_persists_manifest_sidecar_and_cleans_up`, `test_atomic_manifest_sidecar_threaded_race_no_overwrite`, `test_atomic_manifest_sidecar_multiprocess_race_and_idempotency` |
| Signing-key configuration drift across `.env` / builder / worker | `Settings.trt_manifest_signing_key` strips & enforces `>= 32` non-whitespace chars (parity with `resolve_manifest_signing_key()`); `get_registry_service()` passes key to `ModelRegistryService`; `app.py` passes key through `RuntimeManager` -> `WorkerSupervisor` -> isolated spawned worker (preserved across restart/recovery; never logged or exposed). Standalone offline builder requires `INFERGRID_TRT_MANIFEST_SIGNING_KEY` exported in process environment | `test_signing_key_settings_env_consistency_and_worker_propagation` |
| Tampered / corrupted `.engine` file | Constant-time SHA-256 + exact byte-size check before `deserialize_cuda_engine()` | Unit + live GPU tampered-engine rejection test |
| Arbitrary native plugin execution | Source ONNX checked with `allow_custom_domains=False`; builder rejects `PLUGIN`/`PLUGIN_V2`/`PLUGIN_V3` layers; manifest requires `has_custom_plugins == False` | Unit tests for builder & manifest rejection |
| Version / GPU / precision mismatch | Pre-deserialization check validates `tensorrt_version`, `gpu_compute_capability`, `precision`, `allow_tf32`, input/output names & dtypes | Unit tests verify every mismatch fails closed |
| Silent precision or backend fallback | `TensorRTBackend` refuses CPU execution, refuses missing `tensorrt-cu13`, maps CUDA OOM to retryable `OUT_OF_MEMORY`, marks context unhealthy on non-OOM failure | Unit + live GPU coexistence/fault tests |
| Cross-config validation poisoning | Two-layer identity: full 64-char SHA-256 in `validation_records.artifact_digest` + `|tf32=|opt=|prof=|fp16io=|eng=<sha16>` inside `String(128)` `input_signature`; `BatchCompatibilityKey` isolates profile, opt level, and `fp16_io` | Unit tests confirm distinct keys & tail-bit mismatch rejection |
| Worker crash / VRAM exhaustion during build | Engine builds run strictly inside an isolated short-lived subprocess (`python -m engine.tensorrt.builder`) with explicit `WORKSPACE` pool cap and POSIX `flock` | Live 15-engine matrix peaked at `1.34–1.58 GiB` VRAM |
| Cache corruption / disk exhaustion | Separate `engines/` and `timing_cache/` dirs; atomic write + `fsync` + `os.replace`; stale `.tmp` cleanup; bounded LRU disk cap (`4 GiB` default) | Unit tests for atomic publish, cleanup, LRU eviction |

## 4. Known Limitations & Honest Negative Results
1. **Non-portable binaries:** Compiled `.engine` files are strictly bound to `sm_89`, TensorRT `11.5.0.63`, and exact build config. Moving to another GPU SKU or upgrading TensorRT invalidates the cache key and triggers explicit rejection until rebuilt.
2. **TF32 breaks strict FP32 tolerance:** `trt_cuda_fp32_tf32` fails `combined_v1` FP32 at `100%` of tested batch sizes (`1..32`) on both ResNet-18 (`maxAbs=3.8e-3..6.1e-3`) and ResNet-50 (`maxAbs=3.1e-3..1.01e-2`), despite `100%` Top-1/Top-5 agreement. It remains strictly opt-in / diagnostic.
3. **FP16 numerical eligibility:** Under unchanged Phase 2.5 `combined_v1` thresholds (`atol=1e-2, rtol=1e-2`), `trt_cuda_fp16_mixed`/`pure` fail `resnet18 BS=4..32` (`1–22` failing elems) and `resnet50 BS=32` (`1` failing elem). They remain **diagnostic-only** for `STANDARD` deployment admission — thresholds were **never** weakened.
4. **Historical `logits.npz` absence:** Phase 6.5 `r18_cuda_fp32_full` / `r50_cuda_fp32_full` directories contain `predictions.csv` but not `logits.npz`. Therefore ImageNetV2 comparisons report exact prediction agreement, ΔTop-1, Wilson/bootstrap CIs, and McNemar p-values from `predictions.csv`, while logit-level errors are measured exclusively from the fresh paired `numerical_matrix.json`.
5. **Memory accounting separation:** TensorRT engine weights and execution context memory live outside PyTorch's caching allocator. `TensorRTBackend.get_memory_usage()` reports PyTorch-owned I/O buffers only under `gpu_allocated_mib` (`gpu_reserved_mib=None`), while engine/context bytes are exposed via dedicated attributes (`engine_device_memory_bytes`, `context_device_memory_bytes`).
6. **Evaluation preprocessing stall:** During `eval_phase10_imagenetv2_trt.py`, `~273 ms` of synchronous CPU Pillow decode/preprocess between batches prevented GPU clock ramp-up and dominated E2E throughput across all three backends.
7. **HTTP single-process ceiling:** Authenticated HTTP throughput remains bounded by the single-process Python/ASGI event loop and `multiprocessing.Pipe` binary IPC (detailed in `docs/benchmarks/phase-10-tensorrt-results.md`).

## 6. Phase 10.1 Root-Cause Investigation Summary (`resnet50_onnxruntime` `DEFAULT` HTTP `504`/`429`)
- **Finding:** **Not** a GPU, cuDNN, TensorRT, PostgreSQL, Redis, or Phase 10 regression (note Phase 9.5 excluded `resnet50_onnxruntime` and redirected server `stderr` to a file).
- **Proven Mechanism (`scripts/repro_phase101_r50_ort.py`):**
  1. `DEFAULT` emits **`53` `conv.cc:439 UpdateState` WARNING lines (`8,801` bytes) per unique batch size**.
  2. At `c>=8`, `DynamicBatchScheduler` produces `8+` unique batch sizes (`70+ KB > 65,536-byte` Linux pipe buffer).
  3. Phase 10's benchmark harness spawned Uvicorn with an undrained `stderr=subprocess.PIPE`, blocking the worker's `write(2)` syscall at `66,317` bytes (`371` warnings) → `REQUEST_TIMEOUT` (`HTTP 504`) → `QUEUE_FULL` (`HTTP 429` backpressure, *not* Redis rate limiting).
  4. Switching **only** `stderr` to a regular log file yielded **`100% HTTP 200`** (`115.2 RPS` peak, `1,288,678` bytes / `7,314` warnings across `640` requests).
- **Minimal Fixes Applied:**
  1. `engine/backends/onnxruntime.py`: `so.log_severity_level = 3` (suppresses per-batch WARNING floods while keeping ERROR/FATAL diagnostics; boosted `resnet50_onnxruntime` peak from `115.2` → **`129.0 RPS`**, `100% HTTP 200`).
  2. `scripts/bench_phase10_three_backend.py`: file-backed `stderr` (matching Phase 9.5).
  3. `backend/api/routes_v1/inference.py`: emits `X-InferGrid-Error-Code: <engine_error_code>` header on `EngineError` responses so `QUEUE_FULL` `429` is explicitly distinguishable from Redis rate limiting `429`.
- **Two-Layer Engine SHA-256 Identity Verified:** `validation_records.artifact_digest` enforces the **full 64-char SHA-256** (`256` bits), while `input_signature` includes `eng=<sha16>` to remain safely inside `String(128)`. Proven by `test_full_64char_trt_engine_sha256_evidence_isolation`.
- **Note on Existing Phase 10 Findings:** All items in §4 remain accurate except #7's clean peak range is now `112.2–147.4 RPS` across all 6 `STANDARD`-eligible models with `0` errors.

## 5. INT8 Quantization — Future Feasibility Only (NOT Implemented)
- **Hardware:** RTX 4060 Laptop GPU (`sm_89`) supports native INT8 Tensor Cores (and FP8).
- **TensorRT 11.5 note:** Legacy `BuilderFlag.INT8` and `IInt8EntropyCalibrator2` workflows are deprecated/removed in favor of **explicitly quantized (Q/DQ)** strongly typed graphs exported via NVIDIA ModelOpt / PyTorch quantization tooling.
- **Prerequisites before considering INT8 in a future phase:**
  1. Representative labeled calibration set strictly isolated from evaluation test splits (never calibrate on ImageNetV2 evaluation images!).
  2. Per-channel weight + activation Q/DQ graph export & reproducible calibrator digest tracking in `model_artifacts`.
  3. Dedicated accuracy-drop policy & per-class degradation gate (beyond synthetic `combined_v1` logit checks).
  4. Verified Q/DQ layer fusion audit ensuring zero unexpected FP32 dequantize fallback loops.
