# InferGrid

InferGrid is a self-hosted, single-GPU AI inference and model deployment platform inspired by NVIDIA Triton Inference Server and NVIDIA TensorRT.

> **Current Status:** **Phase 10** (`feat/tensorrt`) — Native **NVIDIA TensorRT `11.5.0.63`** backend (`tensorrt-cu13`, strongly typed, explicit TF32 control, isolated subprocess builder, SHA-256 manifest trust & sidecar persistence, zero DB migrations) integrated alongside PyTorch (`2.15.0+cu132`) and ONNX Runtime (`1.32.0`). Built `15/15` engines with `0` warnings; `18/18` strict FP32 `combined_v1` PASS (`resnet50 BS=1,2` pass where ORT CUDA `EXHAUSTIVE` failed); ImageNetV2 `100.00%` agreement (`0` changed predictions); `resnet18 BS=1` `exec=1.243 ms` (`fixed1` `1.027 ms`), `resnet50 BS=32` `847.8 SPS` (FP32 strict) / `2,423.5 SPS` (FP16 pure); worker batching `508.0` / `684.8 RPS`; live binary HTTP **`112.2–147.4 RPS` across all 6 `STANDARD`-eligible models** (`0` errors; R18 ORT `147.4`, R18 TRT `143.0`, R50 TRT `133.1`, R50 ORT `129.0` after Phase 10.1 `stderr`-pipe/log-severity fix); `12` PNG/SVG charts. *Note: TF32 and failing FP16 batch sizes remain diagnostic-only.*

## Implemented Capabilities

- **REST API, Auth, RBAC & Rate Limiting (`backend/api/`, `backend/auth/`, `backend/rate_limiting/`):** Versioned `/api/v1` endpoints for auth (`/login`, `/refresh`, `/logout`, `/me`), scoped `ig_live_` API keys, model registry & streaming artifact uploads, protected runtime status, and async HTTP inference backed by Redis 7.4 atomic Lua sliding-window rate limiting.
- **Verified Artifact-to-Inference (`backend/services/`, `engine/backends/pytorch.py`):** Explicit startup model loading (`INFERGRID_STARTUP_MODELS`, disabled by default), deterministic artifact selection (`artifact_id` / `artifact_sha256`), authoritative pre-dispatch eligibility checks (non-archived `READY` version + provenance match), and `weights_only=True` SHA-256-verified loading with no silent fallback to torchvision defaults.
- **Benchmark & Numerical Audit Suite (`benchmarks/`):** Reproducible CPU FP32, CUDA FP32 (strict `allow_tf32=False`), and CUDA FP16 benchmarking with CUDA event timing, NVML/process memory separation, `combined_v1` diagnostic validation, JSON/CSV/Markdown exports, and PNG/SVG charts.
- **Real-World Accuracy Evaluation (`evaluation/`):** Backend-neutral labeled evaluation on official ImageNetV2 `MatchedFrequency` (10,000 images, SHA-256 verified), exact per-weight preprocessing (`256` R18 V1 / `232` R50 V2), streaming classification/calibration metrics, Wilson & paired stratified bootstrap CIs, McNemar test, runtime/HTTP parity, checkpoint/resume, unmerged dashboard scorecards, and 14 PNG/SVG charts.
- **Binary Tensor HTTP Transport (`backend/api/binary_protocol.py`):** `POST /api/v1/inference/{model_id}/binary` (`application/octet-stream`, contiguous little-endian FP32/FP16, optional binary response via `Accept`) sharing the exact same auth/RBAC/rate-limit/lease/batching path as the JSON endpoint (`-79.62%` input bytes, `0.134 ms` vs `61.162 ms` server decode, `49.74 rps` / `P50=39.31 ms` R18 HTTP at `c=16`/`c=1`).
- **GPU Memory Management (`engine/memory/`, `backend/deployments/admission.py`):** Worker-isolated CUDA/NVML telemetry (`GET_GPU_MEMORY_SNAPSHOT`, `RESET_PEAK_MEMORY`), LRU-bounded provenance-keyed profile store (`6.88×–13.86×` tighter than static fallback), floor-enforced byte-accurate reservations with generation reconciliation, memory-aware batch reduction, opt-in eligibility-aware LRU eviction (disabled by default), structured OOM recovery, and protected `GET /api/v1/runtime/memory`.
- **Dynamic Batching & Workload Scheduling (`engine/batching/`):** Opt-in (`INFERGRID_BATCHING_ENABLED`, disabled by default) async scheduler with immutable `BatchCompatibilityKey` isolation, FIFO/preferred/max-batch/deadline dispatch, live aggregate precision & IPC frame safety, starvation-resistant fair queuing, caller-vs-lease cancellation separation, bounded telemetry via `GET /api/v1/runtime/status`, and 9 PNG/SVG RTX 4060 benchmark charts.
- **Native TensorRT 11.5 Backend (`engine/tensorrt/`, `engine/backends/tensorrt.py`, `evaluation/adapters/tensorrt.py`):** Strongly typed offline subprocess builder (`python -m engine.tensorrt.builder`), explicit `BuilderFlag.TF32` control, separate `engines/` & `timing_cache/` with `flock`/atomic publish/LRU eviction, pre-deserialization trust & plugin rejection, atomic registry manifest sidecar persistence, isolated `engine`/`context`/`io_buffer` memory accounting, zero silent fallback, and optional `[dependency-groups] tensorrt` isolation.
- **ONNX Runtime Backend (`engine/onnx/`, `engine/backends/onnxruntime.py`, `evaluation/adapters/onnxruntime.py`):** CPU & CUDA execution providers (`opset=18`, dynamic batch axis), SHA-256/external-data/custom-op security checks, strict no-CPU-fallback enforcement, `use_tf32=0` parity, configurable graph optimization & `cudnn_conv_algo_search` (`EXHAUSTIVE`/`HEURISTIC`/`DEFAULT`), optional CUDA I/O binding, backend-aware `backend_version`/allocator isolation, and zero-migration registry/deployment/HTTP integration.
- **Core Inference Engine (`engine/`):** Backend-neutral contracts, `InferenceBackend` ABC, `PyTorchBackend` & `ONNXRuntimeBackend` (`tiny_conv`, `resnet18`, `resnet50`), explicit lifecycle state machine, Phase 2.5 precision eligibility gate, zero-pickle binary IPC over a `spawn`-isolated worker, bounded end-to-end admission (`QUEUE_FULL`), crash recovery, and async `RuntimeManager`.
- **Persistent Model Deployment Manager (`backend/deployments/`, `backend/api/routes_v1/deployments.py`):** PostgreSQL 16 schema (`0003_deployment_management`: `deployments`, `deployment_events`, `model_routing`, `deployment_operations`), explicit lifecycle state machine, tracked async operations with `Idempotency-Key`, serialized resource admission, two-step CAS atomic activation, per-deployment request draining, rollback, restart reconciliation, and worker-verified CUDA hardware identity matching.
- **Model Registry & Artifact Storage (`backend/registry/`, `backend/database/`, `backend/storage/`):** PostgreSQL 16 schema (SQLAlchemy 2.x async + Alembic), strict `MAJOR.MINOR.PATCH` immutable versioning, digest-pinned validation provenance, append-only `registry_events`, and hardened content-addressed `LocalArtifactStore` (S3/R2-ready interface).

## Planned (Not Yet Implemented)

- Shared-memory IPC / multi-process HTTP ingress
- Custom C++17 / CUDA kernels (CMake + Pybind11)
- Prometheus metrics & React/TypeScript admin dashboard

## Target Hardware & Measured Baseline (RTX 4060 Laptop GPU, 8 GB VRAM)

| Model | Mode | BS | CPU FP32 (ms) | CUDA FP32 (ms) | CUDA FP16 (ms) | FP16 vs CPU |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ResNet-18 | `model_only` | 1 | 29.553 | 4.366 | 7.918 | 3.73x |
| ResNet-18 | `model_only` | 32 | 701.042 | 18.704 | 9.464 | **74.08x** |
| ResNet-50 | `model_only` | 1 | 62.031 | 11.958 | 16.451 | 3.77x |
| ResNet-50 | `model_only` | 32 | 2354.607 | 62.980 | 28.484 | **82.66x** |

*Measured with strict FP32 (`allow_tf32=False`, `cudnn.benchmark=False`) on PyTorch `2.15.0+cu132`, CUDA `13.2`, cuDNN `9.26.0`, WSL2 Ubuntu 26.04.1 LTS. See [phase-02-baseline.md](docs/benchmarks/phase-02-baseline.md) and [numerical-validation.md](docs/benchmarks/numerical-validation.md) for full results and documented FP16 numerical limitations (including `resnet50 bs=32 cuda_fp16` `1/32,000` borderline `combined_v1` failure).*

## Real-World Accuracy Baseline (ImageNetV2 MatchedFrequency, `10,000` Images, BS=32)

| Model | Device / Precision | Top-1 (95% Wilson CI) | Top-5 | ECE | Agree vs CPU | Δ Top-1 | Model P50 | E2E img/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet-18 (`V1`) | CPU FP32 | 57.28% [56.31, 58.25] | 79.89% | 0.0665 | ref | — | 708.77 ms | 32.92 |
| ResNet-18 (`V1`) | CUDA FP32 | 57.28% [56.31, 58.25] | 79.89% | 0.0665 | 100.00% | +0.000 pp | 37.64 ms | 109.81 |
| ResNet-18 (`V1`) | CUDA FP16* | 57.27% [56.30, 58.24] | 79.86% | 0.0667 | 99.81% | -0.010 pp | 21.32 ms | 115.41 |
| ResNet-50 (`V2`) | CPU FP32 | 69.89% [68.98, 70.78] | 88.86% | 0.3468 | ref | — | 2288.82 ms | 12.69 |
| ResNet-50 (`V2`) | CUDA FP32 | 69.89% [68.98, 70.78] | 88.86% | 0.3468 | 100.00% | +0.000 pp | 78.21 ms | 98.86 |
| ResNet-50 (`V2`) | CUDA FP16* | 69.94% [69.03, 70.83] | 88.86% | 0.3471 | 99.81% | +0.050 pp† | 75.86 ms | 100.49 |

*\*Research/diagnostic only; Phase 2.5 numerical policy remains authoritative for `STANDARD` deployments. †Statistically inconclusive (McNemar `p=0.125`, bootstrap 95% CI `[+0.000, +0.100] pp`). See [accuracy-baseline.md](docs/benchmarks/accuracy-baseline.md), [accuracy-methodology.md](docs/benchmarks/accuracy-methodology.md), and [phase-06-5.md](docs/learning/phase-06-5.md).*

## Setup & Validation

```bash
# Lightweight CPU + dev dependencies (matches CI default)
uv sync --locked

# Include PyTorch CUDA + benchmarking + plotting dependencies
uv sync --group gpu --locked

# Quality checks
uv run ruff check .
uv run ruff format --check .
uv run mypy backend engine benchmarks evaluation
uv run pytest -m "not postgres" --cov=backend --cov=engine --cov=benchmarks --cov=evaluation --cov-report=term-missing

# Local PostgreSQL 16 (requires Docker Desktop with WSL2 integration)
cp .env.example .env   # set POSTGRES_PASSWORD
docker compose up -d postgres
uv run alembic upgrade head
INFERGRID_RUN_POSTGRES_TESTS=1 uv run pytest -m postgres -v
```

## Documentation

- [Architecture Overview](docs/architecture/overview.md)
- [Inference Engine](docs/architecture/inference-engine.md) & [Worker Protocol](docs/architecture/worker-protocol.md)
- [Runtime Failure Handling](docs/architecture/runtime-failure-handling.md)
- [Model Registry](docs/architecture/model-registry.md), [Database Schema](docs/architecture/database-schema.md), [Artifact Storage](docs/architecture/artifact-storage.md)
- [Dynamic Batching Architecture](docs/architecture/dynamic-batching.md), [Binary Protocol](docs/architecture/binary-protocol.md), [GPU Memory Management](docs/architecture/gpu-memory-management.md), [ONNX Runtime Architecture](docs/architecture/onnx-runtime.md), [ONNX Export Guide](docs/guides/onnx-export-and-backend.md), [Phase 7 Results](docs/benchmarks/dynamic-batching-results.md), [Phase 7.3 Results](docs/benchmarks/phase-07-3-binary-results.md), [Phase 8 Results](docs/benchmarks/phase-08-memory-results.md) & [Phase 9 Results](docs/benchmarks/phase-09-onnx-results.md)
- ADRs: [001](docs/decisions/ADR-001-modular-monolith.md) · [002](docs/decisions/ADR-002-python-environment.md) · [003](docs/decisions/ADR-003-inference-backend.md) · [004](docs/decisions/ADR-004-worker-isolation.md) · [005](docs/decisions/ADR-005-postgresql.md) · [006](docs/decisions/ADR-006-artifact-storage.md) · [007](docs/decisions/ADR-007-immutable-versioning.md) · [008](docs/decisions/ADR-008-dynamic-batching-scheduler.md) · [009](docs/decisions/ADR-009-binary-tensor-transport.md) · [010](docs/decisions/ADR-010-deployment-orchestration.md) · [011](docs/decisions/ADR-011-atomic-activation.md) · [012](docs/decisions/ADR-012-gpu-memory-management.md) · [013](docs/decisions/ADR-013-onnx-runtime-backend.md)
- Learning Guides: [Phase 1](docs/learning/phase-01.md) · [Phase 2](docs/learning/phase-02.md) · [Phase 2.5](docs/learning/phase-02-5.md) · [Phase 3](docs/learning/phase-03.md) · [Phase 3.5](docs/learning/phase-03-5.md) · [Phase 4](docs/learning/phase-04.md) · [Phase 6.5](docs/learning/phase-06-5.md) · [Phase 7](docs/learning/phase-07.md) · [Phase 7.3](docs/learning/phase-07-3.md) · [Phase 7.4](docs/learning/phase-07-4.md) · [Phase 8](docs/learning/phase-08.md) · [Phase 9](docs/learning/phase-09.md) · [Phase 9.5](docs/learning/phase-09-5.md)
- Phase 9.5 API & DB Performance: [Architecture](docs/architecture/api-performance.md) · [Benchmarks](docs/benchmarks/phase-09-5-api-results.md) · [ADR-014](docs/decisions/ADR-014-api-and-database-performance.md) · [Audit](docs/audits/phase-09-5.md)
- Phase 10 Native TensorRT 11.5: [Architecture](docs/architecture/tensorrt-backend.md) · [Benchmarks](docs/benchmarks/phase-10-tensorrt-results.md) · [ADR-015](docs/decisions/ADR-015-native-tensorrt-backend.md) · [Learning](docs/learning/phase-10.md) · [Audit](docs/audits/phase-10.md)
- Phase 11.1–11.6 Native C++17 / CUDA & Phase 12.0 Planning: [Architecture](docs/architecture/native-cuda-kernels.md) · [PyTorch Worker Integration](docs/architecture/native-cuda-pytorch-integration.md) · [Multi-Backend Integration](docs/architecture/multi-backend-native-cuda.md) · [HTTP Native CUDA Guide](docs/guides/http-native-cuda-api.md) · [Client Examples](examples/client_inference_examples.py) · [Vector Add](docs/benchmarks/phase-11-1-vector-add.md) · [Preprocess](docs/benchmarks/phase-11-2-preprocess.md) · [Advanced Kernels (11.3)](docs/benchmarks/phase-11-3-kernels.md) · [Worker Integration (11.4.1)](docs/benchmarks/phase-11-4-1-results.md) · [Multi-Backend (11.4.2)](docs/benchmarks/phase-11-4-2-results.md) · [HTTP 168-Config Study (11.4.4)](docs/benchmarks/phase-11-4-4-http-results.md) · [60-Min Soak (11.5, superseded)](docs/audits/phase-11-5-reliability.md) · [Audit Corrections & Corrected Soak (11.6.1)](docs/audits/phase-11-6-1.md) · [Pre-Merge Corrections (11.7.1)](docs/audits/phase-11-7-1.md) · [Final Audit (11.6)](docs/audits/phase-11-6-final.md) · [Phase 12.0 Plan](docs/planning/phase-12-advanced-scheduling.md) · [Phase 12.0 Feasibility](docs/audits/phase-12-feasibility.md) · [ADR-016](docs/decisions/ADR-016-native-cuda-pytorch-integration.md) · [ADR-017](docs/decisions/ADR-017-multi-backend-native-cuda.md) · [Learning 11.1](docs/learning/phase-11-1.md) · [11.2](docs/learning/phase-11-2.md) · [11.3](docs/learning/phase-11-3.md) · [11.4.1](docs/learning/phase-11-4-1.md) · [11.4.2](docs/learning/phase-11-4-2.md) · [Audit 11.1](docs/audits/phase-11-1.md) · [11.2](docs/audits/phase-11-2.md) · [11.3](docs/audits/phase-11-3.md) · [11.4.1](docs/audits/phase-11-4-1.md) · [11.4.2](docs/audits/phase-11-4-2.md)
