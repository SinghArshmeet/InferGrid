# InferGrid

InferGrid is a self-hosted, single-GPU AI inference and model deployment platform inspired by NVIDIA Triton Inference Server and NVIDIA TensorRT.

> **Current Status:** **Phase 6** (`feat/deployment-manager`, building on `v0.3.0-api`) — Persistent PostgreSQL-backed deployment orchestration, atomic version activation, graceful request draining, rollback, restart reconciliation, hardware-verified CUDA validation, RBAC REST API, Redis 7.4 rate limiting, isolated PyTorch CPU/CUDA worker, and benchmark/audit suite.

## Implemented Capabilities

- **REST API, Auth, RBAC & Rate Limiting (`backend/api/`, `backend/auth/`, `backend/rate_limiting/`):** Versioned `/api/v1` endpoints for auth (`/login`, `/refresh`, `/logout`, `/me`), scoped `ig_live_` API keys, model registry & streaming artifact uploads, protected runtime status, and async HTTP inference backed by Redis 7.4 atomic Lua sliding-window rate limiting.
- **Verified Artifact-to-Inference (`backend/services/`, `engine/backends/pytorch.py`):** Explicit startup model loading (`INFERGRID_STARTUP_MODELS`, disabled by default), deterministic artifact selection (`artifact_id` / `artifact_sha256`), authoritative pre-dispatch eligibility checks (non-archived `READY` version + provenance match), and `weights_only=True` SHA-256-verified loading with no silent fallback to torchvision defaults.
- **Benchmark & Numerical Audit Suite (`benchmarks/`):** Reproducible CPU FP32, CUDA FP32 (strict `allow_tf32=False`), and CUDA FP16 benchmarking with CUDA event timing, NVML/process memory separation, `combined_v1` diagnostic validation, JSON/CSV/Markdown exports, and PNG/SVG charts.
- **Core Inference Engine (`engine/`):** Backend-neutral contracts, `InferenceBackend` ABC, `PyTorchBackend` (`tiny_conv`, `resnet18`, `resnet50`), explicit lifecycle state machine, Phase 2.5 precision eligibility gate, zero-pickle binary IPC over a `spawn`-isolated worker, bounded end-to-end admission (`QUEUE_FULL`), crash recovery, and async `RuntimeManager`.
- **Persistent Model Deployment Manager (`backend/deployments/`, `backend/api/routes_v1/deployments.py`):** PostgreSQL 16 schema (`0003_deployment_management`: `deployments`, `deployment_events`, `model_routing`, `deployment_operations`), explicit lifecycle state machine, tracked async operations with `Idempotency-Key`, serialized resource admission, two-step CAS atomic activation, per-deployment request draining, rollback, restart reconciliation, and worker-verified CUDA hardware identity matching.
- **Model Registry & Artifact Storage (`backend/registry/`, `backend/database/`, `backend/storage/`):** PostgreSQL 16 schema (SQLAlchemy 2.x async + Alembic), strict `MAJOR.MINOR.PATCH` immutable versioning, digest-pinned validation provenance, append-only `registry_events`, and hardened content-addressed `LocalArtifactStore` (S3/R2-ready interface).

## Planned (Not Yet Implemented)

- Dynamic batching & advanced GPU admission scheduling
- ONNX Runtime & TensorRT backends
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

## Setup & Validation

```bash
# Lightweight CPU + dev dependencies (matches CI default)
uv sync --locked

# Include PyTorch CUDA + benchmarking + plotting dependencies
uv sync --group gpu --locked

# Quality checks
uv run ruff check .
uv run ruff format --check .
uv run mypy backend engine benchmarks
uv run pytest -m "not postgres" --cov=backend --cov=engine --cov=benchmarks --cov-report=term-missing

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
- ADRs: [001](docs/decisions/ADR-001-modular-monolith.md) · [002](docs/decisions/ADR-002-python-environment.md) · [003](docs/decisions/ADR-003-inference-backend.md) · [004](docs/decisions/ADR-004-worker-isolation.md) · [005](docs/decisions/ADR-005-postgresql.md) · [006](docs/decisions/ADR-006-artifact-storage.md) · [007](docs/decisions/ADR-007-immutable-versioning.md)
- Learning Guides: [Phase 1](docs/learning/phase-01.md) · [Phase 2](docs/learning/phase-02.md) · [Phase 2.5](docs/learning/phase-02-5.md) · [Phase 3](docs/learning/phase-03.md) · [Phase 3.5](docs/learning/phase-03-5.md) · [Phase 4](docs/learning/phase-04.md)
