# InferGrid Architecture Overview

## Purpose

InferGrid is a self-hosted, single-GPU AI inference and model deployment platform designed for clarity, predictability, and measurable performance on consumer-grade NVIDIA hardware (RTX 4060 Laptop GPU, 8 GB VRAM).

## High-Level Target Architecture

```mermaid
flowchart LR
    Client["HTTP Client / Dashboard"] --> API["Control Plane API (FastAPI)"]
    API --> Meta["Metadata Store (PostgreSQL, later)"]
    API --> Queue["Bounded Request Queue (later)"]
    Queue --> Worker["Isolated Inference Worker (engine/, later)"]
    Worker --> Backends["PyTorch / ONNX Runtime / TensorRT / CUDA (later)"]
    API -.-> Obs["Metrics & Logs (structlog, Prometheus/NVML later)"]
    Worker -.-> Obs
```

## Separation of Concerns

1. **Control Plane (`backend/`):**
   - `backend/core/`: Typed configuration (`Settings`) and structured logging (`structlog`) with correlation IDs and sensitive-field redaction.
   - `backend/api/`: FastAPI application factory, pure ASGI correlation middleware, consistent JSON error handlers, and operational/versioned routes.
   - Future phases will add model registry metadata, deployment lifecycle endpoints, authentication, and rate limiting.

2. **Data Plane (`engine/`):**
   - `engine/backends/`: Common interface and adapters for PyTorch, ONNX Runtime, and TensorRT (planned).
   - `engine/runtime/`: Isolated worker process, dynamic batching, bounded queues, backpressure, and single-GPU VRAM ownership (planned).
   - Keeping `engine/` decoupled from FastAPI ensures inference crashes or GPU memory pressure do not corrupt the HTTP control plane and makes backend testing straightforward.

3. **Observability:**
   - Phase 1 establishes structured UTC logging (JSON or human-readable console), `X-Request-ID` propagation across logs and error payloads, and truthful component readiness checks.
   - Future phases will add Prometheus metrics and NVML telemetry.

## Phase 1 Implemented Surface

- `GET /health` — process liveness probe.
- `GET /ready` — readiness check limited strictly to initialized components: `config`, `logging`, and `application_lifecycle`.
- `GET {api_prefix}/info` — non-sensitive runtime configuration metadata.
- OpenAPI docs at `/docs`, `/redoc`, and `{api_prefix}/openapi.json`.

## Key Design Constraints

- **Single-GPU ownership:** Only one inference worker owns the physical RTX 4060 GPU; admission control must query live NVML free memory rather than assuming the full 8 GB is available.
- **No fabricated readiness:** Endpoints must never report GPU, database, Redis, or worker readiness until those components are actually initialized and probed.
- **Safe defaults:** Bind to `127.0.0.1` by default, disable debug mode in production, redact sensitive keys and bearer tokens from logs, and never expose tracebacks in HTTP error responses.
