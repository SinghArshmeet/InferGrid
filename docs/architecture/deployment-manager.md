# Deployment Manager Architecture

InferGrid Phase 6 adds a persistent, single-machine deployment management layer under `backend/deployments/` that coordinates PostgreSQL desired state, resource admission, an isolated PyTorch inference worker, and coherent in-memory request routing.

## Separation of Concerns

- **Registry (`backend/registry/`)**: immutable model, version, artifact, and digest-pinned validation evidence metadata.
- **Deployment Orchestration (`backend/deployments/`)**: desired/observed state machine, async operation tracking, serialized resource admission, atomic activation, request draining, rollback, and restart reconciliation.
- **Runtime Execution (`engine/`)**: completely free of SQLAlchemy, FastAPI, and Redis imports. Isolates distinct deployments of the same model version via `ModelIdentity.instance_id` (`model_id:version#deployment_id`).
- **HTTP Presentation (`backend/api/routes_v1/`)**: RBAC-protected REST endpoints with idempotency keys, correlation IDs, rate limiting, and typed Pydantic v2 schemas.

## Database Relationships

```mermaid
erDiagram
    models ||--o{ model_versions : has
    model_versions ||--o{ model_artifacts : owns
    model_artifacts ||--o{ validation_records : validated_by
    models ||--o{ deployments : deployed_as
    model_versions ||--o{ deployments : deploys
    model_artifacts ||--o{ deployments : pins
    models ||--o| model_routing : routes_to
    deployments ||--o| model_routing : active_for
    deployments ||--o{ deployment_events : logs
    deployments ||--o{ deployment_operations : tracks
```

`model_routing.model_id` is a `PRIMARY KEY`, guaranteeing at most one default active deployment per logical model in the database.

## Deployment Request Sequence

```mermaid
sequenceDiagram
    participant Client
    participant API as FastAPI Route
    participant DB as PostgreSQL 16
    participant Ctrl as DeploymentController
    participant Adm as ResourceAdmission
    participant Worker as Isolated Worker
    participant Router as DeploymentRouter

    Client->>API: POST /api/v1/deployments (Idempotency-Key)
    API->>DB: Insert PENDING deployment + operation
    API-->>Client: 202 Accepted (deployment_id, operation_id)
    Ctrl->>DB: Transition VALIDATING (short tx)
    Ctrl->>Worker: GET_HARDWARE_CAPABILITIES
    Worker-->>Ctrl: Verified hardware identity + free VRAM/RAM
    Ctrl->>DB: Resolve artifact + strict batch validation snapshot
    Ctrl->>Adm: Serialize VRAM/RAM check & reserve capacity
    Ctrl->>Worker: LOAD_MODEL (no DB tx held open)
    Worker-->>Ctrl: READY + load/warmup timings
    Ctrl->>DB: Atomic CAS update model_routing (next generation)
    Ctrl->>Router: swap_active_route() (in-memory linearization)
    Ctrl->>Router: begin_drain(old) -> wait_for_drain() -> unload(old)
    Ctrl->>Adm: Release load reservation
```

## Concurrency & Safety Rules

- **No DB transactions across long operations**: validation, activation, and event writes run in short `session_scope()` blocks; worker loading, warm-up, draining, and inference execute with zero open transactions.
- **Tracked async operations**: all background tasks are registered in `DeploymentController._tasks` with explicit deadlines, a concurrency semaphore, and graceful cancellation during shutdown.
- **Mutual exclusivity with Phase 5 bootstrap**: `deployment_manager_enabled=True` and `startup_models=[...]` are rejected at settings validation time so the two modes can never conflict.
