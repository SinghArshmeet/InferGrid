# Inference Routing, Draining & Rollback

## Routing Modes

`POST /api/v1/inference/{model_id}` supports three routing modes:

1. **Explicit `deployment_id`**: routes strictly to that deployment's isolated worker slot (`model_id:version#deployment_id`). Two deployments of the same version with distinct artifacts or precision settings never collide.
2. **Omitted `version`**: resolves the default active deployment from `model_routing` and acquires an in-flight slot on `DeploymentRouter`.
3. **Explicit `version`**: prefers the active deployment matching that version when deployment-managed, and falls back to Phase 5 `LoadedModelProvenance` for standalone direct runtime setups.

## Atomic Activation

```mermaid
flowchart LR
    V1[v1 ACTIVE serving] --> PREP[Validate, load & warm v2]
    PREP -->|fail| KEEP[v1 remains ACTIVE; v2 FAILED & cleaned up]
    PREP -->|ok| CAS[DB tx: lock model_routing, check generation, swap pointer]
    CAS --> MEM[In-memory swap_active_route]
    MEM --> DRAIN[v1 DRAINING: reject new, finish admitted]
    DRAIN --> STOP[v1 STOPPED & unloaded]
```

Two sequential linearization points guarantee transparency: PostgreSQL commits the new `model_routing` generation first, then `DeploymentRouter.swap_active_route()` redirects new traffic immediately. If the in-memory swap fails, the deployment is marked `DEGRADED` for reconciliation.

## Graceful Request Draining

```mermaid
sequenceDiagram
    participant New as New Request
    participant Old as Admitted Request
    participant Router as DeploymentRouter
    participant Worker as Worker Slot

    Old->>Router: acquire_slot(v1) [in_flight=1]
    Router->>Router: begin_drain(v1) [draining=true, accepting=false]
    New->>Router: acquire_slot(v1)
    Router-->>New: 503 deployment_draining
    Old->>Worker: async_infer() completes
    Old->>Router: release_slot(v1) [in_flight=0, set drain_event]
    Router->>Worker: unload_model(v1)
```

If active work does not finish before `drain_timeout_s`, `wait_for_drain()` returns `False`, the deployment transitions to `DEGRADED`, and **worker resources are retained safely** rather than torn down underneath running inference.

## Rollback

```mermaid
flowchart TD
    REQ[POST /deployments/{src}/rollback] --> CHECK[Verify same model, ownership, distinct target]
    CHECK --> REVAL[Re-validate artifact, SHA-256, hardware & precision evidence]
    REVAL -->|fail| PRESERVE[Preserve current active deployment]
    REVAL -->|ok| ACT[Follow identical atomic activation pipeline]
    ACT --> AUDIT[Record source, target, actor, reason & outcome]
```
