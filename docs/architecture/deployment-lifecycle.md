# Deployment Lifecycle State Machine

`backend/deployments/lifecycle.py` defines the authoritative legal transitions for persisted deployments.

```mermaid
stateDiagram-v2
    [*] --> pending
    pending --> validating
    pending --> failed
    pending --> stopped
    validating --> loading
    validating --> failed
    validating --> stopped
    loading --> warming
    loading --> failed
    loading --> stopped
    warming --> ready
    warming --> failed
    warming --> stopped
    ready --> active
    ready --> draining
    ready --> stopped
    ready --> degraded
    ready --> failed
    active --> draining
    active --> degraded
    active --> recovering
    active --> failed
    active --> ready
    draining --> stopped
    draining --> ready
    draining --> degraded
    draining --> failed
    degraded --> recovering
    degraded --> draining
    degraded --> active
    degraded --> ready
    degraded --> stopped
    degraded --> failed
    recovering --> validating
    recovering --> loading
    recovering --> ready
    recovering --> active
    recovering --> degraded
    recovering --> failed
    recovering --> stopped
    failed --> validating
    failed --> recovering
    failed --> stopped
    stopped --> validating
    stopped --> recovering
    stopped --> pending
```

## Desired vs. Observed vs. Routing Eligibility

- **`desired_state`**: persistent intent stored in PostgreSQL (e.g. `active`, `ready`, `stopped`).
- **`observed_state`**: latest state verified by the runtime controller.
- **Routing eligibility**: governed by `model_routing` (authoritative DB pointer) and `DeploymentRouter` (in-memory accepting/draining state + active worker slot). An unloaded model can never be marked `active`.

## Failed Deployments

Any exception before activation triggers cleanup of:
1. Partially loaded worker slot (`rt.unload_model(identity)`).
2. Gateway provenance entry.
3. Router registration.
4. Load-time resource reservation (`admission.release()`).
5. Persistent transition to `failed` with `failure_code`, `failure_reason`, and incremented `retry_count`.
