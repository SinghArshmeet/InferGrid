# Phase 6 Learning Guide: Persistent Deployment Orchestration

This guide explains the backend systems and concurrency concepts implemented in Phase 6 using InferGrid's real code as examples.

## Core Concepts

1. **Finite State Machines (`backend/deployments/lifecycle.py`)**:
   Instead of letting any endpoint write arbitrary strings into `observed_state`, `ALLOWED_DEPLOYMENT_TRANSITIONS` defines every legal edge. Trying to jump `pending -> active` fails immediately with `invalid_deployment_transition`.
2. **Desired vs. Observed State**:
   `desired_state` records *operator intent* in PostgreSQL (`active`, `stopped`); `observed_state` records *runtime reality* (`loading`, `ready`, `degraded`). Reconciliation continuously drives observed state toward desired state.
3. **Idempotency (`compute_request_fingerprint` + `deployment_operations.idempotency_key`)**:
   Clients retry HTTP requests after network timeouts. Replaying the same `Idempotency-Key` with the same canonical SHA-256 request fingerprint returns the existing operation (`202`, `replayed=true`); reusing the key with a *different* payload returns `409 Conflict`.
4. **Atomicity & Linearization Points (`atomic_activate_route`)**:
   We cannot atomically commit PostgreSQL and GPU VRAM together. Instead we prepare v2 first, commit the `model_routing` pointer under `SELECT ... FOR UPDATE`, and immediately swap the in-memory route. The exact moment traffic switches is the *linearization point*.
5. **Optimistic Concurrency Control / Compare-and-Swap (`expected_generation`)**:
   Passing `expected_generation` ensures an activation only succeeds if no competing operator bumped `activation_generation` since you read it.
6. **Eventual Consistency & Reconciliation (`DeploymentReconciler`)**:
   After a crash or restart, database intent and worker memory disagree. The reconciler closes interrupted operations, removes stale worker slots, and reloads desired deployments with bounded exponential backoff.
7. **Graceful Draining & Fault Tolerance (`DeploymentRouter`)**:
   `begin_drain()` stops new admissions while tracking `in_flight` slots on an `asyncio.Event`. If active requests exceed `drain_timeout_s`, InferGrid marks the deployment `DEGRADED` and **retains** worker memory rather than crashing in-flight GPU work.
8. **GPU Resource Ownership (`ResourceAdmissionController`)**:
   Under `asyncio.Lock`, concurrent loads reserve conservative estimated VRAM (architecture baseline + batch factor + headroom) before hitting the worker, preventing two simultaneous loads from both spending the same free VRAM.

## Interview Questions & Concise Answers

- **Q: Why not hold a PostgreSQL transaction open while loading PyTorch weights?**
  A: Holding row locks and pooled connections open for seconds starves unrelated API traffic, causes lock timeouts, and risks leaving dangling locks if the worker hangs. Use short DB transactions before and after the slow load.
- **Q: What is the difference between a caller timing out and GPU work finishing?**
  A: Cancelling an `asyncio.Future` stops waiting on the HTTP side, but an already-launched CUDA kernel continues executing on the GPU until completion. Unloading weights before kernel completion risks memory corruption or crashes.
- **Q: Why does `model_routing` use `model_id` as its `PRIMARY KEY`?**
  A: To enforce the invariant "at most one default active deployment per model" inside PostgreSQL itself—not merely in application code where races could insert duplicates.
- **Q: How do you prevent two deployments of the same model version from overwriting each other?**
  A: Include a unique `instance_id` (the deployment UUID) in `ModelIdentity.key` (`model:version#deployment_id`) while preserving `model:version` when omitted for backward compatibility.
- **Q: Why require `device_hardware_identity` for STANDARD CUDA deployments?**
  A: FP16/FP32 numerical tolerances vary across GPU architectures (Tensor Cores, cuDNN kernels, driver versions). Omitting hardware identity would silently accept validation evidence recorded on a different GPU.
