# ADR-011: Two-Step Atomic Activation with CAS and Compensation

- **Status:** Accepted (Phase 6)
- **Context:** PostgreSQL state and GPU worker memory live in separate failure domains and cannot participate in a single ACID transaction.
- **Decision:** Use a two-step activation protocol:
  1. Prepare (validate, resource-admit, load, warm) the candidate deployment under an isolated `instance_id` while the active deployment continues serving.
  2. Linearize in PostgreSQL via `SELECT ... FOR UPDATE` on `model_routing` with an optimistic `expected_generation` CAS check, incrementing `activation_generation`.
  3. Immediately swap the in-memory pointer in `DeploymentRouter.swap_active_route()`, moving the old deployment to `DRAINING` before unloading.
  4. On failure between step 2 and step 3, mark the deployment `DEGRADED` so reconciliation flags the divergence explicitly.
- **Consequences:** Concurrent activations serialize deterministically; failed upgrades leave the active model untouched; hardware limits are respected (no silent unloading to make room).
