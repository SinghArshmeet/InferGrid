# Phase 6 & 6.1 Audit — Live Deployment Validation

- **Branch:** `feat/deployment-manager` (branched from `main` at `a2564dd82e374abcb614c3f79e865604793eecc1`, tag `v0.3.0-api`)
- **Migration:** `0003_deployment_management` (revises `0002_auth_rbac_ownership`; `0001` and `0002` unmodified)

## Infrastructure & Migrations (Verified Live)

- Docker Desktop `29.10.2`; `infergrid-postgres` (`postgres:16.16-alpine`, healthy, `infergrid_pgdata`), `infergrid-redis` (`redis:7.4-alpine`, healthy, `infergrid_redisdata`, auth `PONG`).
- Disposable `infergrid_test` DB migration round-trip: `upgrade head` (`15` tables, `27` constraints, `16` indexes) → `downgrade 0002_auth_rbac_ownership` (`11` tables) → `upgrade head` (`15` tables).
- Local development DB (`infergrid`) upgraded forward: `0001_initial_registry` → `0002_auth_rbac_ownership` → `0003_deployment_management (head)`.

## Defects Discovered & Fixed in Phase 6.1

1. **`deployments.backend_version` remained `"pending"` after worker load (`backend/deployments/controller.py`, `backend/database/repositories/deployment_repo.py`)**:
   During `execute_deploy()`, `device_identity` and `validated_batch_sizes` were persisted on transition to `LOADING`, but `backend_version` was omitted. Subsequent HTTP inference refreshed the validation snapshot using `"pending"` instead of `"2.15.0+cu132"`, returning `409 Conflict`. Fixed by adding `backend_version: str | None = None` to `transition_state()` and persisting `caps.backend_version`.
2. **Test/demo fixture alignment (`tests/integration/test_phase6_deployments_e2e.py`, `scripts/demo_phase6_deployments.py`)**:
   Aligned `ModelRegistryService` keyword arguments (`description`, `source_path`, `target`, `artifact`), ensured `finally` DB cleanup guards against unbound locals, added `rate_limit_*` overrides and restart-recovery timing + cleanup to the demo script.

## Live Deployment Demonstrations

| Step | CPU (`cpu`) | CUDA (`NVIDIA GeForce RTX 4060 Laptop GPU`) |
| --- | ---: | ---: |
| `deploy_v1` (HTTP `202` → `ACTIVE`) | `203.54 ms` | `2218.31 ms` |
| `load_duration_ms` | `9.5 ms` | `27.955 ms` |
| `warmup_duration_ms` | `3.581 ms` | `1475.577 ms` |
| `infer_v1_ms` (default route, `version` omitted) | `2.6535 ms` | `4.0067 ms` |
| `switch_v2` (load v2 → CAS swap → drain & stop v1) | `321.36 ms` (`v1=stopped`, `output_changed=True`) | `320.52 ms` (`v1=stopped`, `output_changed=True`) |
| `rollback` (`v2 → v1`) | `389.84 ms` (`restored_match=True`) | `314.43 ms` (`restored_match=True`) |
| `restart_recovery_ms` (fresh app + worker + reconcile) | `3915.2 ms` (`recovered_match=True`) | `4798.52 ms` (`recovered_match=True`) |
| `stop_ms` (`post_stop_http`) | `423.83 ms` (`404`) | `275.17 ms` (`404`) |

## Final Test & Coverage Results

- **Ruff format / lint / strict Mypy:** `194` files formatted, `All checks passed!`, `Success: no issues found in 108 source files`.
- **Phase 6 concurrency & reliability tests (3× consecutive runs):** `4/4 passed` each (`25.52s`, `25.81s`, `23.74s`).
- **Complete CUDA GPU suite (clean DB + Redis DB `/15`):** **`131 passed, 0 skipped, 0 failed, 1 warning in 135.75s`** — **`88.23%`** branch coverage (`>= 85.00%` passed).
- **Complete CPU-only scratch venv suite (clean DB + Redis DB `/15`):** **`127 passed, 4 skipped (CUDA-only), 0 failed, 1 warning in 107.82s`** — **`86.69%`** branch coverage (`>= 85.00%` passed).
- **Module-level Phase 6 coverage (GPU / CPU):** `__init__`, `contracts`, `exceptions`, `lifecycle` `100.00%`; `admission` `96.33%`; `routing` `91.77%`; `reconciliation` `89.77%`; `deployment_repo` `88.89%`; `health` `79.17%`; `controller` `74.58%` / `75.06%`; `routes_v1/deployments` `70.49%`; `service` `65.95%`.

## Phase 6.2 Source-Review Reliability Corrections

1. **Worker-completion-aware request draining (`WorkerClient`, `RuntimeManager`, `ExecutionLease`, `DeploymentRouter`, `routes_v1/inference.py`):** Separated caller wait (`caller_in_flight`) from actual worker execution (`exec_in_flight`). Cancelled-before-dispatch commands skip pipe transmission and release immediately; already-dispatched timeouts/cancellations return promptly while retaining their execution lease (and `max_outstanding` slot) until late worker reply or worker termination.
2. **Verified model unload (`verify_unload_model`, `DeploymentController`, `DeploymentReconciler`):** Removed silent exception suppression. Distinguishes `unloaded`, `already_absent`, and `failed`. On failure, retains provenance & draining router slot (`accepting=False`), transitions to `DEGRADED` (`desired_state=stopped`), records `deployment.unload_failed`, and never destroys a newly activated healthy deployment.
3. **Complete keyset reconciliation inventory & live op isolation (`DeploymentRepository.list_all_desired_deployments`, `DeploymentReconciler`):** Replaced `limit=200` with cursor-based `(created_at, id)` keyset pagination, aborts without stale cleanup on any DB error, and only marks incomplete operations `interrupted_by_restart` when `startup=True` (excluding live `active_operation_ids` and `active_deployment_ids`).
