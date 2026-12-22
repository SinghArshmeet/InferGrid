# Restart Recovery & Reconciliation

`DeploymentReconciler` brings live worker memory back in sync with PostgreSQL desired state after clean restarts, crashes, or worker failures.

```mermaid
flowchart TD
    START[Startup / Trigger reconcile] --> LOCK{Acquire exclusive _lock}
    LOCK --> FAILOPS[Mark interrupted PENDING/RUNNING operations FAILED]
    FAILOPS --> QUERY[Load desired ACTIVE/READY deployments]
    QUERY --> STALE[Unload stale worker slots not in desired set]
    STALE --> LOOP[For each desired deployment]
    LOOP --> LOADED{Already loaded?}
    LOADED -->|yes| REFRESH[Refresh validation snapshot & router entry]
    LOADED -->|no| RETRY{retry_count < max_retries?}
    RETRY -->|no| SKIP[Skip to prevent retry storm]
    RETRY -->|yes| BACKOFF[Exponential backoff -> execute_deploy]
    BACKOFF --> DONE[Restore ACTIVE routing or record failure]
```

## Failure Scenarios Covered

- **Clean restart**: reloads desired `ACTIVE`/`READY` deployments deterministically and restores `model_routing`.
- **Interrupted operations**: operations left `PENDING`/`RUNNING` across restart are transitioned to `FAILED` (`interrupted_by_restart`).
- **Missing/corrupt artifact or changed validation evidence**: fails cleanly during re-validation, increments `retry_count`, and never marks the deployment `ACTIVE`.
- **Concurrent triggers**: serialized by `self._lock` so two reconcilers never double-load the same deployment.
- **Database temporarily unavailable**: logs a warning and returns `{"skipped": True, "reason": "database_unavailable"}` without crashing.
- **Bounded retries**: exponential backoff capped at `5.0s`, stopping after `max_retries` to prevent retry storms.
- **Complete keyset inventory (Phase 6.2)**: `list_all_desired_deployments()` pages deterministically by `(created_at, id)` cursor with bounded per-page memory instead of stopping at `limit=200`. Any database error mid-pagination aborts reconciliation immediately without running stale cleanup.
- **Live operation isolation (Phase 6.2)**: `PENDING`/`RUNNING` operations are only marked `interrupted_by_restart` when `startup=True` (and never if tracked in `DeploymentController.active_operation_ids`). Deployments owned by live controller tasks are excluded from both stale cleanup and reload.
- **Verified stale unload (Phase 6.2)**: stale slots use `verify_unload_model()` and only increment `stale_instances_removed` when absence is confirmed.
