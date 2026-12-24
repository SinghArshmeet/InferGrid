# ADR-014: Single-Checkout SQLAlchemy Core Hot Path, Debounced API-Key Tracking, and Immutable Metadata Caching

## Status
Accepted (Phase 9.5)

## Context
Authenticated binary HTTP inference (`POST /api/v1/inference/{model_id}/binary`) plateaued at `~44–49 RPS` despite internal GPU batching capacity exceeding `550 RPS` (ResNet-18) and `315 RPS` (ResNet-50). Opt-in stage profiling proved that single-core asyncio event-loop CPU saturation (`98.7%` at `c=32`), driven by `2` DB checkouts, `12` SQLAlchemy ORM queries, `2` `COMMIT`s, unconditional `api_keys.last_used_at` updates, `2` sequential Redis Lua calls, and unguarded `INFO` `structlog` processor chains, capped throughput at `~48 RPS` and caused secondary Little's Law connection-pool saturation.

## Decision
1. **Use parameterized SQLAlchemy Core `text()` on a single pooled `AsyncConnection`** (`backend/database/repositories/inference_hot_path.py`) for live auth, live model/route/deployment/version/artifact state, and live exact-config validation evidence — eliminating `AsyncSession` hydration, redundant `list_versions(..., limit=1000)` scans, N+1 validation queries, and unnecessary `COMMIT`s on pure reads.
2. **Release the DB connection before Redis rate limiting, body reading, execution leases, dynamic batching, and GPU work.**
3. **Debounce `api_keys.last_used_at`** with an atomic conditional `UPDATE ... WHERE (last_used_at IS NULL OR last_used_at < :cutoff)` (`api_key_last_used_debounce_s=60`, configurable `0..3600`).
4. **Combine `api` and `inference` sliding-window checks** into one atomic Redis Lua script (`RedisRateLimiter.check_many`) with short-circuiting so rejected `api` calls never consume `inference` tokens.
5. **Cache strictly immutable descriptors** (`ImmutableMetadataCache`: bounded LRU+TTL, singleflight coalescing, generation-guarded stale-write rejection). Never cache mutable auth, ownership, archival, deployment, routing, or validation evidence.
6. **Keep `db_pool_pre_ping=True` and standalone `DatabaseSettings` defaults (`5+10`) intact** for backward compatibility and safety against stale remote connections; expose `db_pool_size`, `db_max_overflow`, `db_pool_pre_ping`, and `db_pool_recycle_s` on `Settings` and recommend `16+16` for high-concurrency API deployments.
7. **Keep the single runtime-owning FastAPI process intact**; do not introduce multi-process HTTP frontends or shared-memory IPC in this phase.

## Alternatives Rejected
- **Caching auth decisions / API key validity:** Rejected — introduces stale revocation, role, and disabled-user windows.
- **Caching validation pass/fail snapshots without live DB checks:** Rejected — risks serving `STANDARD` inference after a newly recorded `validated_fail` entry from another session/process.
- **Adding multi-process Uvicorn workers (`--workers 4`):** Rejected — violates the single-runtime-owning GPU worker architecture without introducing cross-process IPC orchestration.
- **Disabling `db_pool_pre_ping` globally by default:** Rejected — unsafe for remote/managed PostgreSQL (e.g., Supabase) despite `+13–27%` local throughput gain; retained as an opt-in knob paired with `pool_recycle=1800`.

## Consequences
- **Positive:** `2.3–2.45×` closed-loop throughput across all three models (`46.8–49.4 → 113–117.7 RPS`), `SQL/req` reduced `12 → 3`, `db_checkouts/req` reduced `2 → 1`, `db_pool_acquire P95 @ c=32` reduced `92.4 → 0.015 ms` (`6,150×`), open-loop `100 RPS` sustained at `99.59 goodput RPS` / `92.0 ms P99` / `0` drops.
- **Trade-off:** Single-process Python/ASGI + `multiprocessing.Pipe` IPC (`602 KB` binary frames) now bounds throughput at `~116–127 RPS`; exceeding `150–250 RPS` is a future architectural phase (shared-memory tensor transport or separated HTTP ingress workers).
