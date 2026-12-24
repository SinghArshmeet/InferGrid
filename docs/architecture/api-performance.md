# API and Database Performance Architecture (Phase 9.5)

## Request Lifecycle Comparison

### Before Phase 9.5 (`main` @ `729d5cd`)
Every authenticated `POST /api/v1/inference/{model_id}/binary` request executed:
1. `RequestCorrelationMiddleware` → `structlog` ran full processor + regex redaction chains even when `INFO` access logging was suppressed.
2. `get_current_principal` → **DB Checkout #1** (`pool_pre_ping` `SELECT 1` + `api_keys` SELECT + `users` SELECT + unconditional `UPDATE api_keys SET last_used_at` + `COMMIT`).
3. Redis Lua call #1 (`api` policy).
4. Redis Lua call #2 (`inference` policy).
5. `read_exact_binary_body` (copied body into `bytearray`, then `bytes(buf)` — 2× allocation for 602 KB).
6. `_execute_admitted_inference` → **DB Checkout #2** (`pool_pre_ping` `SELECT 1` + `models` + `model_routing` + `deployments` + `list_versions(..., limit=1000)` + redundant `get_version_by_id` ×2 + `list_artifacts_for_version` ×2 + N+1 `list_validation_records` + `COMMIT`).
7. Runtime provenance, eligibility check, execution lease, dynamic batching scheduler, isolated worker IPC, GPU execution, binary response.

Total DB work per request: **2 checkouts, 12 ORM SQL statements, 2 `COMMIT`s, 2 `SELECT 1` pre-pings, 1 hot-row `UPDATE`**, saturating **100% of the single Python/Uvicorn event-loop CPU core at ~48 RPS**.

### After Phase 9.5 (`feat/api-performance`)
1. **Guarded Access Logging:** `RequestCorrelationMiddleware` checks `logger.isEnabledFor(logging.INFO)` before constructing processor/redaction chains.
2. **Single Pooled SQLAlchemy Core Checkout** ([inference_hot_path.py](../../backend/database/repositories/inference_hot_path.py)):
   - Uses parameterized SQLAlchemy Core `text()` on `AsyncConnection` (zero `AsyncSession`, zero ORM hydration, zero `autoflush`, zero `COMMIT` on read-only paths).
   - **Query 1 (Auth JOIN):** `api_keys JOIN users` (or single `users` PK query for JWT). Constant-time digest verification, live `revoked_at`, `expires_at`, `is_active`, `role`, and `scopes` enforced on every request.
   - **Debounced Conditional `last_used_at`:** Only issues `UPDATE api_keys SET last_used_at = :now WHERE id = :key_id AND (last_used_at IS NULL OR last_used_at < :cutoff)` when `last_used_at` is `NULL` or older than `api_key_last_used_debounce_s` (default `60s`; `0` disables debouncing). Commits immediately only when a row was actually updated.
   - **Query 2 (Live Context JOIN):** `models LEFT JOIN model_routing/deployments LEFT JOIN model_versions LEFT JOIN model_artifacts` in one round-trip, checking live ownership, visibility, archival, deployment observed state, version status, and artifact identity.
   - **Query 3 (Live Exact-Config Validation):** Single exact-config query against `ix_validation_records_lookup` returning strictly `(batch_size, validation_status)`. Any newly inserted `validated_fail` record blocks `STANDARD` inference immediately (`HTTP 409`).
   - Releases the DB connection **before** Redis rate limiting, body reading, lease acquisition, scheduling, and GPU work.
3. **Single-Round-Trip Atomic Redis Limiter** (`RedisRateLimiter.check_many`):
   - Evaluates `api` and `inference` sliding windows in one Lua script (`_MULTI_SLIDING_WINDOW_LUA`), short-circuiting without consuming an `inference` token when `api` rejects.
   - Uses process-scoped prefix + monotonic counter (`itertools.count`) instead of per-request `os.urandom` syscalls.
4. **Immutable Metadata Cache** ([metadata_cache.py](../../backend/services/metadata_cache.py)):
   - Bounded LRU+TTL cache with singleflight request coalescing and generation-guarded stale-write rejection.
   - Caches **strictly immutable** descriptors (`version`, `framework`, `input_schema`, `output_schema`, `artifact_format`, `sha256_digest`, `size_bytes`) keyed by `(version_id, artifact_id, sha256_digest)`.
   - Invalidated explicitly on artifact upload and version archival.
   - **Never** caches auth decisions, API key status, user active/role/scope flags, model ownership/visibility/archival, deployment state, routing pointers, or validation eligibility.
5. **Single-Chunk Binary Body Fast Path:** `read_exact_binary_body` avoids `bytearray` + `bytes(buf)` double-copying when the body arrives in a single ASGI message, and caches the NumPy module reference at import time.
6. **ORM Fallback:** Preserved cleanly in [inference.py](../../backend/api/routes_v1/inference.py) (with targeted `get_version` / `get_version_by_id` instead of `list_versions(..., limit=1000)`) for unit mocks and explicit version-only selectors without `deployment_id`.

## Opt-In Request-Stage Profiling
Disabled by default (`INFERGRID_REQUEST_PROFILING_ENABLED=false`). When enabled ([profiling.py](../../backend/core/profiling.py)):
- Records credential-free per-stage timings into a bounded ring buffer (`max_samples=4096`).
- Attaches SQLAlchemy `before_cursor_execute` / `after_cursor_execute` timing hooks without recording bound parameters or secrets.
- Tracks `EventLoopLagMonitor` scheduling lag (10 ms interval) to separate true DB/Redis latency from event-loop saturation.
- Measured overhead in controlled A/B testing (`ab_test_c64.py`): `< 0.5%` at `c=16..64`.

## Configuration Controls
- `INFERGRID_API_KEY_LAST_USED_DEBOUNCE_S` (default `60`, range `0..3600`)
- `INFERGRID_METADATA_CACHE_ENABLED` (default `true`)
- `INFERGRID_METADATA_CACHE_MAX_ENTRIES` (default `512`)
- `INFERGRID_METADATA_CACHE_TTL_S` (default `300.0`)
- `INFERGRID_DB_POOL_PRE_PING` (default `true`; safe default for remote/managed Postgres)
- `INFERGRID_DB_POOL_RECYCLE_S` (default `1800`)
- `INFERGRID_DB_POOL_SIZE` / `INFERGRID_DB_MAX_OVERFLOW` / `INFERGRID_DB_POOL_TIMEOUT_S` (recommended `16` / `16` for high-concurrency API servers; standalone `DatabaseSettings` keeps conservative `5` / `10` defaults)
