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
2. **Single Pooled Checkout with Single-SQL `asyncpg` Autocommit Fast Path** ([inference_hot_path.py](../../backend/database/repositories/inference_hot_path.py)):
   - **Primary PostgreSQL fast path (`authenticate_and_fetch_context_pg`):** Executes **one** parameterized `asyncpg.fetchrow` autocommit query per steady-state request directly on the pooled `driver_connection` (zero `BEGIN`/`ROLLBACK` round-trips, zero `AsyncSession`, zero ORM hydration, zero `autoflush`, zero `COMMIT` on read-only requests).
     - Joins `api_keys JOIN users` (or `users` PK for JWT) with `LEFT JOIN models/model_routing/deployments/model_versions/model_artifacts` and a correlated `validation_records` `array_agg` subquery matching the exact hardware/backend/precision/policy.
     - **Strict error & security precedence preserved:** constant-time API key digest check, live `revoked_at`, `expires_at`, `is_active`, `role`, `scopes`, and `post_auth_check` (`413`/`400`) all execute **before** any model/deployment/validation columns are inspected or returned.
     - **Debounced Conditional `last_used_at`:** Issues an autocommit conditional `UPDATE api_keys SET last_used_at = $2 WHERE id = $1 AND (last_used_at IS NULL OR last_used_at < $3)` only when `last_used_at` is `NULL` or older than `api_key_last_used_debounce_s` (default `60s`; `0` disables debouncing).
     - **Live Exact-Config Validation:** `build_validation_snapshot_from_entries` rebuilds the validation snapshot live from the folded `validation_entries` array on every request (fail-overrides-pass; blank CUDA `device_identity` always yields empty eligibility). Any newly inserted `validated_fail` record blocks `STANDARD` inference immediately (`HTTP 409`).
     - **Skip Unchanged Provenance Updates:** `InferenceGatewayService.update_validation_snapshot` skips `replace()` and the `RuntimeManager` lock when the snapshot already matches the stored provenance snapshot.
   - **SQLAlchemy Core fallback:** Cleanly retained for non-`asyncpg` drivers, transactional connections, or unit mocks (`authenticate_api_key_core` / `authenticate_jwt_core` / `fetch_active_or_deployed_context_core` / `fetch_exact_validation_snapshot_core`), sharing `_decode_json_field` and `_build_descriptor_from_row` (including when `metadata_cache=None`).
   - Releases the DB connection **before** Redis rate limiting, body reading, lease acquisition, scheduling, and GPU work.
   - **Rate-Limiting Execution Order (Fixed Post-`da51eb1`):** `_admit_with_fallback` splits authentication/prefetch (`_core_authenticate_and_prefetch`) from admission validation (`_core_validate_and_finalize_context`):
     1. Live authentication (`401` immediately, no rate-limit consumption).
     2. DB connection released **before** Redis network I/O.
     3. Missing `INFERENCE_EXECUTE` (`viewer`): consumes `api` only, then raises `403` (matching `get_current_principal` fallback parity).
     4. Authorized callers: single atomic `enforce_rate_limits_many([("api", ...), ("inference", ...)])` Lua round-trip **before** `post_auth_check` and **before** any `404`/`409`/`403`/`503`/`400` model/deployment/artifact validation (`429` skips metadata caching, JSON decoding, and validation completely; Redis outage fails closed with `503`).
     5. Non-`asyncpg` Core fallback (`used_combined=False`) opens a second short-lived connection strictly after rate limiting passes.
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
