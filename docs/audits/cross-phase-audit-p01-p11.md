# Cross-Phase Architecture, Correctness & Reliability Audit (Phases 1–11.2.1)

**Audit phase:** Phase 11.2.2  
**Branch / Base:** `feat/cuda-kernels` (resumed from `2f23357`)  
**Scope:** End-to-end inspection of `backend/`, `engine/`, `engine/native/`, `native/`, `benchmarks/`, `evaluation/`, `scripts/`, `tests/`, `docs/`, migrations, CI workflows, and dependency locking.  
**Policy:** Audit plus minimal, backward-compatible P0/P1 corrections only. No new features, no speculative rewrites, no Phase 11.3 work.

---

## 1. Executive Verdict

No active security breach or data corruption in historical artifacts was found. However, **direct source inspection and deterministic reproduction confirmed six concrete P1 defects** (logging traceback redaction order, HTTP internal error-message forwarding, auth response `Cache-Control: no-store`, production OpenAPI/docs exposure, `ImmutableMetadataCache.get_or_load()` generation-blind singleflight coalescing, `DynamicBatchScheduler` cleanup leaks across three failure modes, and `PreprocessWorkspace` cross-thread output ownership mix-up + non-default stream ordering). All confirmed P1 defects have been minimally corrected with deterministic before/after regression evidence and verified across Compute Sanitizer (4 tools), focused tests (3× consecutive), and a 10-minute bounded mixed-workload soak (`61,961` requests, `0` errors).

---

## 2. Package Dependency Map & Architecture Direction

Static AST import analysis across `backend/`, `engine/`, `benchmarks/`, and `evaluation/`:

- **Wrong-direction cross-layer imports:** **NONE** (`engine/` never imports `backend/`, `benchmarks/`, or `evaluation/`; `backend/` never imports `benchmarks/` or `evaluation/`).
- **2-node package cycles observed (P3 maintainability debt — non-fatal, resolved via `TYPE_CHECKING` / lazy imports):**
  - `backend.auth ↔ backend.database`
  - `backend.database ↔ backend.deployments`
  - `backend.database ↔ backend.services`
  - `backend.registry ↔ backend.storage`
  - `engine.backends ↔ engine.onnx`
  - `engine.batching ↔ engine.runtime`
  - `engine.contracts ↔ engine.runtime`
  - `engine.runtime ↔ engine.workers`
- **Declared runtime dependencies (`pyproject.toml`):** all 12 runtime dependencies verified actively used (`asyncpg` via SQLAlchemy URL `postgresql+asyncpg://`, `python-multipart` via FastAPI multipart upload routes); zero dead runtime dependencies.
- **Configuration default alignment:** `backend/core/config.py` sets `max_inference_bytes=16 MiB` vs `max_http_inference_bytes=32 MiB` (intentional envelope headroom) and `db_pool_size: int | None = None` falling back cleanly to `backend/database/configuration.py` (`db_pool_size=5`, `max_overflow=10`, `pool_timeout_s=30.0`, `pre_ping=True`, `db_echo=False`).

```mermaid
flowchart LR
  subgraph Client["HTTP Client"]
    C["JWT / API Key + Binary or JSON Tensor"]
  end
  subgraph API["FastAPI Control Plane (backend/)"]
    MW["Correlation + Size Limit Middleware"]
    INF["routes_v1/inference.py"]
    HP["inference_hot_path.py (1 SQL / Core)"]
    MC["ImmutableMetadataCache (LRU+TTL)"]
    RL["Redis Lua check_many (api + inference)"]
    DEP["DeploymentRouter / ExecutionLease"]
  end
  subgraph RT["Inference Runtime (engine/)"]
    RM["RuntimeManager"]
    SCH["DynamicBatchScheduler"]
    MEM["GpuMemory + Reservation Authority"]
    WC["WorkerClient (Binary IPC)"]
  end
  subgraph WK["Spawn-Isolated Worker Process"]
    WP["Worker Process (single GPU owner)"]
    PT["PyTorch CUDA/CPU"]
    ORT["ONNX Runtime CUDA/CPU"]
    TRT["TensorRT 11.5 (trt_manifest_v2)"]
  end
  C --> MW --> INF
  INF --> HP
  HP <--> MC
  HP --> PG[("PostgreSQL 16")]
  INF --> RL --> RD[("Redis 7")]
  INF --> DEP --> RM
  RM --> SCH --> MEM --> WC --> WP
  WP --> PT
  WP --> ORT
  WP --> TRT
```

### End-to-End Inference Request Lifecycle

```mermaid
sequenceDiagram
  participant Client
  participant MW as ASGI Middleware
  participant Inf as inference.py
  participant PG as PostgreSQL 16
  participant Redis as Redis 7
  participant Router as DeploymentRouter
  participant Sched as DynamicBatchScheduler
  participant Worker as Spawn Worker (GPU)

  Client->>MW: POST /api/v1/inference/{model_id}/binary
  MW->>Inf: Request-ID bound, Content-Length + stream size checked
  Inf->>PG: 1 pooled checkout (autocommit Core SQL: auth + model + route + validation)
  PG-->>Inf: Principal + immutable descriptor + live mutable flags (connection released!)
  Inf->>Redis: Single Lua check_many(api, inference)
  Redis-->>Inf: Allow / 429 Retry-After (fail-closed on inference)
  Inf->>Inf: Validate headers, read exact binary body, finite check, eligibility check
  Inf->>Router: Acquire ExecutionLease
  Inf->>Sched: Enqueue request with on_execution_complete callback
  Sched->>Sched: Reserve workspace atomically, create task + done-callback guard
  Sched->>Worker: Merged batch via binary IPC
  Worker-->>Sched: Output logits + timings + physical completion
  Sched-->>Inf: Split slice to caller future
  Inf-->>Client: Binary octet-stream or JSON + X-Request-ID
  Worker--)Router: Release ExecutionLease exactly once (even on caller timeout)
```

---

## 3. Cache Inventory & Invalidation Rules

| Cache / Store | Location | Contents | Bounds / TTL | Invalidation / Freshness | Safety Boundary |
|---|---|---|---|---|---|
| `ImmutableMetadataCache` | `backend/services/metadata_cache.py` | Immutable descriptors (`version_id`, `version`, `framework`, schemas, `artifact_id`, `format`, `sha256`, `size_bytes`) | LRU `max_entries=512`, `ttl_s=300` | Global `_generation` bump on `invalidate_key`, `invalidate_version`, `clear`; post-fix `_inflight` keyed by `(gen, fut)` | **Never** caches auth, revocation, ownership, archival, routing, or validation failures |
| `Settings` (`@lru_cache`) | `backend/core/config.py` | Environment config | `maxsize=1` | `clear_settings_cache()` in tests | Process-lifetime immutable config |
| `GpuMemorySnapshot` cache | `engine/runtime/manager.py` | Last worker VRAM telemetry snapshot | `1` snapshot, `snapshot_max_age_ms=5000` | Refreshed on age / explicit `refresh=True`; invalidated on worker restart | Missing telemetry enforces conservative admission (no unrestricted batching) |
| `ModelMemoryProfileStore` | `engine/memory/profiles.py` | Measured per-model memory footprints | `max_entries=256` | Bounded LRU | Advisory footprint paired with live free-memory check |
| TensorRT engine & timing cache | `engine/tensorrt/cache.py` | Compiled `.engine`, `.manifest.json`, `.timing.cache` | Disk-backed | Atomic no-overwrite sidecar publish + `trt_manifest_v2` HMAC verification | Unsigned `trt_manifest_v1` rejected loudly (verified live in Phase 11.2.2) |
| Redis sliding-window state | `backend/rate_limiting/limiter.py` | Rate-limit counters (ZSETs) | 60s window TTL | Automatic expiry | `login`, `inference`, `artifact_upload` fail-closed on Redis outage |

**Production call-path check:** `backend/database/repositories/inference_hot_path.py` calls `metadata_cache.get()` and `put()` directly — **not** `get_or_load()`. Live auth, API-key revocation, user disabled flags, RBAC, model archival, deployment state, and exact-config validation evidence are always fetched fresh from PostgreSQL. Fixing `get_or_load()` protects all future callers and removes misleading `cache_hit=True` returns after invalidation.

---

## 4. Confirmed vs Refuted Defects & P0–P3 Classification

| ID | Sev | Area | Defect / Finding | Status | Evidence |
|---|---|---|---|---|---|
| **F-01** | **P1** | `backend/core/logging.py` | `_redact_sensitive_data` ran *before* `StackInfoRenderer` / `format_exc_info`, leaking synthetic secrets in formatted tracebacks; only scrubbed `Bearer` tokens | **Fixed** | Repro confirmed `exception field leaks synthetic secret? True`; fixed processor order + added DSN, JWT, `ig_live_`/`ig_test_`, `igr_` refresh-token, and inline `key=value` scrubbing. Verified in `test_logging_redacts_secrets_inside_formatted_exceptions_and_console` (JSON & console). |
| **F-02** | **P1** | `engine/batching/scheduler.py` | Three cleanup-leak paths: (A) task cancelled before coroutine startup, (B) exception during merged tensor/payload construction before `try...finally`, (C) `self._loop is None` / `create_task()` failure after `_select_next_batch()` already reserved memory & incremented `in_flight_batches` | **Fixed** | Repro confirmed all 3 leaked `in_flight=1, outstanding=1, caller_done=False, mem_released=0, exec_cb=0`. Fixed with `step_once()` `try/except`, pre-entry done-callback, and moving construction inside `try...finally`. Verified across 3× consecutive runs (`in_flight=0, outstanding=0, released=1, exec_cb=1`). |
| **F-03** | **P1** | `native/cuda/preprocess.cu`, `module.cpp`, `engine/native/preprocess.py` | Per-method mutex prevented torn writes but did **not** enforce request-level output ownership: Thread A could silently read Thread B's overwritten output (`R=1.9920` instead of `R=-1.9467`); `copy_output_to_torch_tensor()` did not sync a non-default PyTorch CUDA stream before D2D copy | **Fixed** | Repro confirmed `MIXED_UP=True`. Added monotonic `output_generation` token + optional `expected_generation` verification under mutex (returns structured `EngineError` on mismatch) + `torch.cuda.current_stream(dst_dev_idx).synchronize()`. Verified via Python thread-barrier test, non-default stream test, and all 4 Compute Sanitizer tools (`0 errors / 0 leaks / 0 hazards`). |
| **F-04** | **P1** | `backend/api/routes_v1/inference.py` | Forwarded raw `EngineError.message` to HTTP clients for every code except `BACKEND_ERROR` | **Fixed** | Added `_SAFE_ENGINE_ERROR_MESSAGES` for `BACKEND_ERROR`, `OUT_OF_MEMORY`, `WORKER_UNAVAILABLE`, `SCHEDULER_UNAVAILABLE`, `REQUEST_TIMEOUT`, and `MODEL_NOT_READY`. |
| **F-05** | **P1** | `backend/services/metadata_cache.py` | `get_or_load()` rejected stale writes to `_entries` but allowed new post-invalidation callers to coalesce onto stale-generation in-flight futures and reported `cache_hit=True` | **Fixed** | Repro confirmed `waiter2 got stale? True, hit=True`. Keyed `_inflight` by `(gen, fut)` and return `hit=False` if generation advanced mid-flight. Verified in `test_metadata_cache_generation_isolated_inflight_after_invalidation`. |
| **F-06** | **P1** | `backend/api/app.py`, `auth.py`, `api_keys.py` | `/docs`, `/redoc`, and `openapi.json` enabled unconditionally in `production`; token/key-issuing auth endpoints omitted `Cache-Control: no-store` / `Pragma: no-cache` | **Fixed** | Disabled OpenAPI/docs when `environment == PRODUCTION` (verified `404` via `TestClient`); added `Cache-Control: no-store` & `Pragma: no-cache` on `/auth/login`, `/auth/refresh`, `/auth/me`, and `POST /api-keys` (verified live over HTTP in soak). |
| **F-07** | **P2** | `scripts/bench_phase10_three_backend.py` | Legacy historical benchmark script still emits `trt_manifest_v1` fixtures rejected by Phase 10.2 `trt_manifest_v2` HMAC trust gate | **Documented** | Live test raised `Unsupported TensorRT manifest schema 'trt_manifest_v1' (expected 'trt_manifest_v2')` — positive security behavior, script needs v2 signing if re-run. |
| **F-08** | **P2** | `.github/workflows/ci.yml` | No dedicated secret-scanning step (e.g., Gitleaks) in CI | **Documented** | Recommended addition in remediation roadmap. |
| **F-09** | **P2** | `backend/api/routes_v1/inference.py` (fallback path) | Non-Core ORM fallback path checks `INFERENCE_EXECUTE` before `rate_limit` (omits `api` policy charge on 403 unlike Core fast path) | **Documented** | Core fast path enforces consistent order; align fallback path if unit mocks ever evolve. |
| **F-10** | **P2** | `backend/database/configuration.py` | `DatabaseSettings.db_echo` defaults safely to `False` and is not wired from `Settings`, but lacks an explicit production validator prohibiting `INFERGRID_DB_ECHO=true` | **Documented** | Low live risk because API defaults `False`, worth adding explicit guard. |
| **F-11** | **P3** | `docs/decisions/` | Duplicate ADR numbers: `ADR-008` (`authentication` & `dynamic-batching-scheduler`) and `ADR-009` (`rate-limiting` & `binary-tensor-transport`) | **Documented** | Do not rename without updating links; avoid further collisions (`ADR-016+`). |
| **F-12** | **P3** | Package cycles | 8 bidirectional 2-node package import pairs across `backend/` and `engine/` | **Documented** | Zero wrong-direction violations; safe at runtime via lazy/type-only imports. |
| **F-13** | **P3** | Native C++ tooling | `ncu` (Nsight Compute) gated by Windows host `ERR_NVGPUCTRPERM`; `gitleaks`, `trufflehog`, `bandit`, `semgrep`, `pip-audit` not pre-installed locally | **Documented** | Did not modify Windows security settings; ran local regex secret scan across tracked files + git history. |

---

## 5. Cross-Backend Numerical & Trust Verification

- **Live `ONNXRuntimeBackend` CUDA paired numerical check vs PyTorch CPU FP32 (`TF32=False`, `CUDAExecutionProvider` verified active):**
  - `resnet18` (`EXHAUSTIVE`): `BS=1..16` all **`combined_v1=True`**, `maxAbs=4.29e-6..7.39e-6`, `top1=1.000`.
  - `resnet50` (`EXHAUSTIVE`): **`BS=1` reproduced `combined_v1=False`** (`maxAbs=3.725e-4`, `rmse=6.599e-5`, `top1=1.000`), `BS=2` borderline (`maxAbs=4.044e-4`), `BS=4..16` pass (`3.70e-6..4.65e-6`, `combined_v1=True`) — confirming the Phase 9.1 diagnostic-only restriction at `BS=1,2` remains scientifically justified and enforced.
  - `resnet50` (`DEFAULT`): emits cuDNN `Fallback mode` warning; `BS=16` `maxAbs=3.815e-6`, `combined_v1=True`.
  - *Negative observation (positive proof of safety):* bare `ort.InferenceSession` without preloaded `libcurand.so.10` silently fell back to `CPUExecutionProvider`; `ONNXRuntimeBackend` properly preloads CUDA libs and refuses silent CPU fallback.
- **TensorRT trust boundary:**
  - Verified live that unsigned legacy `trt_manifest_v1` manifests on disk are **strictly rejected** by `verify_bytes_before_deserialize()` (`BACKEND_ERROR: Unsupported TensorRT manifest schema 'trt_manifest_v1' (expected 'trt_manifest_v2')`).
- **Eligibility & silent fallback checks (source-verified):**
  - `engine/backends/onnxruntime.py` rejects missing/inactive `CUDAExecutionProvider` and checks graph node assignments against `_ALLOWED_CPU_METADATA_OPS`.
  - `engine/backends/tensorrt.py` verifies signed manifest metadata, SHA-256, zero custom plugins, TRT version, and compute capability before `deserialize_cuda_engine()`.
  - Phase 2.5 tolerances and Phase 9.1 `resnet50_onnxruntime` diagnostic-only restrictions remain intact.

### 14-Scenario Failure & Recovery Test Traceability

| Scenario | Verified Automated Test(s) |
|---|---|
| Worker crash during inference | `test_unexpected_worker_crash_and_explicit_restart`, `test_cpu_worker_crash_during_aggregate_batch_releases_leases`, `test_trt_worker_crash_restart_and_recovery` |
| Worker restart | `test_worker_startup_failure_and_repeated_restarts`, `test_startup_model_loading_and_inference_across_restart` |
| Request cancellation during batching | `test_cancellation_before_and_after_dispatch_and_lease_conservation`, `test_scheduler_cleanup_on_prestart_cancel_construction_error_and_create_task_fail` |
| Aggregate execution timeout | `test_aggregate_timeout_preserves_execution_lease_until_late_worker_reply`, `test_all_callers_timeout_then_worker_crashes_releases_leases_once` |
| PostgreSQL pool exhaustion | `test_pool_exhaustion_and_no_connection_leak`, `test_auth_session_release_constrained_pool_gpu_barrier_and_503_recovery` |
| Redis unavailability | `test_redis_unavailable_returns_503_and_no_db_leak`, `test_check_many_edge_cases_and_redis_error` |
| Invalid or expired authentication | `test_phase5_disabled_user_expired_key_and_edge_errors`, `test_expired_refresh_token_returns_promptly` |
| Missing or corrupt artifacts | `test_startup_fails_cleanly_on_invalid_config_missing_and_corrupt_artifact`, `test_imagenet_v2_manifest_detects_corrupted_images` |
| Simulated CUDA OOM | `test_cuda_backend_and_worker_oom_recovery_with_unaffected_model`, `test_fault_injected_oom_in_load_warmup_and_infer`, `test_aggregate_batch_oom_preserves_callbacks_and_sibling_model` |
| Invalid tensor dimensions | `test_phase5_api_e2e` / live `422 invalid_shape` verified during soak |
| Concurrent activation and stop | `test_activation_vs_stop_independent_sessions_no_deadlock` |
| Shutdown with outstanding requests | `test_forced_shutdown_during_blocked_execution_resolves_all_futures_and_leases`, `test_queue_saturation_recovery_and_shutdown_during_load` |
| Late worker replies | `test_fix1_cancellation_during_execution_retains_hook_until_late_reply`, `test_pre_dispatch_cancel_timeout_late_reply_and_worker_restart_release` |
| Duplicate completion callbacks | `test_fix1_duplicate_completion_and_shutdown_release_all` |

---

## 6. Bounded Reliability Soak (10 Minutes, Live PG16 + Redis 7)

*Duration note:* Consolidated Spec 2 §9 requested ~10 minutes (executed **`600.0 s`**); Spec 1 §5 requested ≥15 minutes — explicitly noted here as a 5-minute delta rather than overclaiming 15 minutes.

Measured against the **corrected code** on disposable DB `infergrid_p1122_soak` and Redis `/11` (`deployment_manager_enabled=True`, `batching_enabled=True`, `memory_management_enabled=True`, PyTorch ResNet-18 CUDA FP32, alternating `c=1, 8, 16, 32` across `29` windows / `600.0 s`, with client cancellations + invalid shape requests every 5th cycle and full stop+reload cycles at cycles `6, 12, 18, 24`):

- **Requests:** **`61,961` OK / `0` errors** across all 29 windows.
- **Server RSS:** `751.62 MiB` (cold) → `783.19 MiB` (warm c#1) → `784.57 MiB` (post-stop).
- **Worker child RSS:** `734.04 MiB` (pre-CUDA) → `1642.96 MiB` (warm c#1) → `1641.82 MiB` (post-stop — zero monotonic drift).
- **Device VRAM (NVML):** `1475.15–1483.68 MiB` across all 29 snapshots (`8.53 MiB` total spread!).
- **Open FDs:** `21` (cold) → `33` (`c=1`) ↔ `64` (`c=32`) → `33` (post-stop).
- **Threads:** `23` (cold) → `24` (`c=1`) ↔ `35` (`c=32`) → `24` (post-stop).
- **PostgreSQL connections:** steady `5` across all 29 active cycles (`pool_size=5`, all idle post-stop).
- **Post-stop steady state:** `loaded_models=0`, `queue_depth=0`, `active_reservations=0`.
- **Throughput stability (`c=16`):** `136.8 rps` (c#3) → `136.0` (c#7) → `137.6` (c#11) → `135.2` (c#15) → `134.0` (c#19) → `133.5` (c#23) → `135.2` (c#27).

---

## 7. Verification Evidence Summary

- **Compute Sanitizer (4 tools on rebuilt `./native/build/test_preprocess_cpp`, `sm_89`):** `memcheck --leak-check full` (`0 bytes leaked`, `0 errors`), `racecheck` (`0 hazards`), `initcheck` (`0 errors`), `synccheck` (`0 errors`).
- **Ruff format & lint:** `352 files already formatted`, `All checks passed!`.
- **Strict Mypy:** `Success: no issues found in 159 source files`.
- **Focused Phase 11.2.2 regressions (3× consecutive):** `45 passed` × 3 (`6.22s`, `6.49s`, `6.14s`).
- **Alembic migration round-trip (disposable DB):** `upgrade head` (`0001→0003`) → `downgrade base` → `upgrade head` (`15` tables verified).
- **Isolated CPU-only suite (`CUDA_VISIBLE_DEVICES=""`, live PG16 + auth Redis `/13`):** `298 passed, 43 skipped, 13 warnings` in `172.74s` — **`85.84%`** total coverage (`>= 85.00%` gate passed; `logging.py` `100.00%`, `metadata_cache.py` `93.24%`, `scheduler.py` `88.15%`).
- **Full CUDA GPU + TensorRT + native suite (live PG16 + auth Redis `/14`):** `341 passed, 15 warnings` in `271.26s` — **`87.55%`** total coverage (`>= 85.00%` gate passed; `engine/native/preprocess.py` `87.37%`, `engine/native/vector_add.py` `98.56%`).

---

## 8. Phase 11.2.3 Final Closure Status
All Phase 11.2.2 P2 items targeted for closure are now resolved (see [repository-wide-audit-p01-p11.md](repository-wide-audit-p01-p11.md) for the complete 91-commit cross-branch matrix, redacted secret scan, and `pip-audit` results):
1. **ORM fallback rate-limit parity:** verified `get_current_principal()` already charges `api` once for real requests; fixed `dependency_overrides` bypass without double charging (`test_orm_fallback_rate_limit_parity_and_no_double_charge`).
2. **CUDA output ownership strictness:** Python request-level APIs (`download_output`, `copy_output_to_device_ptr`, `copy_output_to_torch_tensor`) now **require `expected_generation >= 1`**; added owner-aware `run_fused_to_torch_tensor()`.
3. **`scripts/bench_phase10_three_backend.py`:** updated to ephemeral HMAC-signed **`trt_manifest_v2`** disposable fixtures (never weakens trust gate or re-signs historical unsigned artifacts); 30-row 3-backend HTTP matrix passed (`3,840` HTTP 200, `0` errors).
4. **CI security automation & `db_echo` guard:** added least-privilege `security-audit` job (`gitleaks v8.21.2` + `pip-audit==2.7.3`) to `.github/workflows/ci.yml` and rejected `db_echo=True` when `INFERGRID_ENVIRONMENT=production`. Local `pip-audit==2.7.3` passed with `0` known vulnerabilities.
5. **Duplicate ADR numbering:** disambiguated via [docs/decisions/README.md](../decisions/README.md) canonical aliases (`ADR-008a/b`, `ADR-009a/b`) without breaking historical links.
6. **Mypy `161 → 159` confirmed:** `backend/`, `engine/`, `benchmarks/`, and `evaluation/` contain exactly `159` `.py` files (Phase 11.2.1 passed 2 extra scripts explicitly).
7. **Continuous 15-minute soak completed:** `900.2 s`, `44` cycles, `7` reloads, `91,465` OK requests, `0` errors.
