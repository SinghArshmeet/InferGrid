# Phase 8 GPU Memory Management Architecture

InferGrid Phase 8 extends the single-worker, single-GPU architecture with measured memory profiling, non-overlapping telemetry, safe admission reservations, memory-aware dynamic batching, optional eligibility-aware LRU eviction, and structured OOM recovery.

## 1. Ownership & Process Isolation

```mermaid
flowchart LR
    API["FastAPI Control/Data Plane<br/>(NO CUDA context initialized)"]
    ADM["ResourceAdmissionController<br/>(backend/deployments/admission.py)"]
    PROF["ModelMemoryProfileStore<br/>(LRU-bounded, provenance-keyed)"]
    RT["RuntimeManager<br/>(cached GpuMemorySnapshot)"]
    SCHED["DynamicBatchScheduler<br/>(memory_budget_check, no IPC)"]
    WRK["Spawned Worker Process<br/>(owns CUDA context, NVML & PyTorch)"]

    API --> ADM
    ADM --> PROF
    API --> RT
    RT --> PROF
    RT --> SCHED
    RT <-->|IPC: GET_GPU_MEMORY_SNAPSHOT / RESET_PEAK_MEMORY| WRK
```

- **Zero CUDA context in parent:** FastAPI never calls `torch.cuda.*` directly. All allocator and device probes run strictly inside the spawned worker process (`engine/workers/process.py`).
- **Single reservation authority:** All deployment load reservations flow through the existing `ResourceAdmissionController` (extended with byte-based accounting, snapshot freshness, worker-generation reconciliation, and optional eviction).
- **Zero database migrations:** Measured profiles live in a bounded LRU in-memory store keyed strictly by artifact digest, architecture, backend/version, device/GPU architecture, precision, input shape/dtype, batch size, and TF32 setting.

## 2. Memory Accounting Invariants

All internal accounting uses integer **bytes**; display helpers convert to MiB (`1,048,576` bytes). Overlapping categories are **never** summed together:

1. `allocator_allocated_bytes <= allocator_reserved_bytes`
2. `device_used_bytes = device_total_bytes - device_free_bytes` (when both are known)
3. `external_used_bytes ~= max(0, device_used_bytes - allocator_reserved_bytes)` (approximate; captures CUDA runtime context overhead and external GPU processes)
4. `effective_free_bytes = max(0, device_free_bytes - pending_load_reserved_bytes - pending_workspace_reserved_bytes)`
5. **No double counting:** Once a load completes inside the worker, `DeploymentController` marks its load reservation `reflected_in_device_free=True`, preventing it from being subtracted twice alongside the updated `device_free_bytes`.
6. **Worker generation safety:** Every reservation records `worker_generation`. When the worker restarts, `reconcile_worker_generation()` clears stale reservations from exited generations.
7. **Isolated peak windows:** `RESET_PEAK_MEMORY` refuses with `INVALID_STATE_TRANSITION` if any request is currently executing inside the worker.
8. **Explicit unavailability:** Unsupported or failed telemetry fields return `None` rather than fabricated zeroes.

## 3. Admission, Pressure Thresholds & Eviction Policy

| Parameter | Default (RTX 4060 8 GB) | Notes |
|---|---|---|
| `memory_management_enabled` | `False` | Opt-in for memory-aware dynamic batch reduction |
| `deployment_gpu_headroom_mib` | `512.0` | Reserved safety headroom |
| `memory_elevated_threshold` | `0.70` | Derived pressure band |
| `memory_high_threshold` | `0.85` | Derived pressure band |
| `memory_critical_threshold` | `0.93` | Derived pressure band |
| `memory_snapshot_max_age_ms` | `5000.0` | Freshness gate |
| `memory_max_pending_reservations` | `16` | Bounded concurrent load reservations |
| `memory_eviction_enabled` | `False` | Disabled by default |
| `max_eviction_attempts` | `2` | Bounded per admission |
| `memory_profile_store_max_entries` | `256` | Bounded LRU profile store |
| `memory_max_oom_retries` | `1` | At most one controlled retry |

**Eviction Safety Rules (all 9 mandatory):** An instance is eligible **only** when `explicitly_evictable=True`, `ownership_certain=True`, `is_active=False`, `is_required_ready=False`, `is_pinned=False`, `is_reserved_for_transition=False`, `queued_requests==0`, `active_leases==0`, `physical_in_flight==0`, and `lifecycle_state=="ready"`.

> **Current Phase 6 Persistence Limitation:** Because every persisted deployment has desired state `ACTIVE` or `READY`, no persisted deployment is currently flagged `explicitly_evictable=True`. The policy safely rejects admission rather than weakening persistence or evicting an active/required-ready deployment.

## 4. OOM Recovery, Freshness & API Endpoints

- **Atomic Reservation & Mutual Accounting (Phase 8.2):** `DynamicBatchScheduler._select_next_batch()` calls `memory_reserve_fn` atomically under `RuntimeManager._lock` **before** dequeuing or launching a batch task, preventing two simultaneously dispatchable batches from overcommitting the same free VRAM. `ResourceAdmissionController` and `RuntimeManager` cross-account live reservations symmetrically via `workspace_bytes_provider` and `load_reserved_bytes_provider` (wired in `backend/api/app.py`).
- **Missing Telemetry & Proactive Refresh (Phase 8.2):** When `device_free_bytes` is `None` (even on a fresh snapshot), `RuntimeManager` triggers bounded coalesced async refresh and caps candidate batches to `bs=1` (conservative degraded mode, no unrestricted batching and no permanent starvation). On healthy fresh snapshots, proactive background refresh starts at **`0.75 * snapshot_max_age_ms` (`3750 ms`)** so steady-state serving avoids reactive expiry cliffs; hard `bs=1` capping still activates if refresh fails or telemetry genuinely expires.
- **Production Profile Population & Coverage (Phase 8.2/Final):** `_WorkerState.handle_load_model()` collects bounded CUDA load/warmup memory profiles (calling `reset_peak_memory_stats` strictly after `load()` initializes CUDA, and only when no other slot is executing) and returns the profile inside the `LOAD_MODEL` response; `RuntimeManager.load_model()` stores it via `self._memory_profile_store.put()` with `source="worker_load_warmup"`. Because unloading has **not** occurred at load/warmup time, `post_unload_allocated_bytes` and `post_unload_reserved_bytes` are explicitly `None` (`null` in public API output via `post_unload_allocated_mib` / `post_unload_reserved_mib`), keeping unmeasured fields strictly distinct from actual measured `0` (`0.0 MiB`). Warmup profiles cover `min_batch_size` (typically `bs=1`) only; larger unprofiled batches (`bs=2..32`) **miss** exact 12-field `ModelMemoryProfileKey` lookup and fall back conservatively via `estimate_incremental_workspace_bytes()`. Zero extra IPC round-trips and zero per-request profiling.
- **Workspace Reservation Accounting (Phase 8.1/8.2):** Pre-reserved `batch-{batch_id}` reservations are preserved idempotently by `_prepare_infer()` and released exact-once on completion, pre-dispatch cancel, late worker reply after timeout, or worker restart. `_check_batch_memory_budget()` computes usable headroom from `device_free_bytes - max(pending_load, live_load) - in_flight_ws - gpu_headroom_bytes` (zero double-counting).
- **Admission Floor & Profile Wiring (Phase 8.1):** `DeploymentController.execute_deploy()` constructs the full `ModelMemoryProfileKey` (with `in_shape[0] = dep.max_batch_size`) and queries `self._admission.profile_store`. Caller overrides cannot drop below `max(artifact_size_bytes, base_bytes)` (100% of conservative baseline or safety-adjusted measured profile).
- **OOM Recovery:** `PyTorchBackend` catches `torch.OutOfMemoryError` in `load()` (including pre-`_spec` CUDA cleanup), `warmup()` (guarded by `is_cuda`), and `infer()`, runs `gc.collect()` + `torch.cuda.synchronize()` + `torch.cuda.empty_cache()` **strictly on unload or OOM recovery** (never per normal request), records `_oom_count`, preserves unaffected loaded models, refreshes worker memory telemetry, and surfaces structured `EngineError(OUT_OF_MEMORY, retryable=True)`. No silent CPU or precision fallback.
- **Protected API Endpoints:**
  - `GET /api/v1/runtime/status` (`runtime:read`): adds optional `memory_management` summary.
  - `GET /api/v1/runtime/memory?refresh=false` (`runtime:read`): returns `GpuMemorySnapshot`, pressure level, allocator diagnostics (`inactive_split_bytes`, `allocation_retries`, `allocator_oom_count`), admission metrics, runtime metrics, and safe public profile summaries (zero local paths or secrets).
