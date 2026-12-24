# Phase 8 / 8.1 / 8.2 Audit Report

- **Branch:** `feat/gpu-memory-manager`
- **Scope:** Worker-isolated GPU memory contracts (`engine/memory/`), `GET_GPU_MEMORY_SNAPSHOT` / `RESET_PEAK_MEMORY` IPC, structured OOM recovery, worker generation tracking, upgraded `ResourceAdmissionController` (byte-based, 100% floor-enforced, no double-counting, opt-in LRU eviction disabled by default), atomic pre-dispatch memory reservation with mutual controller/runtime cross-accounting, degraded `bs=1` cap on missing telemetry, proactive `0.75×` TTL refresh, automatic worker-side CUDA load/warmup `ModelMemoryProfileStore.put()`, protected `GET /api/v1/runtime/memory`, unit/concurrency/CUDA/fault-injection tests, Experiments A–G + Phase 8.1 & 8.2 benchmarks, 9 PNG+SVG chart pairs, [ADR-012](../decisions/ADR-012-gpu-memory-management.md), and learning guide.

## Phase 8.2 Confirmed Findings & Verification Matrix

| Capability | Status | Evidence |
|---|---|---|
| Atomic pre-dispatch batch reservation & mutual load/workspace accounting | **Confirmed defect → fixed & verified** | [test_phase82_atomicity_and_profiles.py](../../tests/unit/test_phase82_atomicity_and_profiles.py): 2 competing batches, load vs batch, multi-in-flight, pre-dispatch cancel, timeout + late reply, restart |
| Fresh-but-missing `device_free_bytes=None` handling | **Confirmed defect → fixed & verified** | Conservative `bs=1` cap + coalesced async refresh; tested on missing, failed refresh, stale, and recovery |
| Production `ModelMemoryProfileStore.put()` & `post_unload_*` semantics | **Confirmed missing/imprecise → fixed & CUDA-verified** | Worker profiles CUDA `load()`/`warmup()` after CUDA init; `post_unload_*` explicitly `None` (unmeasured, distinct from measured `0`); `bs>1` misses fall back conservatively |
| Real CUDA backend/worker OOM recovery | **Fault-injected (no physical GPU exhaustion)** | `torch.OutOfMemoryError` in CUDA `load()` & `_WorkerState.handle_infer()`: structured `OUT_OF_MEMORY`, healthy sibling unaffected, recovery succeeds |
| Sustained 30s paired CUDA FP32 workloads (`> 5000 ms` TTL) | **Experimentally validated (RTX 4060)** | Reactive BEFORE: `+25.38%` / `+34.98%`; Proactive AFTER (`0.75×` TTL): `+2.50%` (`resnet18`) / `-0.89%` (`resnet50`), `0` errors, `0 B` drift/leak |
| Post-unload fields during `load()`/`warmup()` profiling | **Unavailable measurements (`None`)** | Unload has not occurred during load/warmup; explicitly serialized as `None`/`null` rather than `0` or baseline copy |

| Capability | Status | Evidence |
|---|---|---|
| Worker-isolated snapshot & `RESET_PEAK_MEMORY` IPC | **Implemented & experimentally validated** | RTX 4060 integration tests + parent `torch.cuda.is_initialized()` unchanged |
| Independent profile accuracy (seed `42` vs `1337`) | **Experimentally validated** | `19/19` configs, `0` raw underestimations, `0.000%` mean/max APE |
| 5× alternating paired overhead (`c=16`, `N=128`) | **Experimentally validated** | `resnet18`: `+1.27%`; `resnet50`: `-2.32%` (noise floor); `1` refresh/run, `0 B` leaked |
| 20 load/infer/unload cycles (`tiny_conv`, `resnet18`) | **Experimentally validated** | `0.00 / 0.00 MiB` post-unload, zero VRAM drift |
| Stale snapshot refresh & old-generation rejection | **Implemented & unit-verified (fake clock)** | Coalesced, rate-limited (`250 ms`), generation-checked; `bs>1` capped to `1` |
| Workspace reservation & zero double-counting | **Implemented & unit-verified** | Exact-once reserve/release; `device_free - load_res - live_ws - headroom` |
| `DeploymentController` `profile_store` + 100% floor | **Implemented & unit-verified** | `in_shape[0]=dep.max_batch_size`; override floor `max(artifact, base_bytes)` |
| `torch.OutOfMemoryError` in `load`, `warmup`, `infer`, batch | **Fault-injected (no physical GPU exhaustion)** | Structured `OUT_OF_MEMORY`, sibling health, `load()`/`warmup()` CUDA guards fixed |
| Preventive admission rejection (Exp F) | **Simulated / admission-verified** | Impossible `9,211.5 MiB` request rejected cleanly; resident model unaffected |
| Memory-aware dynamic batch reduction (Exp D) | **Simulated synthetic budgets** | `64/128/256/512 MiB` synthetic caps scaled max BS `2 → 4 → 8 → 16` |
| LRU eviction policy & stale-candidate revalidation | **Policy-only (disabled by default)** | 9 strict preconditions; Phase 6 `ACTIVE`/`READY` deployments are non-evictable |

## Safety & Isolation Verified
- Parent FastAPI process never initializes a CUDA context.
- ResNet-50 CUDA FP16 BS=32 remains excluded per Phase 2.5 `combined_v1` failure.
- Caller overrides cannot bypass conservative admission floor (`max(override, max(artifact_size_bytes, base_bytes))`).
- Reflected load reservations excluded from pending sum; live workspace reservations not double-subtracted with snapshot-time workspace values.
- `RESET_PEAK_MEMORY` refuses while any inference request is executing.
- `torch.cuda.empty_cache()` called strictly on model unload and OOM recovery (including pre-`_spec` `load()` OOM and CUDA-guarded `warmup()` OOM) — never per normal request.
- ADR numbering collision resolved: renamed `ADR-010-gpu-memory-management.md` → `ADR-012-gpu-memory-management.md`.
