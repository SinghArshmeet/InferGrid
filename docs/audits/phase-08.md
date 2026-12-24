# Phase 8 / 8.1 Audit Report

- **Branch:** `feat/gpu-memory-manager`
- **Scope:** Worker-isolated GPU memory contracts (`engine/memory/`), `GET_GPU_MEMORY_SNAPSHOT` / `RESET_PEAK_MEMORY` IPC, structured OOM recovery, worker generation tracking, upgraded `ResourceAdmissionController` (byte-based, 100% floor-enforced, no double-counting, opt-in LRU eviction disabled by default), memory-aware `DynamicBatchScheduler` callback (zero synchronous IPC, coalesced rate-limited async refresh + `bs=1` cap on stale telemetry), protected `GET /api/v1/runtime/memory`, unit/concurrency/CUDA/fault-injection tests, Experiments A–G + Phase 8.1 revalidation benchmarks, 9 PNG+SVG chart pairs, [ADR-012](../decisions/ADR-012-gpu-memory-management.md), and learning guide.

## Phase 8.1 Evidence Classification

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
