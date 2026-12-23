# ADR-010: Single-GPU Memory Management, Profiling & Admission

- **Status:** Accepted (Phase 8)
- **Context:** InferGrid serves multiple model architectures (`tiny_conv`, `resnet18`, `resnet50`) on a single 8 GB RTX 4060 Laptop GPU under dynamic batching and persistent deployments. Static VRAM estimates overestimate or underestimate real runtime footprints, and naive telemetry polling inside FastAPI risks creating a second CUDA context or adding IPC overhead per candidate batch.

## Decisions
1. **Keep CUDA strictly inside the spawned worker:** Extend the existing IPC protocol with `GET_GPU_MEMORY_SNAPSHOT` and `RESET_PEAK_MEMORY` instead of importing or calling `torch.cuda.*` in FastAPI.
2. **Byte-based non-overlapping contracts:** Store all internal accounting in integer bytes inside `engine/memory/contracts.py`, clearly distinguishing physical device, PyTorch allocator, external usage, and un-reflected logical reservations.
3. **Extend `ResourceAdmissionController` (no duplicate system):** Add snapshot freshness, worker-generation reconciliation, floor-enforced overrides, profile lookup, and opt-in LRU eviction directly onto the existing Phase 6 controller.
4. **LRU-bounded in-memory profile store (no DB migration):** Key profiles strictly by full provenance (including artifact digest, backend version, GPU identity, precision, input shape/dtype, batch size, TF32) so incompatible profiles are never silently reused.
5. **Memory-aware batch reduction without synchronous IPC:** Pass a fast cached-snapshot callback to `DynamicBatchScheduler` so oversized candidate batches shrink to the largest eligible prefix rather than triggering OOM or blocking the event loop.
6. **Conservative defaults & disabled eviction:** Keep `memory_management_enabled=False` and `memory_eviction_enabled=False` by default, with `512 MiB` safety headroom and explicit `gc.collect()` + `empty_cache()` reserved solely for unload and OOM recovery.

## Consequences
- Preserves CPU-only CI compatibility and single-worker CUDA isolation.
- Eliminates double-counting of reflected load reservations.
- Documents that current persisted deployments (`ACTIVE`/`READY`) are intentionally non-evictable until an explicit evictable/cache tier is introduced.
