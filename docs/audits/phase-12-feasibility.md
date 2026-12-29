# Phase 12.0 Feasibility Study & Ranked Optimization Matrix

Research, local microbenchmarking, and design evaluation only. Zero production components were modified or replaced.  
Raw microbenchmark JSON: gitignored `benchmarks/results/phase-12-0/ipc_pipe_vs_shm.json`.

---

## 1. Measured IPC Microbenchmark (`multiprocessing.Pipe` vs POSIX `shared_memory`)

Executed on the local WSL2 Linux host (`spawn` context, identical `os.urandom` payloads, warmups excluded, clean `shm.unlink()` on exit).

| Payload | Representative Workload | `Pipe` P50 (ms) | `Pipe` P95 (ms) | `Pipe` GB/s | `SHM` P50 (ms) | `SHM` P95 (ms) | `SHM` GB/s | Speedup (`Pipe/SHM`) | Winner |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `60 B` | Compact Top-5 output (`BS=1`) | 0.1652 | 0.2412 | 0.00 | 0.2487 | 0.3193 | 0.00 | **0.66×** | **`Pipe`** |
| `4,000 B` | Full ImageNet logits (`BS=1`) | 0.1983 | 0.2791 | 0.02 | 0.2168 | 0.2755 | 0.02 | **0.91×** | **`Pipe`** |
| `150,528 B` | Native `UINT8` RGB (`BS=1`) | 0.2204 | 0.3537 | 0.64 | 0.2227 | 0.2873 | 0.64 | **0.99×** | **Tie (`Pipe` simpler)** |
| `602,112 B` | Standard `FP32` NCHW (`BS=1`) | 0.5152 | 1.3258 | 0.90 | 0.2459 | 0.3204 | 2.32 | **2.10×** | **`SHM`** |
| `4,816,896 B` | `FP32` batch (`BS=8`) | 8.5320 | 15.0302 | 0.59 | 0.4765 | 0.8006 | 8.95 | **17.90×** | **`SHM`** |
| `19,267,584 B` | `FP32` batch (`BS=32`) | 35.8414 | 58.8618 | 0.52 | 1.5791 | 1.9628 | 11.89 | **22.70×** | **`SHM`** |

**Conclusion:** Switching small payloads (`<= 150 KB`, including `UINT8` `BS=1` and `60 B` Top-5) to `shared_memory` offers **no benefit** (`0.66×–0.99×`) because control-channel sync dominates. For large payloads (`>= 600 KB`, batched `FP32` or multi-image `UINT8`), bounded `shared_memory` slots deliver **`2.10×–22.70×`** lower median latency (and up to **`30.0×`** lower P95 latency: `58.86 → 1.96 ms` at `19.2 MB`) and **`11.89 GB/s`** effective throughput.

---

## 2. Ranked Feasibility & Priority Matrix

| Priority | Candidate Optimization | Expected Benefit | Measured Evidence | Difficulty | Memory Impact | Correctness / Safety Risk | Maintenance Burden |
|---:|---|---|---|---|---|---|---|
| **P1** | **Fuse non-finite check into `topk_or_fused_kernel`** | Eliminate **`~0.28 ms`/call** (`-40%` fixed postprocess cost) | Phase 11.4.2 `nsys`: 4 kernels + reduce + host sync (`0.2776 ms`) vs `11.6 µs` fused kernel | Low | `+4 B`/batch | Low (preserves fail-closed `-Inf`/`NaN` check) | Low |
| **P2** | **Hybrid `Pipe` + bounded `shared_memory` IPC (`>= 256 KB`)** | **`2.1×–22.7×`** faster large/batched IPC | Phase 12.0 microbench (`8.53 → 0.48 ms` @ 4.8 MB; `35.84 → 1.58 ms` @ 19.2 MB) | Medium | Fixed slot pool (e.g. `8×16 MiB = 128 MiB` RAM) | **Medium–High:** requires generation tokens, leak-free unlink, crash recovery, physical lease coupling | Medium |
| **P3** | **Handle `ClientDisconnect` cleanly in `read_exact_binary_body()`** | Cleaner logs & cancellation metrics | Phase 11.5: `7,755` cancelled requests emitted unhandled tracebacks | Very Low | None | Very Low | Very Low |
| **P4** | **Immutable DB metadata / `pre_ping` tuning + multi-process HTTP frontend** | Push HTTP ceiling well past **`160–177 RPS`** | Phase 11.4.4: GPU only `26–39%` utilized at `c=32` (`~4–5.5×` below worker RPS) | Medium–High | `+125 MiB`/HTTP worker | Medium (keep revocation/disabled-user checks live!) | Medium |
| **P5** | **Deadline-aware batching (`X-Timeout-Ms` slack)** | Better tail latency & larger batch size under burst | Phase 11.4.4: `avg_batch_size=2.2–4.0` at `delay=2 ms` | Medium | None | Low–Medium (must preserve per-caller timeout ownership) | Low–Medium |
| **P6** | **Double-buffered ping-pong CUDA streams** | Overlap H2D / model / D2H on heavy batches | Phase 11.4.2: H2D `~63 ms`/1000 img on `BS=32` | Medium | `2×` workspace (`+41.6 MiB` VRAM) | Medium (cross-stream event barriers + `racecheck`) | Medium |
| **P7** | **CPU-side pinned buffer pool** | Avoid repeated `os`/allocator page faults on `BS=1..32` | Small vs HTTP/PG/Redis overhead right now | Low | Fixed host RAM pool | Low | Low |
| **P8** | **Optional Rust/C++ HTTP parsing layer** | Marginal until Python loop exceeds `~400 RPS` | Not yet dominant vs DB/Redis/IPC | Very High | Low | High (auth/RBAC drift risk) | Very High |

---

## 3. Shared-Memory Safety Checklist (Mandatory Before Phase 12 Implementation)
1. **No raw pointers or caller-supplied offsets** across IPC or HTTP.
2. **Bounded reusable slot table** (`SLOT_FREE`, `SLOT_WRITING`, `SLOT_IN_FLIGHT`, `SLOT_RELEASED`) protected by a parent-side lock.
3. **Monotonic `generation` ID per slot** verified on read/write and reset on worker termination (prevents stale-slot reads after timeout/cancel).
4. **Physical execution ownership coupling:** slots stay `SLOT_IN_FLIGHT` until worker completion or confirmed worker death (`ExecutionLease`).
5. **Deterministic cleanup:** unlink on graceful shutdown and sweep orphaned `/dev/shm/infergrid_*` segments matching dead PIDs at startup.
6. **Fallback safety:** small payloads (`< 256 KB`) continue using existing length-framed `Pipe` IPC; zero pickle allowed on tensor bytes.
