# Phase 12.0 — Advanced Scheduling & IPC Architecture Proposal

> **Planning Only:** This document does **not** authorize or begin Phase 12 production implementation. All recommendations are ranked by measured Phase 11.4.2 / 11.4.4 / 11.5 / 12.0 evidence.

---

## 1. Where the Current System Actually Spends Time

Phase 11.4.4 proved that **GPU compute is no longer the bottleneck** for authenticated HTTP serving on single-node single-GPU hardware:
- `resnet18 / tensorrt / combined @ c=32`: **`159.9 ± 3.6 RPS` (5-trial; `176.7` peak)** while GPU utilization averaged only **`26%` (`12.1 W`, `1,185 MHz`)** and dynamic batch size averaged **`2.22`**.
- `resnet50 / tensorrt / combined @ c=32`: **`156.2 ± 4.1 RPS` (5-trial)** at **`39%` GPU utilization (`23.0 W`)**, avg batch size **`2.39`**.
- Meanwhile, isolated **worker-only** concurrency reached **`871–944 RPS` (ResNet-18)** and **`435–656 RPS` (ResNet-50)** — a **`~4–5.5×` gap** between HTTP serving and internal worker execution!

```mermaid
flowchart LR
    C["HTTP Client<br/>150.5 KB UINT8"] -->|"TCP loopback<br/>~156-177 RPS cap"| F["Single Uvicorn Process<br/>Auth + PG pre_ping + Redis Lua"]
    F -->|"Pipe (0.22 ms @ 150KB)<br/>(8.5-35.8 ms @ 4.8-19.2MB!)"| W["Single CUDA Worker<br/>BS=2.2-4.0, 26-39% GPU util"]
    W -->|"0.2776 ms host sync<br/>torch.isfinite().all().item()"| G["Fused CUDA Top-K<br/>11.6 us"]
```

---

## 2. Proposed Phase 12 Architecture & Safe Implementation Roadmap

### Stage 12.1 — Fused Native Finiteness Check (Eliminate `0.2776 ms` Host Sync)
- **Evidence:** Phase 11.4.2 `nsys` trace showed `torch.isfinite(logits_c).all().item()` launches **4 elementwise kernels + `reduce_kernel<bool>` + host sync (`0.2776 ms`, `40.5%` of `BS=1` postprocess)** vs `11.6 µs` for the entire fused Softmax+Top-K kernel.
- **Change:** Accumulate a device-side `uint32_t nonfinite_flag` inside `topk_or_fused_kernel`, download the 4-byte flag alongside the 60-byte Top-K output in the single existing D2H copy. Preserves 100% fail-closed `-Inf`/`NaN` rejection while removing 5 kernel launches and 1 blocking sync per call.

### Stage 12.2 — Multi-Process HTTP Frontend / Reduced Per-Request DB Overhead
- **Evidence:** With `avg_batch_size=2.2` and `26%` GPU utilization, the single Python HTTP event loop + per-request `db_pool_pre_ping=True` (`SELECT 1`) + Redis Lua round-trip + ASGI middleware limits HTTP serving to `~160–177 RPS`.
- **Change:** Introduce an optional **TTL-bounded immutable metadata/capability cache** (keeping live API-key revocation & disabled-user checks authoritative!) and evaluate a **multi-worker HTTP frontend** talking to a single GPU runtime coordinator daemon over Unix domain sockets.

### Stage 12.3 — Bounded Slot-Based POSIX `shared_memory` IPC for Large Payloads (`>= 256 KB`)
- **Evidence:** Phase 12.0 measured `Pipe` vs `shared_memory` ([phase-12-feasibility.md](../audits/phase-12-feasibility.md)):
  - `60 B–150.5 KB`: **`Pipe` equals or beats `shared_memory`** (`0.66×–0.99×`).
  - **`602 KB`: `2.10×` faster** (`0.515 → 0.246 ms`).
  - **`4.8 MB` (`BS=8` FP32): `17.90×` faster** (`8.532 → 0.477 ms`, `8.95 GB/s`).
  - **`19.2 MB` (`BS=32` FP32): `22.70×` faster** (`35.841 → 1.579 ms`, `11.89 GB/s`).
- **Safety Contract (mandatory before enabling):**
  - Pre-allocated fixed pool of `N` bounded slots; **no dynamic resize** during active requests.
  - Per-slot monotonic **generation token** (`slot_id`, `generation`, `byte_len`) passed over existing `Pipe` control channel.
  - Slot ownership released **only** on physical worker completion or confirmed worker process termination (reusing Phase 6.2 `ExecutionLease` ownership).
  - Unlink shared-memory segments deterministically on worker crash/restart (`try/finally` + parent startup sweep of orphaned segments matching PID prefix).
  - Keep `Pipe` for payloads `< 256 KB` (including `UINT8` `BS=1` inputs and all compact Top-K outputs!).

### Stage 12.4 — Deadline-Aware Batching & Two-Stream CUDA Overlap
- **Evidence:** HTTP `c=32` forms small batches (`avg_batch_size=2.2–4.0`) at `max_queue_delay_ms=2.0`, leaving `61–74%` GPU headroom.
- **Change:** Adaptive queue delay bounded strictly by caller `X-Timeout-Ms` slack (EDF/deadline-aware dispatch) + double-buffered H2D/compute/D2H CUDA stream overlap using two `PreprocessWorkspace` ping-pong slots.

### Stage 12.5 — Optional `ClientDisconnect` Cleanliness & Soak JWT Refresh
- Handle `starlette.requests.ClientDisconnect` cleanly inside `read_exact_binary_body()` (eliminates Phase 11.5 traceback noise on cancelled uploads).
- Add refresh-token rotation to long-running soak harnesses.

---

## 3. Explicitly Deferred / Not Recommended Now
- **Global Rust rewrite of the HTTP server:** High maintenance cost, duplicates auth/RBAC/ORM logic, and unnecessary before validating Stage 12.1 + 12.2 + 12.3 in Python/C++. Revisit only if CPU-bound HTTP parsing remains the bottleneck past `~400 RPS`.
- **Automatic backend selection:** Deferred until multi-tenant cost/SLA policies are defined.
