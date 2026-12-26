# Phase 9.5 Learning Guide — API, Database & Queueing Performance Engineering

## 1. Why a Faster GPU Cannot Fix Every Bottleneck
Before Phase 9.5, InferGrid's RTX 4060 Laptop GPU achieved `551–568 RPS` on ResNet-18 inside the runtime, yet authenticated HTTP traffic plateaued at **`46–49 RPS`**. That is **Amdahl's Law** in action: when a single Python event-loop thread spends `~20.8 ms` of CPU time per request on ORM hydration, greenlet switches, log redaction, and I/O framing, even an infinitely fast GPU (`0 ms`) cannot push throughput past `1000 / 20.8 ≈ 48 RPS`.

## 2. Single-Core Asyncio Saturation & Cascading `await` Inflation
In `baseline_diag.json` at `c=32`, `server_cpu_mean_pct` hit **`98.7%`** on one event-loop thread. When the loop stalls for `11–22 ms` processing ready callbacks, **every unrelated coroutine waiting on I/O looks slow**:
- `redis.eval()` on localhost inflated from `0.9 ms` → **`16.6 ms`**
- `body_read_ms` (602 KB) inflated from `0.46 ms` → **`17.9 ms`**
- `worker_ipc_overhead_ms` inflated from `3.2 ms` → **`52.8 ms`**

**Lesson:** Always measure **event-loop lag** alongside DB/Redis timers, or you will blame Redis and PostgreSQL for CPU saturation inside Python!

## 3. Little's Law Explains the Sudden Pool Cliff
Little's Law states $L = \lambda \times W$, where $L$ is average concurrent connections in use, $\lambda$ is arrival/completion rate (req/s), and $W$ is average connection hold time (s):
- Baseline `c=16`: $L \approx 47 \times 0.175 = 8.2 < 15$ (pool max) → `dbP95 = 0.03 ms`
- Baseline `c=32`: $L \approx 49 \times 0.375 = 18.4 > 15$ (pool max) → **`dbP95 = 92–125 ms`**
- Baseline `c=64`: pool queueing compounds → **`dbP95 = 623–980 ms`**

Pool exhaustion at `c=32` was a **symptom** of long `db_hold_ms` caused by event-loop saturation, not merely a small pool number. Cutting `SQL/req` (`12 → 3`), `checkouts/req` (`2 → 1`), and `COMMIT`s (`2 → 0`) slashed `db_hold_ms` before resizing the pool (`5+10 → 16+16`).

## 4. SQLAlchemy ORM vs Core & Query Planning
- ORM sessions hydrate full model instances, maintain identity maps, check `autoflush`, switch greenlets repeatedly, and run `COMMIT` even on reads.
- Parameterized SQLAlchemy Core `text()` on `AsyncConnection` keeps full pooling, SQL-injection safety, and `PoolDiagnostics` instrumentation with a fraction of the Python CPU cost.
- `EXPLAIN (ANALYZE, BUFFERS)` showed PostgreSQL's existing `ix_validation_records_lookup` composite index already supported exact-config filtering (`Bitmap Heap Scan`, 4 shared hits, 6 rows) vs N+1 unfiltered scans (`Sort`, 11 hits × N artifacts, 48 rows). No migration was needed.

## 5. Conditional Hot-Row Updates (Write Amplification)
Updating `api_keys.last_used_at = now()` on every request forces PostgreSQL to acquire a row lock, allocate a new MVCC tuple, and write WAL on every call (`24` buffer hits, `0.469 ms` per call in `EXPLAIN`). Debouncing with:
```sql
UPDATE api_keys
SET last_used_at = :now
WHERE id = :key_id
  AND (last_used_at IS NULL OR last_used_at < :cutoff)
```
preserves approximate auditability while removing row locks and WAL bloat from `99.9%+` of requests.

## 6. Safe Caching: Immutable vs Mutable Data, Stampedes & Races
- **Cache strictly immutable descriptors** (`version`, `input_schema`, `artifact_format`, `sha256_digest`). Never cache revocation, `is_active`, role/scope, ownership, archival, routing, or failing validation evidence.
- **Singleflight coalescing** prevents thundering-herd DB stampedes on cold cache misses.
- **Generation guards** prevent stale in-flight loader results from overwriting/re-populating a key invalidated while the loader was executing.

## 7. Open-Loop vs Closed-Loop Benchmarks & Coordinated Omission
In a **closed-loop** benchmark, `c` clients wait for a reply before sending the next request, naturally throttling input rate when the server slows down — masking overload collapse. In an **open-loop** benchmark, requests launch on a fixed schedule and latency is measured from **scheduled** launch time (preventing coordinated omission):
- Baseline collapsed from `47.5` (`50 RPS`) down to `32.9–35.5 goodput RPS` at `150–250 RPS` (`P99 = 10.6–16.8 s`).
- Optimized sustained **`99.59 goodput RPS` at `100 RPS` offered load with `92.0 ms P99` and `0` drops** (`115×` lower tail latency).
- **Throughput vs Goodput:** Only `HTTP 200` valid completions count as goodput; `429`/`503`/errors/drops must be tracked separately.
