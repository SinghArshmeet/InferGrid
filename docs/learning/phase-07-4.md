# Phase 7.4 Learning Guide: Deadlocks, Connection Pools & Bounded Concurrency

1. **Implicit Foreign-Key Deadlocks (`FOR KEY SHARE`):**
   Updating a child row (`deployments`) whose column references a parent (`models`) triggers PostgreSQL to take an implicit `FOR KEY SHARE` lock on the parent row. If Transaction A locks `deployments` `FOR UPDATE` then updates it, while Transaction B locks `models` `FOR UPDATE` then locks `deployments` `FOR UPDATE`, you get an AB-BA deadlock even if Transaction A never explicitly queried `models`. **Fix:** always acquire locks in one global topological order (`models -> model_routing -> deployments` sorted by UUID).

2. **Transaction & Connection Lifetime:**
   In FastAPI, `yield` dependencies stay open until the entire endpoint finishes and the response is returned. Wrapping authentication in a `yield` DB session means holding a scarce PostgreSQL connection across JSON parsing, rate limiting, queue wait, and GPU execution — and opening a second connection for admission doubles pool demand per request. **Fix:** materialize an immutable principal dataclass inside a tiny `async with session_scope(...)` and release the connection immediately before downstream work.

3. **Pool Starvation vs Throughput:**
   With `pool_size=5, max_overflow=10` (15 connections), holding 2 connections per request starves the pool at `c=8..16` (classic self-deadlock!). Cutting peak concurrent checkouts per request from `2 -> 1` eliminated 100% of timeouts up to `c=64` (`1000/1000` OK).

4. **Queueing Under Saturation (`c=64`):**
   Once every request completes cleanly (`0` timeouts), `acquire_p99_ms` (`1.6–1.9 s` at `c=64`) reveals the real remaining bottleneck: Little's Law (`L = λW`) shows that per-request DB admission queries pace arrival rate to `~55 rps`, starving the GPU (`~30%` util) and keeping dynamic batch size around `1.5–1.6`. Fixing correctness first gives clean, trustworthy profiling signals for the next optimization (short-TTL metadata caching).
