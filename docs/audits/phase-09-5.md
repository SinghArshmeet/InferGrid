# Phase 9.5 Audit — API and Database Performance Engineering

## Scope & Guarantees Preserved
- Branch: `feat/api-performance` (based on `main` @ `729d5cd155ff438992b56ec1dbe5c731d4dae4bb`, tag `v0.8.0-onnx`).
- No historical migrations modified; no new migration required (`ix_validation_records_lookup` already covers exact-config filtering).
- No Phase 2.5 numerical tolerances weakened; `resnet50_onnxruntime` (`EXHAUSTIVE`) remains diagnostic-only at `BS=1,2`.
- Production rate-limit defaults (`backend/core/config.py`) unchanged.
- Safe defaults preserved: `db_pool_pre_ping=True`, `request_profiling_enabled=False`, `DatabaseSettings.db_pool_size=5`.

## Security & Consistency Verification
All live checks verified via `tests/integration/test_phase95_api_perf_consistency.py` (3/3 consecutive passes) and `tests/unit/test_phase95_profiling_and_cache.py` (7/7 pass):
- [x] Single DB checkout, `3` SQL queries, `0` `COMMIT`s on debounced read-only inference.
- [x] Debounced conditional `api_keys.last_used_at` updates on first use, skips within window, updates when stale.
- [x] Immediate `401` on API key revocation.
- [x] Immediate `403` on live owner role downgrade.
- [x] Immediate `401` on disabled user account.
- [x] Immediate `409` on archived model or archived version (even with warm immutable metadata cache).
- [x] Immediate `409` on newly inserted `validated_fail` record matching exact config signature.
- [x] Immediate `503` on stopped deployment.
- [x] Fail-closed `503` when Redis unavailable with `0` leaked checked-out DB connections.
- [x] Pool exhaustion returns cleanly without leaking connections.
- [x] Singleflight coalescing and generation-guarded stale-write rejection on `ImmutableMetadataCache`.
- [x] Atomic short-circuiting multi-policy Redis Lua script (`check_many`).
- [x] Zero-overhead no-op profiler when disabled; credential-free ring buffer when enabled.
- [x] Single-chunk & multi-chunk binary body parity + truncation/trailing-byte/NaN rejection.

## Hygiene
- Raw benchmark JSON written under gitignored `benchmarks/results/phase-09-5/`.
- All disposable PostgreSQL databases (`infergrid_bench_p95`, `infergrid_bench_p95_explain`, `infergrid_test_p95`, `infergrid_test_gpu`, `infergrid_test_cpu`) dropped on cleanup.
- No secrets, `.env`, credentials, model weights, or private paths committed.
