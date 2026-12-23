# Phase 7.4 Audit: PostgreSQL Deadlock & Connection Lifecycle Correction

- **Branch:** `feat/dynamic-batching` (PR #4)
- **Pool config kept unchanged:** `pool_size=5`, `max_overflow=10` (15 max concurrent PostgreSQL connections), `pool_timeout_s=30.0` (no caching added).
- **Raw benchmark data (gitignored):** `benchmarks/results/phase-07/phase74_pool_revalidation.json`
- **Revalidation script:** [bench_phase74_revalidate.py](../../scripts/bench_phase74_revalidate.py)

## 1. Confirmed Root Causes

### Root Cause 1 — Implicit Foreign-Key `FOR KEY SHARE` AB-BA Deadlock (Push CI Run `51443852853`)
PostgreSQL container log from `tests/integration/test_phase64_recovery_cas.py::test_mid_load_stop_during_worker_load_keeps_stopped`:
- **Txn 1004 (Process 224, `execute_deploy()` Step 5):** held `FOR UPDATE` on `deployments` (acquired via `repo.get_deployment(deployment_id, for_update=True)`), then ran `UPDATE deployments SET observed_state='ready', ...`. Because `deployments.model_id` references `models(id)`, PostgreSQL's implicit FK trigger issued `SELECT 1 FROM ONLY "public"."models" WHERE id = $1 FOR KEY SHARE` — waiting on Txn 1005.
- **Txn 1005 (Process 225, `stop_deployment()`):** held `FOR UPDATE` on `models` (via `lock_model_routing_scope(model_id)`), then ran `SELECT ... FROM deployments WHERE id = $1 FOR UPDATE` — waiting on Txn 1004.

**Fix:** Universal acyclic lock order enforced across repository & controller:
`models` -> `model_routing` -> `deployments` (ordered by UUID ASC).
- Added `DeploymentRepository._lock_deployment_row_for_update()` and `lock_deployment_for_update()`.
- Updated `DeploymentRepository.transition_state(..., scope_locked: bool = False)` so default calls automatically acquire `models -> model_routing -> deployments`.
- Updated `DeploymentController.execute_deploy()` Step 1 and Step 5 to call `lock_deployment_for_update()` and pass `scope_locked=True` (no DB transactions held during load, warm-up, GPU execution, or retry sleeps; zero deadlock retry suppression).

### Root Cause 2 — Request-Scoped Auth DB Session Held Across Inference Execution
In [dependencies.py](../../backend/api/dependencies.py), `get_current_principal()` depended on `get_auth_service()` -> `get_db_session()` (a FastAPI `yield` generator dependency). FastAPI does not exit `yield` dependencies until the response finishes, so **every** JSON and binary inference request:
1. Checked out **Connection #1** during auth and held it across Redis rate limiting, body decoding (`~61 ms` JSON), dynamic batch queue wait, GPU execution, and response serialization.
2. Checked out **Connection #2** inside `_execute_admitted_inference()`.

With `pool_size=5, max_overflow=10` (max 15 connections), `>= 8` overlapping requests could require `>= 16` connections simultaneously, causing self-induced `QueuePool` starvation and `TimeoutError`s at `c=16` (JSON) and `c=32` (all modes).

**Fix:**
- Refactored `get_current_principal()` to authenticate inside a short-lived `async with session_scope(factory) as auth_session:`, materialize the immutable `AuthenticatedPrincipal` dataclass (no detached ORM objects), commit (preserving live JWT/API-key checks, revocation, `is_active`, RBAC, and `last_used_at`), and return the connection **before** rate limiting, body decoding, admission, scheduling, or GPU execution.
- Added bounded, thread-safe, credential-free `PoolDiagnostics` in [session.py](../../backend/database/session.py) (tracks active/peak checkouts, active/peak sessions, acquisition latency, hold duration, and timeout counts via SQLAlchemy pool events + `AsyncAdaptedQueuePool`).
- Added sanitized `503 Service Unavailable` handler for `sqlalchemy.exc.TimeoutError` in [errors.py](../../backend/api/errors.py) (zero DB URLs, SQL, or pool internals leaked).

```mermaid
sequenceDiagram
    participant C as Client
    participant A as get_current_principal
    participant P as PG Pool (5+10)
    participant I as _execute_admitted_inference
    participant G as Worker / GPU

    C->>A: HTTP POST /inference/...
    A->>P: Checkout conn (short auth tx)
    P-->>A: Validate live user/key + commit last_used_at
    A->>P: Checkin conn (BEFORE rate limit & body decode)
    Note over A,I: 0 DB connections held during rate limit & body decode
    I->>P: Checkout conn (short admission read)
    P-->>I: Model/version/artifact/validation snapshot
    I->>P: Checkin conn (BEFORE lease, batch queue & GPU)
    I->>G: Execute inference (0 DB connections held)
    G-->>C: Response
```

## 2. Before vs After Benchmark Summary (RTX 4060, Default `pool_size=5, max_overflow=10`)

*Errors are reported separately; no speedup claims are made against failed/overloaded Phase 7.3 baselines.*

| Mode | Model | `c` | Phase 7.3 OK / Sub (err) | Phase 7.4 OK / Sub (err) | Phase 7.4 rps | P50 ms | P99 ms | avgBS | GPU% | pkConn | acqP99 ms | to |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A (JSON Seq) | resnet18 | 1 | `16/16` (0) | **`16/16`** (0) | 9.49 | 104.16 | 117.67 | 1.00 | 1.9 | 1 | 0.05 | 0 |
| A (JSON Seq) | resnet18 | 16 | `15/32` (17*) | **`32/32`** (0) | 10.15 | 1483.51 | 2377.59 | 1.00 | 9.8 | 12 | 463.74 | 0 |
| A (JSON Seq) | resnet18 | 32 | `12/48` (36*) | **`48/48`** (0) | 10.63 | 3024.14 | 4128.02 | 1.00 | 16.7 | 14 | 513.08 | 0 |
| A (JSON Seq) | resnet18 | 64 | *not run* | **`64/64`** (0) | 9.51 | 6256.27 | 6694.64 | 1.00 | 8.8 | 14 | 3107.95 | 0 |
| A (JSON Seq) | resnet50 | 16 | `18/32` (14*) | **`32/32`** (0) | 10.85 | 1345.15 | 2169.08 | 1.00 | 10.9 | 11 | 374.62 | 0 |
| A (JSON Seq) | resnet50 | 32 | `15/48` (33*) | **`48/48`** (0) | 10.75 | 2820.27 | 4040.64 | 1.00 | 19.4 | 14 | 428.51 | 0 |
| A (JSON Seq) | resnet50 | 64 | *not run* | **`64/64`** (0) | 9.94 | 5923.33 | 6409.46 | 1.00 | 9.9 | 15 | 2529.70 | 0 |
| C (Bin/JSON Seq) | resnet18 | 32 | `12/160` (148*) | **`256/256`** (0) | 52.45 | 572.14 | 842.88 | 1.00 | 24.5 | 15 | 208.07 | 0 |
| C (Bin/JSON Seq) | resnet18 | 64 | *not run* | **`256/256`** (0) | 51.53 | 943.83 | 2940.80 | 1.00 | 24.8 | 14 | 1473.32 | 0 |
| C (Bin/JSON Seq) | resnet50 | 32 | `22/160` (138*) | **`256/256`** (0) | 46.49 | 627.85 | 1171.39 | 1.00 | 32.2 | 14 | 181.91 | 0 |
| C (Bin/JSON Seq) | resnet50 | 64 | *not run* | **`256/256`** (0) | 47.20 | 1013.86 | 3632.90 | 1.00 | 32.2 | 15 | 1926.47 | 0 |
| D (Bin/JSON Dyn) | resnet18 | 32 | `25/256` (231*) | **`256/256`** (0) | 50.37 | 590.73 | 913.08 | 1.52 | 34.2 | 15 | 159.57 | 0 |
| D (Bin/JSON Dyn) | resnet18 | 64 | *not run* | **`256/256`** (0) | 51.47 | 942.70 | 3539.97 | 1.60 | 26.5 | 15 | 1624.56 | 0 |
| D (Bin/JSON Dyn) | resnet50 | 32 | `11/160` (149*) | **`256/256`** (0) | 46.44 | 625.12 | 1388.04 | 1.56 | 26.0 | 15 | 161.72 | 0 |
| D (Bin/JSON Dyn) | resnet50 | 64 | *not run* | **`256/256`** (0) | 48.09 | 1056.09 | 3101.49 | 1.55 | 30.3 | 15 | 1487.33 | 0 |
| E (Bin/Bin Dyn) | resnet18 | 1 | `64/64` (0) | **`64/64`** (0) | 25.00 | 39.09 | 45.89 | 1.00 | 4.9 | 1 | 0.01 | 0 |
| E (Bin/Bin Dyn) | resnet18 | 8 | `64/64` (0) | **`128/128`** (0) | 55.54 | 134.16 | 244.00 | 1.38 | 8.6 | 7 | 24.35 | 0 |
| E (Bin/Bin Dyn) | resnet18 | 16 | `256/256` (0) | **`256/256`** (0) | 51.29 | 281.69 | 580.69 | 1.30 | 23.8 | 9 | 42.42 | 0 |
| E (Bin/Bin Dyn) | resnet18 | 32 | `139/1000` (861*) | **`1000/1000`** (0) | **56.97** | 539.29 | 835.95 | 1.55 | 29.1 | 15 | 82.26 | 0 |
| E (Bin/Bin Dyn) | resnet18 | 64 | *not run* | **`1000/1000`** (0) | **57.74** | 911.14 | 3016.49 | 1.60 | 28.9 | 15 | 1572.07 | 0 |
| E (Bin/Bin Dyn) | resnet50 | 1 | `64/64` (0) | **`64/64`** (0) | 17.21 | 58.24 | 65.88 | 1.00 | 38.7 | 1 | 0.03 | 0 |
| E (Bin/Bin Dyn) | resnet50 | 8 | `64/64` (0) | **`128/128`** (0) | 51.11 | 147.54 | 299.71 | 1.22 | 31.4 | 5 | 18.84 | 0 |
| E (Bin/Bin Dyn) | resnet50 | 16 | `160/160` (0) | **`256/256`** (0) | 48.96 | 302.54 | 650.08 | 1.27 | 31.7 | 9 | 46.14 | 0 |
| E (Bin/Bin Dyn) | resnet50 | 32 | `32/160` (128*) | **`1000/1000`** (0) | **54.01** | 569.48 | 886.91 | 1.55 | 32.3 | 15 | 88.14 | 0 |
| E (Bin/Bin Dyn) | resnet50 | 64 | *not run* | **`1000/1000`** (0) | **53.22** | 997.41 | 3126.07 | 1.61 | 32.0 | 15 | 1851.50 | 0 |

*\*Phase 7.3 errors were SQLAlchemy `QueuePool(5+10=15)` timeout errors. Across all 40 Phase 7.4 cells: `0` errors, `0` rejections, `0` pool timeouts, `active_checked_out=0`, `total_checkouts == total_checkins` (`2 * N`), `top1_agreement=1.0000` (`max_abs_logit_err <= 9.54e-07` R18 / `<= 7.15e-07` R50).*

## 3. Remaining Bottlenecks
1. **Per-request PostgreSQL admission round-trips:** At `c=64`, both ResNet-18 (`57.7 rps`) and ResNet-50 (`53.2 rps`) saturate the 15-connection pool (`pkConn=15`, `acqP99=1.57–1.85 s`, `holdP50=61–67 ms`), keeping GPU utilization at `29–32%` and `avgBS=1.55–1.61`.
2. **Next recommended optimization (future phase):** short-TTL in-process admission metadata cache (invalidated on registry/deployment writes) and debounced API-key `last_used_at` updates, plus configurable bounded pool sizing once query load decreases.
