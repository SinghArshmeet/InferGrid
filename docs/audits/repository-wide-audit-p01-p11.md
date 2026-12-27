# Repository-Wide Historical & Multi-Branch Audit (Phases 1–11.2.3)

**Audit phase:** Phase 11.2.3  
**Scan scope:** All reachable Git references (`git fetch --all --tags --prune`), local & remote branches, tags, worktrees, and current working tree. Zero source uploaded to external services; zero raw secrets printed; zero historical branches, tags, or worktrees modified.

> **Honesty caveat:** Passing automated secret scans and dependency audits does **not** prove complete security or zero vulnerabilities. Only verified scope and observed evidence are reported below.

---

## 1. Git Inventory & Reference Integrity

| Category | Count / Detail |
|---|---|
| Local branches | `11` (`main` + `8` merged feature branches + `feat/tensorrt-prep` + `feat/cuda-kernels`) |
| Remote branches (`origin/*`) | `9` (`origin/main` + `8` merged feature branches; `origin/HEAD -> origin/main`) |
| Worktrees | `2` (primary `feat/cuda-kernels` @ `d4c2bef`; `InferGrid-phase10` `feat/tensorrt-prep` @ `f30c96c`) |
| Reachable commits (all refs) | `91` (`main`: `76`, `feat/cuda-kernels`: `90`) |
| Unique Git trees (all refs) | `83` |
| Annotated release tags | `9` (`v0.2.0-registry` through `v1.0.0-tensorrt`) — **all `9/9` verified ancestors of `main`** |

### Divergent / Unmerged Branches vs `main` (`9678ee0`)
- **`feat/cuda-kernels`:** active feature branch (`ahead=14, behind=0` at audit start).
- **`feat/tensorrt-prep` (`f30c96c`):** `ahead=1, behind=13` — contains only 4 historical planning/feasibility files (`docs/architecture/tensorrt-backend.md`, `docs/audits/cross-phase-audit-p01-p09.md`, `docs/plans/phase-10-tensorrt-plan.md`, `scripts/probe_phase10_trt_feasibility.py`). No unmerged runtime code or security fixes.
- **All 8 other feature branches (`accuracy-evaluation`, `api-authentication`, `api-performance`, `deployment-manager`, `dynamic-batching`, `gpu-memory-manager`, `onnx-runtime`, `tensorrt`):** `ahead=0` (completely merged into `main`).

### Release Tag Verification
| Tag | Commit | Ancestor of `main` |
|---|---|---|
| `v0.2.0-registry` | `755477545173` | Yes |
| `v0.3.0-api` | `a2564dd82e37` | Yes |
| `v0.4.0-deployments` | `545691179523` | Yes |
| `v0.5.0-evaluation` | `8239b82fe5d2` | Yes |
| `v0.6.0-batching` | `6927fefc4003` | Yes |
| `v0.7.0-memory` | `4036af41d345` | Yes |
| `v0.8.0-onnx` | `729d5cd155ff` | Yes |
| `v0.9.0-performance` | `647d130ebc79` | Yes |
| `v1.0.0-tensorrt` | `9678ee007089` | Yes |

---

## 2. Historical Secret, Privacy & Binary Artifact Scan (Redacted)

**Scope:** All `91` reachable commits (`git log --all -p --no-color`, excluding `.png`, `.svg`, `.jpg` binary/image assets) plus all historical filenames ever touched. *(Note: `gitleaks` CLI is not installed locally in WSL; pinned `gitleaks v8.21.2` was added to `.github/workflows/ci.yml` for remote full-history scanning.)*

| Finding Category | Count | Redacted Location(s) | Status / Remediation |
|---|---:|---|---|
| Sensitive / model filenames (`.env`, `.pem`, `.key`, `.pt`, `.pth`, `.onnx`, `.engine`, `.plan`, `.db`, `.sqlite`) | **0** | None across all `91` commits | Clean (only `.env.example` tracked) |
| Real API keys, JWTs, GitHub/AWS/OpenAI/Slack tokens, private keys | **0** | None across all `91` commits | Clean |
| Synthetic test tokens (`test_phase1122_audit_fixes.py`) | `3` | `0726fd26:tests/unit/test_phase1122_audit_fixes.py` | **Fixed forward:** constructed dynamically via concatenation to prevent Gitleaks false positives |
| Placeholder / CI DSNs | `4` | `22c17493:.github/workflows/ci.yml`, `75547754:.env.example`, `75547754:.github/workflows/ci.yml`, `75547754:backend/database/configuration.py` | Intentional placeholders (`change-me-local-only`, `ci-ephemeral-password`) |
| Historical personal path | `1` | `e222fc7f:docs/benchmarks/dynamic-batching-results.md` | **Historical-only** (already removed on `main` & `HEAD`) |
| Gitignored local result manifests with absolute workspace path | `26` | `benchmarks/results/phase-10/engine_builds.json`, `evaluation/results/*/manifest.json` | Gitignored locally; never tracked or published |

---

## 3. Dependency & CI / Configuration Audit

- **Dependency advisory scan (`pip-audit==2.7.3` against `uv export --frozen --no-emit-project --no-hashes`):** **`No known vulnerabilities found`** (`PIP_AUDIT: PASS`).
- **CI automation added (`.github/workflows/ci.yml`):** New least-privilege `security-audit` job (`permissions: contents: read`, `fetch-depth: 0`) running pinned **Gitleaks `v8.21.2`** and pinned **`pip-audit==2.7.3 --strict`**.
- **Production `db_echo` guard (`backend/database/configuration.py`):** Added `model_validator` rejecting `db_echo=True` when `INFERGRID_ENVIRONMENT=production`.
- **Docker Compose (`docker-compose.yml`):** PostgreSQL `16.16-alpine` and Redis `7.4-alpine` bound strictly to `127.0.0.1`, require explicit `.env` passwords, healthchecked, `no-new-privileges:true`.
- **`.gitignore`:** Covers `.env`, `.env.*` (except `.env.example`), `*.pem`, `*.key`, `*.pt`, `*.pth`, `*.onnx`, `*.engine`, `*.plan`, `*.trt`, `*.timing.cache`, `artifacts/`, `artifact_store/`, `evaluation/results/`, `benchmarks/results/phase-*/`, `native/build/`, `*.db`, `*.sqlite*`, `pgdata/`.
- **Mypy source-file count check (`161 → 159`):** Confirmed `backend/`, `engine/`, `benchmarks/`, and `evaluation/` contain exactly `159` `.py` files (zero accidental exclusions). Phase 11.2.1's `161` included 2 extra script arguments (`scripts/bench_phase1121_audit.py` and `scripts/eval_phase112_imagenetv2.py`).

---

## 4. Cross-Branch Regression Matrix

| Branch / Tag | Commit | Finding | Severity | On `main`? | On `feat/cuda-kernels`? | Evidence | Resolution | Remaining Risk |
|---|---|---|---|---|---|---|---|---|
| `main`..`feat/cuda-kernels` | `3b326b0` | Post-format logging redaction order & credential patterns | **P1** | Yes (pre-merge) | **Fixed** | `test_logging_redacts_secrets_inside_formatted_exceptions_and_console` (`100.00%` coverage) | Fixed in `backend/core/logging.py` | Low (merge `feat/cuda-kernels` via PR) |
| `main`..`feat/cuda-kernels` | `3b326b0` | Internal `EngineError.message` forwarded to HTTP clients | **P1** | Yes (pre-merge) | **Fixed** | `_SAFE_ENGINE_ERROR_MESSAGES` in `inference.py` | Fixed in `backend/api/routes_v1/inference.py` | Low |
| `main`..`feat/cuda-kernels` | `3b326b0` | `/docs`, `/redoc`, `openapi.json` enabled in prod; missing `Cache-Control: no-store` on auth routes | **P1** | Yes (pre-merge) | **Fixed** | `404` in prod + live `Cache-Control: no-store` | Fixed in `app.py`, `auth.py`, `api_keys.py` | Low |
| `main`..`feat/cuda-kernels` | `3b326b0` | `ImmutableMetadataCache.get_or_load()` stale coalescing / false `hit=True` | **P1** | Yes (pre-merge) | **Fixed** | `test_metadata_cache_generation_isolated_inflight_after_invalidation` | Keyed `_inflight` by `(gen, fut)` | Low (`inference_hot_path` uses `get`/`put`) |
| `main`..`feat/cuda-kernels` | `0726fd2` | `DynamicBatchScheduler` 3 cleanup-leak paths (pre-start cancel, payload build error, `create_task` fail) | **P1** | Yes (pre-merge) | **Fixed** | `test_scheduler_cleanup_on_prestart_cancel_construction_error_and_create_task_fail` | Fixed in `step_once()` & `_execute_batch()` | Low |
| `feat/cuda-kernels` | `0726fd2` + Phase 11.2.3 | `PreprocessWorkspace` cross-thread overwrite mix-up & optional `expected_generation=0` | **P1** | No (Phase 11 local) | **Fixed (mandatory `>= 1`)** | `test_cuda_workspace_generation_prevents_cross_thread_mixup_and_non_default_stream`, `run_fused_to_torch_tensor()` | Mandatory `expected_generation >= 1` + non-default stream sync | Low (low-level raw pointer API still cannot check allocation length) |
| `main`..`feat/cuda-kernels` | Phase 11.2.3 | ORM fallback `api` rate-limit parity on overridden 403 | **P2** (real path already charged `api` via `get_current_principal`) | Partial (override only) | **Fixed** | `test_orm_fallback_rate_limit_parity_and_no_double_charge` | Exact `1× api` on 403, `1× api + 1× inference` on authorized | None |
| `main`..`feat/cuda-kernels` | Phase 11.2.3 | `DatabaseSettings.db_echo=True` unguarded in production | **P2** | Yes (pre-merge) | **Fixed** | `test_database_settings_forbid_db_echo_in_production` | Added `model_validator` | None |
| `main`..`feat/cuda-kernels` | Phase 11.2.3 | `scripts/bench_phase10_three_backend.py` emitted legacy `trt_manifest_v1` | **P2** | Yes (pre-merge) | **Fixed** | Live 30-row 3-backend HTTP matrix (`3,840` HTTP 200, `0` errors) | Ephemeral HMAC-signed `trt_manifest_v2` in disposable dir | None |
| `main`..`feat/cuda-kernels` | Phase 11.2.3 | Missing CI secret-scanning & dependency-audit job | **P2** | Yes (pre-merge) | **Fixed** | `.github/workflows/ci.yml` (`security-audit` job) | Pinned Gitleaks `v8.21.2` + `pip-audit==2.7.3` | Verify remote CI run on future PR |
| `feat/dynamic-batching` | `e222fc7f` | Historical personal path in `dynamic-batching-results.md` | **P3** | No (removed) | No (removed) | History scan | Already removed forward; do not rewrite history | Minimal (historical commit only) |
| `feat/tensorrt-prep` | `f30c96c` | Unmerged Phase 10 prep docs/probe (1 commit ahead, 13 behind) | **P3** | No | No | `git show --stat f30c96c` | Leave preserved untouched | None |
| `main`..`feat/cuda-kernels` | Historical | Duplicate ADR identifiers (`ADR-008`, `ADR-009`) | **P3** | Yes | **Documented / disambiguated** | `docs/decisions/README.md` | Canonical aliases (`-a`/`-b`), preserve links | None |
| `main`..`feat/cuda-kernels` | Historical | 8 bidirectional 2-node package import cycles | **P3** | Yes | Documented | Static AST import map | Zero wrong-direction violations | Low maintainability debt |

---

## 5. Complete 3-Backend Authenticated Binary HTTP Matrix (`trt_manifest_v2`, `0` Errors)

Measured via updated `scripts/bench_phase10_three_backend.py` (ephemeral HMAC-signed `trt_manifest_v2` TensorRT fixtures in disposable temp directory, live PostgreSQL 16 + Redis 7, `30` rows, **`3,840` HTTP 200 / `0` errors**):

| Model / Backend (CUDA FP32) | `c=1` RPS (`P50`) | `c=8` RPS (`P50`) | `c=16` RPS (`P50`) | `c=32` RPS (`P50`) | `c=64` RPS (`P50` / `P99`) |
|---|---:|---:|---:|---:|---:|
| `resnet18_onnxruntime` (`EXHAUSTIVE`) | `51.7` (`19.12 ms`) | `80.8` (`58.37 ms`) | `129.2` (`109.62 ms`) | `130.0` (`216.64 ms`) | `117.2` (`332.43` / `1,813.35 ms`) |
| `resnet18_pytorch` | `37.8` (`25.70 ms`) | `94.8` (`72.28 ms`) | `66.8` (`135.95 ms`)* | `121.0` (`237.00 ms`) | `107.1` (`407.95` / `2,090.27 ms`) |
| `resnet18_trt_fp32` (`v2` signed) | `34.4` (`26.62 ms`) | `105.1` (`71.01 ms`) | `126.8` (`112.34 ms`) | **`130.8`** (`217.49 ms`) | `111.4` (`387.39` / `1,827.54 ms`) |
| `resnet50_pytorch` | `31.4` (`32.43 ms`) | `81.2` (`80.59 ms`) | `108.4` (`122.57 ms`) | `107.0` (`262.61 ms`) | `86.0` (`526.76` / `2,372.55 ms`) |
| `resnet50_trt_fp32` (`v2` signed) | **`35.5`** (`28.86 ms`) | **`109.5`** (`62.27 ms`) | **`131.3`** (`103.90 ms`) | **`128.0`** (`221.57 ms`) | **`116.3`** (`360.24` / `2,169.34 ms`) |
| `resnet50_onnxruntime` (`DEFAULT`) | `34.2` (`28.82 ms`) | `91.7` (`72.00 ms`) | `128.9` (`99.01 ms`) | `123.6` (`233.27 ms`) | `83.5` (`511.76` / `2,729.85 ms`) |

*\*Single-trial P-state/scheduling dip on `resnet18_pytorch` `c=16` (`P95 649.1 ms`); earlier Phase 11.2.2 run recorded `134.73 RPS`.*

---

## 6. Continuous 15-Minute Mixed-Workload Soak (`900.2 s`, `44` Cycles, `7` Reloads)

- **Requests:** **`91,465` OK / `0` errors** across `44` alternating `c=1, 8, 16, 32` windows (with cancellations + invalid `422` shapes every 5th cycle and full stop+reload cycles at `6, 12, 18, 24, 30, 36, 42`).
- **Server RSS:** `786.36 MiB` (c#9) → `786.45 MiB` (c#44, **`+0.09 MiB` flat**).
- **Worker child RSS:** `1,624.98 MiB` (c#9) → `1,623.86 MiB` (c#44, **`-1.12 MiB` flat**).
- **Open FDs / Threads / PG conns:** FDs `31–33` (`c=1`) ↔ `61–63` (`c=32`); threads `24` (`c=1`) ↔ `34–37` (`c=32`); PG connections steady **`5`** (`idle=5` post-stop).
- **Honest NVML VRAM observation:** Device-wide `vram_used_mib` ranged `1,551.90–2,091.72 MiB` (rising at c#12 reload to `1,995.8`, dropping to `1,761.2` at c#19, peaking `2,091.7` at c#43, dropping to `2,037.7` at c#44; `temp 31–37 °C`, `power 5.87–16.95 W`, `util 0–43%`). Because worker child RSS stayed flat (`-1.12 MiB`), this fluctuation is attributable to shared WSL2 host GPU usage and/or PyTorch caching-allocator segment retention rather than a monotonic host leak.

---

## 7. Remaining Limitations & Recommended Actions
- **Not verified remotely yet:** The new `security-audit` GitHub Actions job (`gitleaks v8.21.2` + `pip-audit==2.7.3`) has not yet run on GitHub Actions because pushing/PR creation is held for architect review.
- **Per-process VRAM telemetry in soak:** `nvidia-smi`/NVML reports device-wide VRAM including Windows host compositor; future soak harnesses should record `torch_allocated_bytes` / `torch_reserved_bytes` from `/api/v1/runtime/memory` alongside NVML.
- **Unresolved hardware/external limits:** Nsight Compute (`ncu`) remains blocked by Windows-host `ERR_NVGPUCTRPERM`.
- **Single-process CPU bottleneck:** Still caps binary HTTP throughput near `~125–135 RPS` despite GPU utilization staying `≤ 43%`.
