# Defensive Security Review (Phases 1–11.2.1)

**Audit phase:** Phase 11.2.2  
**Branch / Scope:** `feat/cuda-kernels` (`backend/`, `engine/`, `native/`, `scripts/`, `.github/workflows/`, Git history)  
**Method:** Local static inspection, redacted regex secret scanning, live HTTP authorization/error/header verification on isolated fixtures. Zero external scanning uploads; zero raw secrets printed.

---

## 1. Secret & Sensitive Artifact Scan (Redacted)

| Target | Tool / Method | Result | Notes |
|---|---|---|---|
| Tracked sensitive filenames (`.env`, `.pem`, `.key`, `.pt`, `.pth`, `.onnx`, `.engine`, `.plan`) | `git ls-files` regex | **0 flagged** | Only `.env.example` tracked |
| Current working tree & untracked files | Local Python regex scan (private keys, GitHub/AWS/OpenAI/Slack tokens, `ig_live_`/`ig_test_` keys, JWTs, DSNs, personal paths) | **4 placeholder DSNs only** | `.env.example:22`, `.github/workflows/ci.yml:47,115`, `backend/database/configuration.py:22` — all documented placeholder/CI values |
| Full Git history (`git log --all -p`) | Local Python high-signal secret scan | **0 matches** | Clean across all branches/commits |
| `docs/` and tracked files for personal paths | Local regex scan | **0 matches** | Clean across all tracked documentation |
| Gitignored local result manifests (`benchmarks/results/phase-10/engine_builds.json`, `evaluation/results/*/manifest.json`) | Local regex scan | **26 files (P3)** | Local workspace absolute paths recorded in gitignored local JSON artifacts (not tracked/published) |
| CI automated secret scanning | Inspection of `.github/workflows/ci.yml` | **Gap (P2)** | No Gitleaks/trufflehog step currently configured |

*Note:* Dedicated third-party binaries (`gitleaks`, `trufflehog`, `detect-secrets`, `bandit`, `semgrep`, `pip-audit`) are not installed locally in this WSL environment.

---

## 2. Complete FastAPI Endpoint Permission Matrix

All routes verified directly via AST inspection of `backend/api/routes.py` and `backend/api/routes_v1/*.py`:

| Method | Path | Auth Required | Permission / Scope | Notes |
|---|---|---|---|---|
| `GET` | `/health` | No | Public liveness | Minimal static status |
| `GET` | `/ready` | No | Public readiness | Component status only |
| `GET` | `/api/v1/info` | No | Public metadata | Non-sensitive app metadata |
| `POST` | `/api/v1/auth/login` | No | IP rate-limited (`login`, fail-closed) | **Fixed:** `Cache-Control: no-store`, `Pragma: no-cache` |
| `POST` | `/api/v1/auth/refresh` | No | IP rate-limited (`login`, fail-closed) | **Fixed:** `Cache-Control: no-store`, `Pragma: no-cache` |
| `POST` | `/api/v1/auth/logout` | Yes | Authenticated principal | Revokes refresh session |
| `GET` | `/api/v1/auth/me` | Yes | Authenticated principal | **Fixed:** `Cache-Control: no-store`, `Pragma: no-cache` |
| `POST` | `/api/v1/api-keys` | Yes | `API_KEYS_MANAGE` | **Fixed:** `Cache-Control: no-store`, `Pragma: no-cache` (plaintext returned once) |
| `GET` | `/api/v1/api-keys` | Yes | `API_KEYS_MANAGE` | Summaries only, zero secrets |
| `DELETE` | `/api/v1/api-keys/{key_id}` | Yes | `API_KEYS_MANAGE` | Immediate revocation |
| `GET` | `/api/v1/models` | Yes | `MODELS_READ` | Owner/shared/admin filtered |
| `POST` | `/api/v1/models` | Yes | `MODELS_WRITE` | Registered to caller |
| `GET` | `/api/v1/models/{model_id}` | Yes | `MODELS_READ` | Ownership enforced |
| `POST` | `/api/v1/models/{model_id}/archive` | Yes | `MODELS_ARCHIVE` | Immediate archive effect |
| `GET` | `/api/v1/models/{model_id}/versions` | Yes | `MODELS_READ` | Ownership enforced |
| `POST` | `/api/v1/models/{model_id}/versions` | Yes | `MODELS_WRITE` | Immutable versions |
| `GET` | `/api/v1/models/{model_id}/active-deployment` | Yes | `DEPLOYMENTS_READ` | Ownership enforced |
| `GET` | `/api/v1/versions/{version_id}` | Yes | `MODELS_READ` | Ownership enforced |
| `POST` | `/api/v1/versions/{version_id}/artifacts` | Yes | `ARTIFACTS_WRITE` | Upload rate-limited (fail-closed) |
| `GET` | `/api/v1/versions/{version_id}/artifacts` | Yes | `MODELS_READ` | Ownership enforced |
| `POST` | `/api/v1/versions/{version_id}/archive` | Yes | `MODELS_ARCHIVE` | Invalidates immutable metadata cache |
| `GET` | `/api/v1/versions/{version_id}/validation` | Yes | `MODELS_READ` | Ownership enforced |
| `POST` | `/api/v1/deployments` | Yes | `DEPLOYMENTS_WRITE` | Precision + artifact trust checks |
| `GET` | `/api/v1/deployments` | Yes | `DEPLOYMENTS_READ` | Ownership enforced |
| `GET` | `/api/v1/deployments/operations/{operation_id}` | Yes | `DEPLOYMENTS_READ` | Ownership enforced |
| `GET` | `/api/v1/deployments/{deployment_id}` | Yes | `DEPLOYMENTS_READ` | Ownership enforced |
| `POST` | `/api/v1/deployments/{deployment_id}/activate` | Yes | `DEPLOYMENTS_WRITE` | Atomic DB lock ordering |
| `POST` | `/api/v1/deployments/{deployment_id}/stop` | Yes | `DEPLOYMENTS_WRITE` | Worker-completion-aware draining |
| `POST` | `/api/v1/deployments/{deployment_id}/restart` | Yes | `DEPLOYMENTS_WRITE` | Controlled lifecycle |
| `POST` | `/api/v1/deployments/{deployment_id}/rollback` | Yes | `DEPLOYMENTS_WRITE` | CAS-guarded |
| `GET` | `/api/v1/deployments/{deployment_id}/health` | Yes | `DEPLOYMENTS_READ` | Live runtime state |
| `GET` | `/api/v1/deployments/{deployment_id}/events` | Yes | `DEPLOYMENTS_READ` | Audit trail |
| `POST` | `/api/v1/inference/{model_id}` | Yes | `INFERENCE_EXECUTE` + `MODELS_READ` | Core hot path: live auth + rate limit (`api`+`inference`) before admission |
| `POST` | `/api/v1/inference/{model_id}/binary` | Yes | `INFERENCE_EXECUTE` + `MODELS_READ` | Same authoritative pipeline + exact octet-stream/finite checks |
| `GET` | `/api/v1/runtime/status` | Yes | `RUNTIME_READ` | Protected telemetry |
| `GET` | `/api/v1/runtime/memory` | Yes | `RUNTIME_READ` | Protected memory/profile telemetry |

---

## 3. Controls Verified & P1 Fixes Applied

### Positive Controls Confirmed
- **JWT allowlist:** `ALLOWED_JWT_ALGORITHMS = ("HS256",)` strictly enforced in `backend/auth/tokens.py`, with required claims (`sub`, `role`, `typ`, `jti`, `iss`, `aud`, `iat`, `exp`) and `typ == "access"`.
- **API keys:** CSPRNG-backed `ig_live_<public_id>_<secret>`, stored as SHA-256 digest only, verified with `hmac.compare_digest()`, live revocation checked on every inference request.
- **CORS & Debug:** Wildcard `"*"` rejected by `Settings`; `debug=True` rejected in `production`.
- **Request size limits:** Pure ASGI `RequestSizeLimitMiddleware` enforces both `Content-Length` and streamed chunk limits before parsing.
- **Rate limiting outage policy:** `login`, `inference`, and `artifact_upload` are explicitly `fail_closed=True`.
- **TensorRT trust boundary:** Legacy unsigned `trt_manifest_v1` manifests rejected live (`Unsupported TensorRT manifest schema 'trt_manifest_v1' (expected 'trt_manifest_v2')`).
- **Live HTTP verification during soak:** `/auth/login` returned `Cache-Control: no-store`; unauthenticated binary inference returned `401`; bad shape returned `422` (`invalid_shape`).

### P1 Security Hardening Completed in Phase 11.2.2
1. **Logging redaction order & coverage (`backend/core/logging.py`):** Moved `_redact_sensitive_data` **after** `StackInfoRenderer` and `format_exc_info`; extended redaction to scrub `Bearer` tokens, PostgreSQL/Redis DSN passwords, JWT literals, `ig_live_`/`ig_test_` API keys, `igr_` refresh tokens, and inline `password`/`secret`/`token`/`signing_key`/`private_key` assignments in both JSON and console logs.
2. **Error response sanitization (`backend/api/routes_v1/inference.py`):** Mapped internal `EngineErrorCode`s (`BACKEND_ERROR`, `OUT_OF_MEMORY`, `WORKER_UNAVAILABLE`, `SCHEDULER_UNAVAILABLE`, `REQUEST_TIMEOUT`, `MODEL_NOT_READY`) to fixed leak-free public messages while preserving `X-InferGrid-Error-Code`.
3. **Production OpenAPI/docs exposure (`backend/api/app.py`):** Disabled `/docs`, `/redoc`, and `/openapi.json` automatically when `environment == PRODUCTION` (verified `404`).
4. **Auth response caching (`backend/api/routes_v1/auth.py`, `api_keys.py`):** Added `Cache-Control: no-store` and `Pragma: no-cache` headers on `/auth/login`, `/auth/refresh`, `/auth/me`, and `POST /api-keys`.

### Remaining P2 Hardening Items
- Add Gitleaks / secret scanning and `pip-audit` to `.github/workflows/ci.yml`.
- Add explicit `production` validator blocking `INFERGRID_DB_ECHO=true` in `backend/database/configuration.py` (already defaults to `False` and not passed through `Settings`).
- Align ORM fallback rate-limit charging on 403 (`INFERENCE_EXECUTE` missing) with the Core hot path.
- Consider adding `Cache-Control: no-store` on `GET /api/v1/api-keys` if key metadata should never be cached by proxies.
