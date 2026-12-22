# API Gateway Architecture

InferGrid exposes a versioned FastAPI REST control plane (`/api/v1`) backed by PostgreSQL 16.16, Redis 7.4, local content-addressed artifact storage, and a single process-owned isolated inference worker.

## Request Pipeline
1. `RequestCorrelationMiddleware` attaches/propagates `X-Request-ID`.
2. `CORSMiddleware` enforces an explicit allowlist (wildcard `*` rejected by config validator).
3. `get_current_principal` authenticates Bearer JWT or `X-API-Key` (never cached across revocations) and applies the general `api` sliding-window rate limit.
4. Route-level RBAC guards (`require_permission`) check role permissions, API key scope caps, and resource ownership (`models.owner_user_id` / `visibility`).
5. Specialized handlers stream multipart uploads, invoke `ModelRegistryService`, or submit async requests via `InferenceGatewayService` -> `RuntimeManager.async_infer()`.
6. Consistent JSON error envelopes (`error.code`, `error.message`, `error.request_id`) preserve headers like `Retry-After`.

## Endpoint Inventory
- **Public System:** `GET /health`, `GET /ready`, `GET /api/v1/info`
- **Auth:** `POST /api/v1/auth/login`, `POST /api/v1/auth/refresh`, `POST /api/v1/auth/logout`, `GET /api/v1/auth/me`
- **API Keys:** `POST /api/v1/api-keys`, `GET /api/v1/api-keys`, `DELETE /api/v1/api-keys/{key_id}`
- **Models & Versions:** `GET/POST /api/v1/models`, `GET /api/v1/models/{model_id}`, `POST /api/v1/models/{model_id}/archive`, `GET/POST /api/v1/models/{model_id}/versions`
- **Versions & Artifacts:** `GET /api/v1/versions/{version_id}`, `POST/GET /api/v1/versions/{version_id}/artifacts`, `POST /api/v1/versions/{version_id}/archive`, `GET /api/v1/versions/{version_id}/validation`
- **Inference & Runtime:** `POST /api/v1/inference/{model_id}`, `GET /api/v1/runtime/status`
