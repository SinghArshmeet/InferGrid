# Authentication, RBAC & API Keys

## Local Authentication
- **Password hashing:** Argon2id via `argon2-cffi` (64 MiB memory, `time_cost=2`, `parallelism=2`). Unknown accounts run a dummy verification hash to equalize timing.
- **Access tokens:** Short-lived HS256 JWT (`algorithms=["HS256"]` allowlist), validating `sub`, `role`, `typ="access"`, `jti`, `iss`, `aud`, `iat`, `exp`. Default TTL: 15 minutes.
- **Refresh tokens:** High-entropy opaque token (`igr_...`), only SHA-256 digest stored in `auth_sessions`. `refresh()` runs inside **one dedicated transaction** (`SELECT ... FOR UPDATE` → validate → rotate/revoke + audit → commit & release lock) before returning `AuthError`, preventing both self-blocking row-lock deadlocks and accidental commits of unrelated pending writes on the caller's request session. **Reusing a revoked refresh token revokes the entire active session family** for that user and persists `auth.refresh_reuse_detected`.
- **No default credentials / no open registration:** Create local admins explicitly via `scripts/bootstrap_admin.py`.

## Role-Permission Matrix
| Permission | `admin` | `developer` | `viewer` |
| --- | :---: | :---: | :---: |
| `users:manage` | Yes | No | No |
| `models:read` | All models | Owned + shared | Owned + shared |
| `models:write` | All models | Owned models | No |
| `models:archive` | All models | Owned models | No |
| `artifacts:write` | All models | Owned models | No |
| `inference:execute` | All models | Owned + shared | No |
| `api_keys:manage` | All keys | Own keys | No |
| `runtime:read` | Yes | Yes | No |

API keys use format `ig_live_<public_id>_<secret>`, display the secret once at creation, store only SHA-256 digest, are verified live against PostgreSQL (instant revocation), and can never exceed their owner's current role permissions.

## Legacy Model Ownership Strategy (Migration `0002`)
Pre-Phase-5 models retain `owner_user_id = NULL` and `visibility = 'private'` (accessible only to `admin` until explicitly assigned or shared).
