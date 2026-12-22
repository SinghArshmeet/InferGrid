# Phase 5 Audit Notes

- **Scope:** REST APIs, Argon2id + HS256 JWT auth, refresh-token rotation + replay revocation, RBAC (`admin`/`developer`/`viewer`), scoped `ig_live_` API keys, Redis 7.4 atomic Lua sliding-window rate limiting, Alembic `0002` ownership schema, and verified artifact-to-inference loading (`weights_only=True` + SHA-256 + key/shape/dtype validation).
- **Real security bug caught & fixed during E2E testing:** Raising `AuthError` (`401`/`403`) inside `session_scope()` caused SQLAlchemy to roll back failed-login audit logs and refresh-token reuse session-family revocations. Fixed by committing security state changes (`auth_repo.commit()`) before raising `AuthError`.
- **Live proof:** Two distinct registered `tiny_conv` weight sets (`1.0.0` vs `2.0.0`) verified via HTTP inference parity against direct PyTorch references, plus real CUDA HTTP inference on RTX 4060 Laptop GPU.
