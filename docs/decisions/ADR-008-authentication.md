# ADR-008: Local Authentication, Argon2id, HS256 JWT & Scoped API Keys

- **Status:** Accepted (Phase 5)
- **Context:** InferGrid is a self-hosted single-GPU inference platform requiring strong authentication without paid external identity providers.
- **Decision:** Use Argon2id (`argon2-cffi`), short-lived HS256 JWT access tokens (`PyJWT` with explicit algorithm allowlist and claim checks), opaque SHA-256-digested refresh tokens with rotation & reuse-family revocation, and `ig_live_` scoped API keys verified live against PostgreSQL. Public self-registration is disabled.
- **Trade-offs:** Live DB lookup per request adds ~1–2 ms locally but guarantees instant revocation of disabled accounts and revoked API keys without stale token caches.
