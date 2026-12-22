# Phase 5 Learning Guide — Auth, RBAC, Redis Rate Limiting & API Inference

## Key Concepts in InferGrid's Code
1. **Authentication vs Authorization:** [tokens.py](../../backend/auth/tokens.py) and [api_keys.py](../../backend/auth/api_keys.py) prove *who* is calling; [permissions.py](../../backend/auth/permissions.py) decides *what* they may do (capped by role and model ownership).
2. **Argon2id Password Hashing:** Slow, memory-hard hashing in [passwords.py](../../backend/auth/passwords.py) resists GPU brute-forcing; dummy verification equalizes timing for unknown emails.
3. **Refresh-Token Rotation & Reuse Detection:** Every `/auth/refresh` issues a new opaque token and revokes the old one; if an attacker replays a revoked token, [service.py](../../backend/auth/service.py) revokes ALL active sessions for that user and **commits the revocation before raising HTTP 401**.
4. **Atomic Lua Rate Limiting:** Redis executes the sliding-window script in [limiter.py](../../backend/rate_limiting/limiter.py) as one indivisible operation, preventing concurrent requests from sneaking past limits.
5. **Async Request Flow Without Blocking:** `POST /api/v1/inference/{model_id}` validates size/shape on the event loop, then `await`s `RuntimeManager.async_infer()`, letting FastAPI serve other clients while the isolated worker executes PyTorch/CUDA tensors.
6. **Artifact-to-Inference Provenance:** [pytorch.py](../../engine/backends/pytorch.py) verifies SHA-256 and loads `weights_only=True` state dicts directly into a clean `weights=None` skeleton so changing registered versions genuinely changes model predictions.
