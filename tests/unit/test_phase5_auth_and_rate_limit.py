"""Unit tests for Phase 5 auth primitives, RBAC, rate limiting, and artifact loader."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from backend.auth.api_keys import (
    API_KEY_PREFIX,
    digest_api_key,
    generate_api_key,
    parse_api_key_public_id,
    verify_api_key_digest,
)
from backend.auth.passwords import hash_password, verify_dummy_password, verify_password
from backend.auth.permissions import (
    AuthenticatedPrincipal,
    Permission,
    Role,
    validate_requested_scopes,
)
from backend.auth.tokens import (
    TokenError,
    create_access_token,
    decode_access_token,
    generate_refresh_token,
    hash_opaque_token,
)
from backend.rate_limiting.limiter import RateLimiterUnavailableError, RedisRateLimiter
from backend.rate_limiting.policies import RateLimitPolicy, build_default_policies
from backend.registry.contracts import ModelRecord
from engine.contracts.configuration import (
    BackendConfig,
    BackendType,
    DeviceKind,
    ModelIdentity,
    ModelSpec,
    PrecisionKind,
    PrecisionPolicy,
    TensorDType,
    TensorSpec,
)
from engine.runtime.exceptions import EngineError, EngineErrorCode
from redis.exceptions import ConnectionError as RedisConnectionError

_TEST_SECRET = "unit-test-jwt-secret-key-at-least-32-chars-long"


@pytest.mark.unit
def test_argon2id_password_hashing() -> None:
    pw = "StrongPassw0rd!"
    hashed = hash_password(pw)
    assert hashed.startswith("$argon2id$")
    assert verify_password(pw, hashed) is True
    assert verify_password("WrongPassw0rd!", hashed) is False
    assert verify_password(pw, "not-a-valid-hash") is False
    verify_dummy_password("anything")
    with pytest.raises(ValueError, match="at least 8"):
        hash_password("short")


@pytest.mark.unit
def test_jwt_access_token_allowlist_and_claim_validation() -> None:
    uid = uuid4()
    tok, exp = create_access_token(
        user_id=uid,
        role="developer",
        secret=_TEST_SECRET,
        issuer="infergrid",
        audience="infergrid-api",
        ttl_seconds=300,
    )
    assert exp > datetime.now(tz=UTC)
    claims = decode_access_token(
        tok,
        secret=_TEST_SECRET,
        issuer="infergrid",
        audience="infergrid-api",
    )
    assert claims.user_id == uid
    assert claims.role == "developer"

    with pytest.raises(TokenError):
        decode_access_token(
            tok,
            secret="different-secret-that-is-also-32-bytes-long",
            issuer="infergrid",
            audience="infergrid-api",
        )
    with pytest.raises(TokenError):
        decode_access_token(tok, secret=_TEST_SECRET, issuer="other", audience="infergrid-api")
    with pytest.raises(TokenError):
        decode_access_token(tok, secret=_TEST_SECRET, issuer="infergrid", audience="other")

    expired_tok, _ = create_access_token(
        user_id=uid,
        role="viewer",
        secret=_TEST_SECRET,
        issuer="infergrid",
        audience="infergrid-api",
        ttl_seconds=-10,
    )
    with pytest.raises(TokenError, match="expired"):
        decode_access_token(
            expired_tok, secret=_TEST_SECRET, issuer="infergrid", audience="infergrid-api"
        )

    # Refresh token helper sanity
    r1 = generate_refresh_token()
    assert r1.startswith("igr_")
    assert len(hash_opaque_token(r1)) == 64

    with pytest.raises(ValueError, match="at least 32"):
        create_access_token(
            user_id=uid, role="admin", secret="short", issuer="i", audience="a", ttl_seconds=60
        )


@pytest.mark.unit
def test_api_keys_and_rbac_permission_matrix() -> None:
    gen = generate_api_key()
    assert gen.plaintext_key.startswith(API_KEY_PREFIX)
    assert parse_api_key_public_id(gen.plaintext_key) == gen.public_id
    assert parse_api_key_public_id("invalid-prefix") is None
    assert parse_api_key_public_id(f"{API_KEY_PREFIX}bad") is None
    assert verify_api_key_digest(gen.plaintext_key, gen.key_digest) is True
    assert verify_api_key_digest(gen.plaintext_key + "x", gen.key_digest) is False
    assert digest_api_key(gen.plaintext_key) == gen.key_digest

    # Scope validation never allows exceeding owner role
    assert validate_requested_scopes(Role.VIEWER, ["models:read"]) == ["models:read"]
    with pytest.raises(ValueError, match="exceeds"):
        validate_requested_scopes(Role.VIEWER, ["models:write"])
    with pytest.raises(ValueError, match="Unknown"):
        validate_requested_scopes(Role.ADMIN, ["nuclear:launch"])
    with pytest.raises(ValueError, match="At least one"):
        validate_requested_scopes(Role.ADMIN, [])

    owner_id = uuid4()
    other_id = uuid4()
    now = datetime.now(tz=UTC)
    private_model = ModelRecord(
        id=uuid4(),
        name="Priv",
        normalized_name="priv",
        description="",
        task_type="cls",
        architecture="tiny_conv",
        created_at=now,
        updated_at=now,
        owner_user_id=owner_id,
        visibility="private",
    )
    shared_model = ModelRecord(
        id=uuid4(),
        name="Shared",
        normalized_name="shared",
        description="",
        task_type="cls",
        architecture="tiny_conv",
        created_at=now,
        updated_at=now,
        owner_user_id=owner_id,
        visibility="shared",
    )

    admin = AuthenticatedPrincipal(
        user_id=other_id, email="a@x", display_name="A", role=Role.ADMIN, auth_method="jwt"
    )
    dev_owner = AuthenticatedPrincipal(
        user_id=owner_id, email="o@x", display_name="O", role=Role.DEVELOPER, auth_method="jwt"
    )
    dev_other = AuthenticatedPrincipal(
        user_id=other_id, email="d@x", display_name="D", role=Role.DEVELOPER, auth_method="jwt"
    )
    viewer = AuthenticatedPrincipal(
        user_id=other_id, email="v@x", display_name="V", role=Role.VIEWER, auth_method="jwt"
    )
    scoped_key = AuthenticatedPrincipal(
        user_id=owner_id,
        email="o@x",
        display_name="O",
        role=Role.DEVELOPER,
        auth_method="api_key",
        api_key_id=uuid4(),
        scopes=frozenset({Permission.INFERENCE_EXECUTE}),
    )

    assert admin.can_mutate_model(private_model) is True
    assert dev_owner.can_mutate_model(private_model) is True
    assert dev_other.can_read_model(private_model) is False
    assert dev_other.can_read_model(shared_model) is True
    assert dev_other.can_mutate_model(shared_model) is False
    assert viewer.can_read_model(shared_model) is True
    assert viewer.has_permission(Permission.INFERENCE_EXECUTE) is False
    assert scoped_key.has_permission(Permission.INFERENCE_EXECUTE) is True
    assert scoped_key.has_permission(Permission.MODELS_WRITE) is False


@pytest.mark.unit
@pytest.mark.asyncio
async def test_rate_limiter_outage_fail_closed_vs_fail_open() -> None:
    policies = build_default_policies()
    assert policies["login"].limit == 5 and policies["login"].fail_closed is True
    assert policies["api"].limit == 120 and policies["api"].fail_closed is False
    assert policies["inference"].limit == 60
    assert policies["artifact_upload"].limit == 10

    with pytest.raises(ValueError):
        RateLimitPolicy(name="bad", limit=0, window_seconds=60)
    with pytest.raises(ValueError):
        RateLimitPolicy(name="bad", limit=5, window_seconds=0)

    # Disconnected Redis client
    disconnected = MagicMock()
    disconnected.client = None
    limiter = RedisRateLimiter(disconnected)
    with pytest.raises(RateLimiterUnavailableError):
        await limiter.check(policies["login"], "ip:1.2.3.4")
    res_open = await limiter.check(policies["api"], "user:1")
    assert res_open.allowed is True and res_open.degraded is True

    # Redis runtime exception
    broken_redis = AsyncMock()
    broken_redis.eval.side_effect = RedisConnectionError("connection refused")
    broken_mgr = MagicMock()
    broken_mgr.client = broken_redis
    limiter_broken = RedisRateLimiter(broken_mgr)
    with pytest.raises(RateLimiterUnavailableError):
        await limiter_broken.check(policies["login"], "ip:1.2.3.4")
    res_open2 = await limiter_broken.check(policies["api"], "user:1")
    assert res_open2.allowed is True and res_open2.degraded is True


@pytest.mark.unit
def test_pytorch_backend_artifact_integrity_and_validation(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from engine.backends.pytorch import PyTorchBackend, _build_tiny_conv_net

    with pytest.raises(ValueError, match="64-character hex"):
        BackendConfig(artifact_sha256="not-hex")
    with pytest.raises(ValueError, match="artifact_path"):
        BackendConfig(artifact_path="  ")

    m1, _, _ = _build_tiny_conv_net(seed=1)
    good_path = tmp_path / "tiny_v1.pt"
    torch.save(m1.state_dict(), good_path)
    good_sha = hashlib.sha256(good_path.read_bytes()).hexdigest()

    def _spec(path: str, sha: str | None) -> ModelSpec:
        return ModelSpec(
            identity=ModelIdentity(model_id="art_tiny", version="1.0.0"),
            architecture="tiny_conv",
            input_spec=TensorSpec(name="input", shape=(-1, 3, 8, 8), dtype=TensorDType.FLOAT32),
            output_spec=TensorSpec(name="logits", shape=(-1, 10), dtype=TensorDType.FLOAT32),
            backend_config=BackendConfig(
                backend=BackendType.PYTORCH,
                device=DeviceKind.CPU,
                precision=PrecisionPolicy(requested=PrecisionKind.FP32),
                warmup_iterations=0,
                use_pretrained=False,
                artifact_path=path,
                artifact_sha256=sha,
            ),
        )

    be = PyTorchBackend()
    meta = be.load(_spec(str(good_path), good_sha))
    assert meta.weights_id == f"artifact_sha256:{good_sha}"
    be.unload()

    # Checksum mismatch rejected
    with pytest.raises(EngineError) as exc_sha:
        be.load(_spec(str(good_path), "0" * 64))
    assert exc_sha.value.code is EngineErrorCode.BACKEND_ERROR

    # Missing file rejected
    with pytest.raises(EngineError) as exc_miss:
        be.load(_spec(str(tmp_path / "missing.pt"), None))
    assert exc_miss.value.code is EngineErrorCode.BACKEND_ERROR

    # Key mismatch rejected
    bad_keys = tmp_path / "bad_keys.pt"
    sd = m1.state_dict()
    sd.pop(next(iter(sd)))
    torch.save(sd, bad_keys)
    with pytest.raises(EngineError, match="key mismatch"):
        be.load(_spec(str(bad_keys), None))

    # Shape mismatch rejected
    bad_shape = tmp_path / "bad_shape.pt"
    sd2 = m1.state_dict()
    first_k = next(iter(sd2))
    sd2[first_k] = torch.zeros((1,))
    torch.save(sd2, bad_shape)
    with pytest.raises(EngineError, match="shape mismatch"):
        be.load(_spec(str(bad_shape), None))

    # Check protocol round-trip preserves artifact_path / artifact_sha256
    from engine.workers.protocol import model_spec_from_dict, model_spec_to_dict

    orig = _spec(str(good_path), good_sha)
    rt = model_spec_from_dict(model_spec_to_dict(orig))
    assert rt.backend_config.artifact_path == str(good_path)
    assert rt.backend_config.artifact_sha256 == good_sha
