"""Scoped InferGrid API key generation and constant-time verification."""

from __future__ import annotations

import hashlib
import hmac
import secrets
from dataclasses import dataclass

API_KEY_PREFIX = "ig_live_"


@dataclass(frozen=True)
class GeneratedApiKey:
    """Newly created API key returned ONCE to the caller at creation time."""

    public_id: str
    plaintext_key: str
    key_digest: str


def digest_api_key(plaintext_key: str) -> str:
    """Compute SHA-256 hex digest of a full API key (never persist raw keys)."""
    return hashlib.sha256(plaintext_key.encode("utf-8")).hexdigest()


def generate_api_key() -> GeneratedApiKey:
    """Create a CSPRNG-backed API key ``ig_live_<public_id>_<secret>``."""
    public_id = secrets.token_hex(6)  # 12 hex chars, unique lookup prefix
    secret_part = secrets.token_urlsafe(32)
    plaintext = f"{API_KEY_PREFIX}{public_id}_{secret_part}"
    return GeneratedApiKey(
        public_id=public_id,
        plaintext_key=plaintext,
        key_digest=digest_api_key(plaintext),
    )


def parse_api_key_public_id(plaintext_key: str) -> str | None:
    """Extract the public lookup ID from a formatted InferGrid API key."""
    if not plaintext_key.startswith(API_KEY_PREFIX):
        return None
    rest = plaintext_key[len(API_KEY_PREFIX) :]
    parts = rest.split("_", 1)
    if len(parts) != 2 or not parts[0] or not parts[1]:
        return None
    public_id = parts[0]
    if len(public_id) > 32 or not public_id.isalnum():
        return None
    return public_id


def verify_api_key_digest(plaintext_key: str, stored_digest: str) -> bool:
    """Verify an API key digest in constant time."""
    candidate = digest_api_key(plaintext_key)
    return hmac.compare_digest(candidate, stored_digest.lower())
