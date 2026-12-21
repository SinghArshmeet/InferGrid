"""Streaming SHA-256 digest calculation and verification helpers."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import BinaryIO

DEFAULT_CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming buffer
_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")


def validate_sha256_hex(digest: str) -> str:
    """Validate and normalize a 64-character hexadecimal SHA-256 digest."""
    normalized = digest.strip().lower()
    if not _SHA256_HEX.match(normalized):
        raise ValueError("SHA-256 digest must be exactly 64 lowercase hexadecimal characters.")
    return normalized


def compute_sha256_stream(
    stream: BinaryIO, chunk_size: int = DEFAULT_CHUNK_BYTES
) -> tuple[str, int]:
    """Stream-compute ``(sha256_hex, byte_count)`` from a binary stream."""
    hasher = hashlib.sha256()
    total = 0
    while chunk := stream.read(chunk_size):
        hasher.update(chunk)
        total += len(chunk)
    return hasher.hexdigest(), total


def compute_sha256_file(path: Path, chunk_size: int = DEFAULT_CHUNK_BYTES) -> tuple[str, int]:
    """Stream-compute ``(sha256_hex, byte_count)`` for a file on disk."""
    with path.open("rb") as f:
        return compute_sha256_stream(f, chunk_size=chunk_size)


def verify_file_sha256(path: Path, expected_sha256: str) -> tuple[bool, str]:
    """Return ``(matches, actual_digest)`` comparing file contents to expected SHA-256."""
    expected = validate_sha256_hex(expected_sha256)
    actual, _ = compute_sha256_file(path)
    return actual == expected, actual
