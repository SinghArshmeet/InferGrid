"""Hardened content-addressed local filesystem artifact store."""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import uuid
from collections.abc import Iterable
from pathlib import Path

from backend.registry.exceptions import RegistryError, RegistryErrorCode
from backend.storage.base import ArtifactStore, StoredArtifactMetadata
from backend.storage.integrity import (
    DEFAULT_CHUNK_BYTES,
    compute_sha256_file,
    validate_sha256_hex,
)

_STORAGE_KEY_PATTERN = re.compile(r"^sha256/[0-9a-f]{2}/[0-9a-f]{64}\.bin$")


def build_content_addressed_key(sha256_digest: str) -> str:
    """Derive deterministic internal storage key from a validated SHA-256 digest."""
    digest = validate_sha256_hex(sha256_digest)
    return f"sha256/{digest[:2]}/{digest}.bin"


class LocalArtifactStore(ArtifactStore):
    """Local content-addressed artifact store with atomic staging and safety checks.

    Security & reliability properties:
    - Generated internal storage keys prevent caller-controlled path injection.
    - Rejects path traversal attempts and symbolic links inside storage root.
    - Streams bytes through a temporary staging file inside ``<root>/.staging/``
      so ``os.replace()`` finalizes atomically on the same filesystem.
    - Enforces configurable ``max_artifact_bytes`` while streaming.
    - Cleans up staging files on failure or size overflow.
    """

    def __init__(
        self,
        root_dir: str | Path,
        *,
        max_artifact_bytes: int = 2 * 1024 * 1024 * 1024,  # 2 GiB default
        chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    ) -> None:
        if max_artifact_bytes <= 0:
            raise ValueError("max_artifact_bytes must be positive")
        if chunk_bytes <= 0:
            raise ValueError("chunk_bytes must be positive")
        self._root = Path(root_dir).expanduser().resolve()
        self._staging_dir = self._root / ".staging"
        self._objects_dir = self._root / "sha256"
        self._max_artifact_bytes = max_artifact_bytes
        self._chunk_bytes = chunk_bytes
        self._root.mkdir(parents=True, exist_ok=True)
        self._staging_dir.mkdir(parents=True, exist_ok=True)
        self._objects_dir.mkdir(parents=True, exist_ok=True)

    @property
    def backend_name(self) -> str:
        return "local"

    @property
    def root_dir(self) -> Path:
        return self._root

    def _resolve_key_path(self, storage_key: str) -> Path:
        if not _STORAGE_KEY_PATTERN.match(storage_key):
            raise RegistryError(
                RegistryErrorCode.INVALID_STORAGE_KEY,
                f"Invalid artifact storage key '{storage_key}'.",
            )
        candidate = self._root / storage_key
        # Reject symlinks before resolving to prevent escaping root.
        if candidate.is_symlink():
            raise RegistryError(
                RegistryErrorCode.INVALID_STORAGE_KEY,
                f"Symbolic link artifacts are disallowed: '{storage_key}'.",
            )
        resolved = candidate.resolve(strict=False)
        if not resolved.is_relative_to(self._root):
            raise RegistryError(
                RegistryErrorCode.INVALID_STORAGE_KEY,
                f"Storage key escapes storage root: '{storage_key}'.",
            )
        return resolved

    def put(
        self,
        source_path: Path,
        *,
        expected_sha256: str | None = None,
    ) -> StoredArtifactMetadata:
        src = Path(source_path)
        if src.is_symlink():
            raise RegistryError(
                RegistryErrorCode.INVALID_INPUT,
                "Refusing to ingest symbolic link as artifact source.",
            )
        if not src.exists() or not src.is_file():
            raise RegistryError(
                RegistryErrorCode.ARTIFACT_MISSING,
                f"Artifact source file does not exist: '{src}'.",
            )

        expected = validate_sha256_hex(expected_sha256) if expected_sha256 is not None else None
        staging_path = self._staging_dir / f".upload-{uuid.uuid4().hex}.tmp"
        hasher = hashlib.sha256()
        total_bytes = 0

        try:
            with src.open("rb") as in_f, staging_path.open("wb") as out_f:
                while chunk := in_f.read(self._chunk_bytes):
                    total_bytes += len(chunk)
                    if total_bytes > self._max_artifact_bytes:
                        raise RegistryError(
                            RegistryErrorCode.ARTIFACT_TOO_LARGE,
                            f"Artifact exceeds maximum allowed size "
                            f"({self._max_artifact_bytes} bytes).",
                        )
                    hasher.update(chunk)
                    out_f.write(chunk)
                out_f.flush()
                os.fsync(out_f.fileno())

            if total_bytes == 0:
                raise RegistryError(
                    RegistryErrorCode.INVALID_INPUT,
                    "Artifact file must not be empty.",
                )

            actual_digest = hasher.hexdigest()
            if expected is not None and actual_digest != expected:
                raise RegistryError(
                    RegistryErrorCode.CHECKSUM_MISMATCH,
                    f"Artifact SHA-256 mismatch: expected {expected}, got {actual_digest}.",
                )

            storage_key = build_content_addressed_key(actual_digest)
            dest = self._resolve_key_path(storage_key)
            dest.parent.mkdir(parents=True, exist_ok=True)

            deduplicated = False
            if dest.exists():
                existing_digest, _ = compute_sha256_file(dest, self._chunk_bytes)
                if existing_digest == actual_digest:
                    deduplicated = True
                    staging_path.unlink(missing_ok=True)
                else:
                    raise RegistryError(
                        RegistryErrorCode.ARTIFACT_CORRUPT,
                        f"Existing artifact at '{storage_key}' failed integrity verification.",
                    )
            else:
                os.replace(staging_path, dest)

            return StoredArtifactMetadata(
                storage_backend=self.backend_name,
                storage_key=storage_key,
                sha256_digest=actual_digest,
                size_bytes=total_bytes,
                deduplicated=deduplicated,
            )
        except Exception:
            with contextlib.suppress(OSError):
                staging_path.unlink(missing_ok=True)
            raise

    def get(self, storage_key: str) -> Path:
        path = self._resolve_key_path(storage_key)
        if not path.exists() or not path.is_file():
            raise RegistryError(
                RegistryErrorCode.ARTIFACT_MISSING,
                f"Artifact not found for storage key '{storage_key}'.",
            )
        return path

    def exists(self, storage_key: str) -> bool:
        try:
            path = self._resolve_key_path(storage_key)
        except RegistryError:
            return False
        return path.exists() and path.is_file()

    def verify(self, storage_key: str, expected_sha256: str) -> bool:
        expected = validate_sha256_hex(expected_sha256)
        path = self.get(storage_key)
        actual, _ = compute_sha256_file(path, self._chunk_bytes)
        return actual == expected

    def get_metadata(self, storage_key: str) -> StoredArtifactMetadata:
        path = self.get(storage_key)
        digest, size_bytes = compute_sha256_file(path, self._chunk_bytes)
        return StoredArtifactMetadata(
            storage_backend=self.backend_name,
            storage_key=storage_key,
            sha256_digest=digest,
            size_bytes=size_bytes,
            deduplicated=False,
        )

    def list_keys(self) -> Iterable[str]:
        if not self._objects_dir.exists():
            return
        for path in sorted(self._objects_dir.rglob("*.bin")):
            if path.is_symlink() or not path.is_file():
                continue
            rel = path.relative_to(self._root).as_posix()
            if _STORAGE_KEY_PATTERN.match(rel):
                yield rel

    def delete_unreferenced(self, referenced_keys: set[str]) -> list[str]:
        deleted: list[str] = []
        for key in list(self.list_keys()):
            if key not in referenced_keys:
                path = self._resolve_key_path(key)
                path.unlink(missing_ok=True)
                path.with_suffix(".manifest.json").unlink(missing_ok=True)
                deleted.append(key)
        return deleted

    def cleanup_staging(self) -> int:
        """Remove any leftover temporary staging files from interrupted uploads."""
        removed = 0
        for p in self._staging_dir.glob(".upload-*.tmp"):
            with contextlib.suppress(OSError):
                p.unlink()
                removed += 1
        return removed
