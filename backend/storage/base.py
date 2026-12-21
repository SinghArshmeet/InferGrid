"""Backend-neutral artifact storage interface (future S3/R2 compatible)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class StoredArtifactMetadata:
    """Metadata describing an artifact stored inside an ``ArtifactStore``."""

    storage_backend: str
    storage_key: str
    sha256_digest: str
    size_bytes: int
    deduplicated: bool = False


class ArtifactStore(ABC):
    """Abstract binary artifact store keeping model weights outside PostgreSQL."""

    @property
    @abstractmethod
    def backend_name(self) -> str:
        """Stable identifier such as ``'local'`` (or future ``'s3'`` / ``'r2'``)."""

    @abstractmethod
    def put(
        self,
        source_path: Path,
        *,
        expected_sha256: str | None = None,
    ) -> StoredArtifactMetadata:
        """Stream, verify, and atomically commit an artifact from ``source_path``."""

    @abstractmethod
    def get(self, storage_key: str) -> Path:
        """Return a verified local path to the stored artifact bytes."""

    @abstractmethod
    def exists(self, storage_key: str) -> bool:
        """Return ``True`` if ``storage_key`` exists and passes safety checks."""

    @abstractmethod
    def verify(self, storage_key: str, expected_sha256: str) -> bool:
        """Stream-verify stored artifact digest against ``expected_sha256``."""

    @abstractmethod
    def get_metadata(self, storage_key: str) -> StoredArtifactMetadata:
        """Return size and SHA-256 metadata for ``storage_key``."""

    @abstractmethod
    def delete_unreferenced(self, referenced_keys: set[str]) -> list[str]:
        """Delete only artifacts not present in ``referenced_keys`` (explicit action)."""

    @abstractmethod
    def list_keys(self) -> Iterable[str]:
        """Yield all committed storage keys (excluding incomplete staging files)."""
