"""Bounded, atomic, lock-protected TensorRT engine cache (distinct from timing cache)."""

from __future__ import annotations

import fcntl
import json
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

from engine.tensorrt.contracts import (
    TensorRTEngineManifest,
    compute_file_sha256,
    manifest_path_for,
)

DEFAULT_CACHE_MAX_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB default engine cache budget


def _fsync_dir(path: Path) -> None:
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class TensorRTEngineCache:
    """Manages compiled ``.engine`` + ``.manifest.json`` pairs and a separate timing cache.

    Guarantees:
    - Engine cache and TensorRT timing cache live in strictly separate subdirectories.
    - Per-key POSIX ``flock`` prevents duplicate simultaneous builds of identical configs.
    - Atomic write + fsync + ``os.replace`` prevents partially written entries.
    - Interrupted ``.tmp`` leftovers are cleaned up automatically on lookup/startup.
    - Strict bounded disk budget with LRU eviction by file mtime.
    """

    def __init__(
        self,
        root_dir: Path,
        *,
        max_bytes: int = DEFAULT_CACHE_MAX_BYTES,
    ) -> None:
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        self.root_dir = root_dir.resolve()
        self.engines_dir = self.root_dir / "engines"
        self.timing_cache_dir = self.root_dir / "timing_cache"
        self.locks_dir = self.root_dir / "locks"
        self.max_bytes = int(max_bytes)
        self.engines_dir.mkdir(parents=True, exist_ok=True)
        self.timing_cache_dir.mkdir(parents=True, exist_ok=True)
        self.locks_dir.mkdir(parents=True, exist_ok=True)

    def engine_path(self, cache_key: str) -> Path:
        return self.engines_dir / f"{cache_key}.engine"

    def manifest_path(self, cache_key: str) -> Path:
        return manifest_path_for(self.engine_path(cache_key))

    def timing_cache_path(self, *, tensorrt_version: str, compute_capability: str) -> Path:
        safe_trt = tensorrt_version.replace(".", "_").replace("/", "_")
        safe_cc = compute_capability.replace(".", "_")
        return self.timing_cache_dir / f"trt_{safe_trt}_sm{safe_cc}.timing.cache"

    @contextmanager
    def build_lock(self, cache_key: str) -> Iterator[None]:
        """Serialize concurrent builds for the same deterministic cache key."""
        lock_file = self.locks_dir / f"{cache_key}.lock"
        with lock_file.open("a+", encoding="utf-8") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    def cleanup_stale_temps(self) -> int:
        """Remove uncommitted temporary build files left by interrupted compilations."""
        removed = 0
        for directory in (self.engines_dir, self.timing_cache_dir):
            for entry in directory.glob("*.tmp*"):
                if entry.is_file():
                    entry.unlink(missing_ok=True)
                    removed += 1
        return removed

    def get_verified(
        self,
        cache_key: str,
        *,
        signing_key: str | None = None,
        require_signature: bool = True,
        current_tensorrt_version: str | None = None,
        current_compute_capability: str | None = None,
        expected_source_onnx_sha256: str | None = None,
    ) -> tuple[Path, TensorRTEngineManifest] | None:
        """Return ``(engine_path, manifest)`` only when fully valid and authenticated."""
        eng = self.engine_path(cache_key)
        man_path = self.manifest_path(cache_key)
        if not eng.is_file() or not man_path.is_file():
            return None
        try:
            manifest = TensorRTEngineManifest.from_json_file(man_path)
            manifest.verify_before_deserialize(
                eng,
                signing_key=signing_key,
                require_signature=require_signature,
                expected_source_onnx_sha256=expected_source_onnx_sha256,
                current_tensorrt_version=current_tensorrt_version,
                current_compute_capability=current_compute_capability,
            )
            if manifest.cache_key != cache_key.lower():
                return None
        except Exception:
            return None
        # Refresh mtime for simple LRU accounting.
        with suppress(OSError):
            os.utime(eng, None)
        return eng, manifest

    def put_atomic(
        self,
        cache_key: str,
        *,
        engine_bytes: bytes,
        manifest: TensorRTEngineManifest,
    ) -> tuple[Path, Path]:
        """Atomically publish engine bytes and manifest JSON, then enforce cache budget."""
        eng_dest = self.engine_path(cache_key)
        man_dest = self.manifest_path(cache_key)
        if not engine_bytes:
            raise ValueError("engine_bytes must not be empty")

        eng_tmp_fd, eng_tmp_name = tempfile.mkstemp(
            prefix=f".{cache_key}.", suffix=".tmp", dir=str(self.engines_dir)
        )
        man_tmp_fd, man_tmp_name = tempfile.mkstemp(
            prefix=f".{cache_key}.", suffix=".manifest.tmp", dir=str(self.engines_dir)
        )
        eng_tmp = Path(eng_tmp_name)
        man_tmp = Path(man_tmp_name)
        try:
            with os.fdopen(eng_tmp_fd, "wb") as fh:
                fh.write(engine_bytes)
                fh.flush()
                os.fsync(fh.fileno())
            actual_sha = compute_file_sha256(eng_tmp)
            if actual_sha != manifest.engine_sha256:
                raise ValueError(
                    f"Manifest engine_sha256 mismatch ({manifest.engine_sha256} != {actual_sha})"
                )
            with os.fdopen(man_tmp_fd, "w", encoding="utf-8") as fh:
                fh.write(manifest.to_json())
                fh.flush()
                os.fsync(fh.fileno())
            # Publish engine first, then manifest atomically so manifest presence commits entry.
            os.replace(eng_tmp, eng_dest)
            os.replace(man_tmp, man_dest)
            _fsync_dir(self.engines_dir)
        except Exception:
            eng_tmp.unlink(missing_ok=True)
            man_tmp.unlink(missing_ok=True)
            raise

        self.evict_if_needed(preserve_keys={cache_key})
        return eng_dest, man_dest

    def save_timing_cache_atomic(
        self, *, tensorrt_version: str, compute_capability: str, cache_bytes: bytes
    ) -> Path:
        dest = self.timing_cache_path(
            tensorrt_version=tensorrt_version, compute_capability=compute_capability
        )
        fd, tmp_name = tempfile.mkstemp(
            prefix=".timing.", suffix=".tmp", dir=str(self.timing_cache_dir)
        )
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(cache_bytes)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, dest)
            _fsync_dir(self.timing_cache_dir)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
        return dest

    def total_engine_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.engines_dir.glob("*.engine") if p.is_file())

    def evict_if_needed(self, *, preserve_keys: set[str] | None = None) -> int:
        """Evict least-recently-used engine entries until total size fits ``max_bytes``."""
        preserve = {k.lower() for k in (preserve_keys or set())}
        entries: list[tuple[float, int, Path]] = []
        total = 0
        for eng in self.engines_dir.glob("*.engine"):
            if not eng.is_file():
                continue
            st = eng.stat()
            total += st.st_size
            if eng.stem.lower() not in preserve:
                entries.append((st.st_mtime, st.st_size, eng))

        if total <= self.max_bytes:
            return 0
        entries.sort(key=lambda item: item[0])
        evicted = 0
        for _, size, eng in entries:
            if total <= self.max_bytes:
                break
            man = manifest_path_for(eng)
            eng.unlink(missing_ok=True)
            man.unlink(missing_ok=True)
            total -= size
            evicted += 1
        return evicted

    def summary(self) -> dict[str, object]:
        engines = sorted(p for p in self.engines_dir.glob("*.engine") if p.is_file())
        timing_files = sorted(p for p in self.timing_cache_dir.glob("*.cache") if p.is_file())
        valid_manifests = 0
        for eng in engines:
            man = manifest_path_for(eng)
            if man.is_file():
                try:
                    data = json.loads(man.read_text(encoding="utf-8"))
                    if isinstance(data, dict) and data.get("engine_sha256"):
                        valid_manifests += 1
                except (OSError, json.JSONDecodeError):
                    pass
        return {
            "root_dir": str(self.root_dir),
            "engine_count": len(engines),
            "valid_manifests": valid_manifests,
            "total_engine_bytes": sum(p.stat().st_size for p in engines),
            "max_bytes": self.max_bytes,
            "timing_cache_files": len(timing_files),
            "timing_cache_bytes": sum(p.stat().st_size for p in timing_files),
        }
