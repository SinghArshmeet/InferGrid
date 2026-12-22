"""Official ImageNetV2 MatchedFrequency acquisition, safe extraction, and manifest builder."""

from __future__ import annotations

import hashlib
import json
import os
import tarfile
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PIL import Image

from evaluation.config import DEFAULT_CACHE_ROOT, IMAGENET_V2_MATCHED_FREQ_META
from evaluation.contracts import DatasetManifest, SampleRecord
from evaluation.datasets.base import compute_manifest_sha256, validate_numeric_class_mapping

_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Stream-compute SHA-256 hex digest of a local file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def extract_tar_safely(archive_path: Path, target_dir: Path) -> Path:
    """Safely extract a ``.tar.gz`` archive, rejecting traversal, symlinks, and devices."""
    target_resolved = target_dir.resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, mode="r:*") as tf:
        for member in tf.getmembers():
            if member.issym() or member.islnk() or member.isdev():
                raise ValueError(f"Refusing unsafe tar entry '{member.name}' (link/device)")
            member_path = Path(member.name)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise ValueError(f"Refusing path-traversal tar entry '{member.name}'")
            dest = (target_resolved / member_path).resolve()
            if not dest.is_relative_to(target_resolved):
                raise ValueError(f"Tar entry escapes target dir: '{member.name}'")
        tf.extractall(path=target_resolved)  # noqa: S202 — every member validated above
    return target_resolved


def download_imagenet_v2(
    dataset_root: Path | None = None,
    *,
    meta: dict[str, Any] = IMAGENET_V2_MATCHED_FREQ_META,
    verify_images: bool = True,
) -> DatasetManifest:
    """Download, SHA-256 verify, safely extract, and manifest ImageNetV2 MatchedFrequency."""
    root = (dataset_root or (DEFAULT_CACHE_ROOT / "imagenetv2")).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    archive_path = root / str(meta["filename"])
    part_path = archive_path.with_suffix(archive_path.suffix + ".part")
    url = str(meta["download_url"])
    if not url.startswith("https://"):
        raise ValueError(f"Refusing non-HTTPS dataset URL: {url}")

    published_sha = str(meta["lfs_oid_sha256"])

    # Resumable download into .part file before atomic rename.
    if not archive_path.exists():
        existing_bytes = part_path.stat().st_size if part_path.exists() else 0
        headers = {"Range": f"bytes={existing_bytes}-"} if existing_bytes > 0 else {}
        req = urllib.request.Request(url, headers=headers)  # noqa: S310 — validated https://
        with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310
            mode = "ab" if existing_bytes > 0 and getattr(resp, "status", 200) == 206 else "wb"
            with part_path.open(mode) as out:
                while chunk := resp.read(1024 * 1024):
                    out.write(chunk)
        os.replace(part_path, archive_path)

    local_sha = sha256_file(archive_path)
    if local_sha != published_sha:
        raise ValueError(
            f"Archive SHA-256 mismatch for {archive_path.name}: "
            f"local={local_sha}, hf_lfs_oid={published_sha}"
        )

    extracted_dir = root / str(meta["extracted_dirname"])
    if not extracted_dir.exists():
        extract_tar_safely(archive_path, root)

    manifest = build_imagenet_v2_manifest(
        extracted_dir,
        meta=meta,
        archive_sha256_local=local_sha,
        verify_images=verify_images,
    )
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest.to_dict(), indent=2), encoding="utf-8")
    return manifest


def build_imagenet_v2_manifest(
    dataset_dir: Path,
    *,
    meta: dict[str, Any] = IMAGENET_V2_MATCHED_FREQ_META,
    archive_sha256_local: str | None = None,
    reference_categories: list[str] | None = None,
    verify_images: bool = True,
    strict_counts: bool = True,
) -> DatasetManifest:
    """Validate directory layout, numeric labels, image integrity, and build manifest."""
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"ImageNetV2 extracted directory not found: {dataset_dir}")

    expected_classes = int(meta["num_classes"])
    expected_samples = int(meta["expected_samples"])
    expected_per_class = int(meta["expected_per_class"])

    class_dirs = [p.name for p in dataset_dir.iterdir() if p.is_dir()]
    ordered_classes = validate_numeric_class_mapping(
        class_dirs,
        expected_num_classes=expected_classes,
        reference_categories=reference_categories,
    )

    samples: list[SampleRecord] = []
    corrupted: list[str] = []
    class_counts: dict[str, int] = {}

    for cls_idx, dir_name in ordered_classes:
        cls_path = dataset_dir / dir_name
        files = sorted(
            (
                p
                for p in cls_path.iterdir()
                if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
            ),
            key=lambda p: p.name,
        )
        valid_count = 0
        for img_path in files:
            rel = f"{dir_name}/{img_path.name}"
            if verify_images:
                try:
                    with Image.open(img_path) as im:
                        im.verify()
                except Exception:
                    corrupted.append(rel)
                    continue
            cls_name = reference_categories[cls_idx] if reference_categories is not None else None
            samples.append(
                SampleRecord(
                    sample_id=f"{cls_idx:04d}/{img_path.name}",
                    relative_path=rel,
                    label=cls_idx,
                    class_name=cls_name,
                )
            )
            valid_count += 1
        class_counts[str(cls_idx)] = valid_count

    if strict_counts:
        if corrupted:
            raise ValueError(
                f"Detected {len(corrupted)} corrupted image(s); first 5: {corrupted[:5]}"
            )
        if len(samples) != expected_samples:
            raise ValueError(
                f"Sample count mismatch: found {len(samples)}, expected {expected_samples}"
            )
        bad_classes = {k: v for k, v in class_counts.items() if v != expected_per_class}
        if bad_classes:
            preview = dict(list(bad_classes.items())[:10])
            raise ValueError(f"Per-class count mismatch (expected {expected_per_class}): {preview}")

    samples.sort(key=lambda s: s.sample_id)
    manifest_sha = compute_manifest_sha256(samples)

    return DatasetManifest(
        dataset_name=str(meta["dataset_name"]),
        variant=str(meta["variant"]),
        source_url=str(meta["download_url"]),
        source_revision=str(meta["source_revision"]),
        license_note=str(meta["license_note"]),
        dataset_root=str(dataset_dir.resolve()),
        num_classes=expected_classes,
        total_samples=len(samples),
        expected_samples=expected_samples,
        expected_per_class=expected_per_class,
        archive_sha256_local=archive_sha256_local,
        archive_sha256_published=str(meta["lfs_oid_sha256"]),
        manifest_sha256=manifest_sha,
        class_counts=class_counts,
        corrupted_files=tuple(corrupted),
        mapping_verification=(
            "numeric_dir_int_parse_verified_0_to_999"
            + ("_with_torchvision_categories" if reference_categories else "")
        ),
        created_at_utc=datetime.now(tz=UTC).isoformat(),
        samples=tuple(samples),
    )


def load_or_build_imagenet_v2_manifest(
    dataset_root: Path | None = None,
    *,
    reference_categories: list[str] | None = None,
    verify_images: bool = True,
) -> DatasetManifest:
    """Load cached ``manifest.json`` if present, otherwise build from extracted directory."""
    root = (dataset_root or (DEFAULT_CACHE_ROOT / "imagenetv2")).expanduser().resolve()
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        samples = tuple(SampleRecord(**s) for s in raw["samples"])
        return DatasetManifest(
            dataset_name=str(raw["dataset_name"]),
            variant=str(raw["variant"]),
            source_url=str(raw["source_url"]),
            source_revision=str(raw["source_revision"]),
            license_note=str(raw["license_note"]),
            dataset_root=str(raw["dataset_root"]),
            num_classes=int(raw["num_classes"]),
            total_samples=int(raw["total_samples"]),
            expected_samples=raw.get("expected_samples"),
            expected_per_class=raw.get("expected_per_class"),
            archive_sha256_local=raw.get("archive_sha256_local"),
            archive_sha256_published=raw.get("archive_sha256_published"),
            manifest_sha256=str(raw["manifest_sha256"]),
            class_counts={str(k): int(v) for k, v in raw["class_counts"].items()},
            corrupted_files=tuple(str(x) for x in raw.get("corrupted_files", ())),
            mapping_verification=str(raw["mapping_verification"]),
            created_at_utc=str(raw["created_at_utc"]),
            samples=samples,
        )

    extracted = root / str(IMAGENET_V2_MATCHED_FREQ_META["extracted_dirname"])
    archive_path = root / str(IMAGENET_V2_MATCHED_FREQ_META["filename"])
    local_sha = sha256_file(archive_path) if archive_path.exists() else None
    manifest = build_imagenet_v2_manifest(
        extracted,
        archive_sha256_local=local_sha,
        reference_categories=reference_categories,
        verify_images=verify_images,
    )
    manifest_path.write_text(json.dumps(manifest.to_dict(), indent=2), encoding="utf-8")
    return manifest
