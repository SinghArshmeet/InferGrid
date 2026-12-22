"""Deterministic tiny labeled image fixture builder for fast CPU CI tests."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image

from evaluation.contracts import DatasetManifest, SampleRecord
from evaluation.datasets.base import compute_manifest_sha256


def build_synthetic_image_fixture(
    root: Path,
    *,
    num_classes: int = 10,
    samples_per_class: int = 2,
    image_size: tuple[int, int] = (32, 32),
    seed: int = 42,
) -> DatasetManifest:
    """Create a tiny on-disk numeric-class image dataset for unit/CI tests ONLY.

    Never used for real-world accuracy claims.
    """
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    samples: list[SampleRecord] = []
    class_counts: dict[str, int] = {}

    for cls_idx in range(num_classes):
        cls_dir = root / str(cls_idx)
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(samples_per_class):
            arr = rng.integers(0, 256, size=(image_size[1], image_size[0], 3), dtype=np.uint8)
            filename = f"img_{i:02d}.png"
            Image.fromarray(arr, mode="RGB").save(cls_dir / filename)
            samples.append(
                SampleRecord(
                    sample_id=f"{cls_idx:04d}/{filename}",
                    relative_path=f"{cls_idx}/{filename}",
                    label=cls_idx,
                    class_name=f"class_{cls_idx}",
                )
            )
        class_counts[str(cls_idx)] = samples_per_class

    samples.sort(key=lambda s: s.sample_id)
    return DatasetManifest(
        dataset_name="synthetic_fixture",
        variant="ci_only",
        source_url="local://synthetic_fixture",
        source_revision=f"seed-{seed}",
        license_note="Generated deterministic test fixture (NOT real accuracy data).",
        dataset_root=str(root.resolve()),
        num_classes=num_classes,
        total_samples=len(samples),
        expected_samples=num_classes * samples_per_class,
        expected_per_class=samples_per_class,
        archive_sha256_local=None,
        archive_sha256_published=None,
        manifest_sha256=compute_manifest_sha256(samples),
        class_counts=class_counts,
        corrupted_files=(),
        mapping_verification="synthetic_numeric_fixture",
        created_at_utc=datetime.now(tz=UTC).isoformat(),
        samples=tuple(samples),
    )
