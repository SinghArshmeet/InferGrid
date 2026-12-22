"""Default configuration, verified dataset metadata, and versioned quality policies."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from evaluation.contracts import EvaluationProfile, QualityThresholdPolicy

DEFAULT_CACHE_ROOT = Path.home() / ".cache" / "infergrid" / "datasets"
DEFAULT_RESULTS_ROOT = Path("evaluation") / "results"

PROFILE_SAMPLE_COUNTS: dict[EvaluationProfile, int] = {
    EvaluationProfile.SMOKE: 100,
    EvaluationProfile.QUICK: 1000,
    EvaluationProfile.FULL: 10000,
}

# Verified official distribution recommended by https://github.com/modestyachts/ImageNetV2.
# Note: SHA-256 is the Hugging Face Git LFS object ID reported by the repository API at
# commit d626240be2538720e83103a0e1178d24aca8b12c (not a separately signed PGP digest).
IMAGENET_V2_MATCHED_FREQ_META: dict[str, Any] = {
    "dataset_name": "imagenet_v2",
    "variant": "matched-frequency",
    "repo_url": "https://huggingface.co/datasets/vaishaal/ImageNetV2",
    "github_ref": "https://github.com/modestyachts/ImageNetV2",
    "source_revision": "d626240be2538720e83103a0e1178d24aca8b12c",
    "filename": "imagenetv2-matched-frequency.tar.gz",
    "download_url": (
        "https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/"
        "d626240be2538720e83103a0e1178d24aca8b12c/imagenetv2-matched-frequency.tar.gz"
    ),
    "expected_size_bytes": 1_264_079_360,
    "lfs_oid_sha256": "f0c37fdf925916b19ea1323cd9a2208cdb6959ba2c32eef2a7fc393835c9ca7c",
    "num_classes": 1000,
    "expected_samples": 10_000,
    "expected_per_class": 10,
    "extracted_dirname": "imagenetv2-matched-frequency-format-val",
    "license_note": (
        "Code MIT-licensed; images collected from Flickr under original creator licenses "
        "for non-commercial research use comparable to ImageNet guidelines."
    ),
}

DEFAULT_QUALITY_POLICY_V1 = QualityThresholdPolicy(
    policy_version="accuracy_eval_v1",
    max_top1_drop_pp=1.0,
    max_top5_drop_pp=0.5,
    min_top1_agreement=0.99,
    min_samples_for_verdict=100,
)
