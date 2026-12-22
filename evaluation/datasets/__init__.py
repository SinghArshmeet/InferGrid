"""Labeled dataset interfaces, deterministic samplers, ImageNetV2 loader, and CI fixtures."""

from evaluation.datasets.base import (
    compute_manifest_sha256,
    select_profile_samples,
    validate_numeric_class_mapping,
)
from evaluation.datasets.fixtures import build_synthetic_image_fixture
from evaluation.datasets.imagenet_v2 import (
    build_imagenet_v2_manifest,
    download_imagenet_v2,
    extract_tar_safely,
    load_or_build_imagenet_v2_manifest,
)

__all__ = [
    "build_imagenet_v2_manifest",
    "build_synthetic_image_fixture",
    "compute_manifest_sha256",
    "download_imagenet_v2",
    "extract_tar_safely",
    "load_or_build_imagenet_v2_manifest",
    "select_profile_samples",
    "validate_numeric_class_mapping",
]
