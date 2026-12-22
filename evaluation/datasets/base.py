"""Dataset manifest helpers, numeric label validation, and deterministic sampling."""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from collections.abc import Sequence

from evaluation.config import PROFILE_SAMPLE_COUNTS
from evaluation.contracts import DatasetManifest, EvaluationProfile, SampleRecord


def validate_numeric_class_mapping(
    class_dir_names: Sequence[str],
    *,
    expected_num_classes: int,
    reference_categories: Sequence[str] | None = None,
) -> list[tuple[int, str]]:
    """Parse directory names as integers and validate contiguous ``[0, C-1]`` range.

    Prevents the classic lexicographic bug where ``"10"`` sorts before ``"2"``.
    Rejects non-numeric directory names, duplicates, missing labels, and
    out-of-range indices before any evaluation runs.
    """
    if not class_dir_names:
        raise ValueError("Dataset contains no class directories")

    parsed: dict[int, str] = {}
    for name in class_dir_names:
        if not name.isdigit():
            raise ValueError(
                f"Non-numeric class directory name '{name}'; numeric label mapping required"
            )
        idx = int(name)
        if idx < 0 or idx >= expected_num_classes:
            raise ValueError(
                f"Class index {idx} (dir '{name}') out of range [0, {expected_num_classes - 1}]"
            )
        if idx in parsed:
            raise ValueError(f"Duplicate numeric class index {idx} mapped from dir '{name}'")
        parsed[idx] = name

    missing = set(range(expected_num_classes)) - set(parsed.keys())
    if missing:
        preview = sorted(missing)[:10]
        raise ValueError(
            f"Missing {len(missing)} class directories (expected {expected_num_classes}); "
            f"first missing: {preview}"
        )

    if reference_categories is not None and len(reference_categories) != expected_num_classes:
        raise ValueError(
            f"Reference category count {len(reference_categories)} != "
            f"expected_num_classes {expected_num_classes}"
        )

    return [(idx, parsed[idx]) for idx in range(expected_num_classes)]


def compute_manifest_sha256(samples: Sequence[SampleRecord]) -> str:
    """Compute a stable SHA-256 digest over ordered ``(sample_id, relative_path, label)``."""
    h = hashlib.sha256()
    for s in samples:
        line = json.dumps(
            [s.sample_id, s.relative_path, s.label],
            separators=(",", ":"),
        ).encode("utf-8")
        h.update(line)
        h.update(b"\n")
    return h.hexdigest()


def select_profile_samples(
    manifest: DatasetManifest,
    profile: EvaluationProfile,
    *,
    seed: int = 42,
    max_samples: int | None = None,
) -> list[SampleRecord]:
    """Select deterministic, reproducible labeled samples for SMOKE/QUICK/FULL profiles.

    - ``FULL``: all samples in deterministic ``sample_id`` order.
    - ``QUICK``: 1 deterministic sample per class (1,000 for ImageNetV2).
    - ``SMOKE``: 100 samples spanning evenly spaced classes (1 per selected class).
    """
    all_samples = sorted(manifest.samples, key=lambda s: s.sample_id)
    target = max_samples if max_samples is not None else PROFILE_SAMPLE_COUNTS[profile]

    if profile is EvaluationProfile.FULL and (
        max_samples is None or max_samples >= len(all_samples)
    ):
        return all_samples

    by_class: dict[int, list[SampleRecord]] = defaultdict(list)
    for s in all_samples:
        by_class[s.label].append(s)

    rng = random.Random(seed)  # noqa: S311 — reproducible non-crypto evaluation sampling
    ordered_classes = sorted(by_class.keys())

    # Shuffle intra-class order deterministically so every class contributes fairly.
    shuffled_by_class: dict[int, list[SampleRecord]] = {}
    for cls_idx in ordered_classes:
        items = list(by_class[cls_idx])
        rng.shuffle(items)
        shuffled_by_class[cls_idx] = items

    selected: list[SampleRecord] = []
    if target <= len(ordered_classes):
        # Evenly spaced class indices covering the full [0, C-1] range.
        step = len(ordered_classes) / float(target)
        chosen_classes = [
            ordered_classes[min(int(i * step), len(ordered_classes) - 1)] for i in range(target)
        ]
        for cls_idx in chosen_classes:
            selected.append(shuffled_by_class[cls_idx][0])
    else:
        # Round-robin across classes until reaching target or exhausting dataset.
        depth = 0
        while len(selected) < target:
            added_any = False
            for cls_idx in ordered_classes:
                items = shuffled_by_class[cls_idx]
                if depth < len(items):
                    selected.append(items[depth])
                    added_any = True
                    if len(selected) >= target:
                        break
            if not added_any:
                break
            depth += 1

    selected.sort(key=lambda s: (s.label, s.sample_id))
    return selected
