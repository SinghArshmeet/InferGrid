"""Registry validation rules, normalization, and lifecycle transitions."""

from __future__ import annotations

import re

from backend.registry.contracts import VersionStatus
from backend.registry.exceptions import RegistryError, RegistryErrorCode

_NORMALIZED_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,126}[a-z0-9]$")
_TAG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,62}$")

ALLOWED_VERSION_TRANSITIONS: dict[VersionStatus, frozenset[VersionStatus]] = {
    VersionStatus.REGISTERED: frozenset(
        {
            VersionStatus.VALIDATING,
            VersionStatus.FAILED,
            VersionStatus.ARCHIVED,
        }
    ),
    VersionStatus.VALIDATING: frozenset(
        {
            VersionStatus.READY,
            VersionStatus.FAILED,
            VersionStatus.ARCHIVED,
        }
    ),
    VersionStatus.READY: frozenset({VersionStatus.ARCHIVED}),
    VersionStatus.FAILED: frozenset(
        {
            VersionStatus.VALIDATING,
            VersionStatus.ARCHIVED,
        }
    ),
    VersionStatus.ARCHIVED: frozenset(),
}


def normalize_model_name(name: str) -> str:
    """Normalize a model name to lowercase canonical form and validate syntax."""
    normalized = name.strip().lower().replace(" ", "-")
    if not _NORMALIZED_NAME_RE.match(normalized):
        raise RegistryError(
            RegistryErrorCode.INVALID_INPUT,
            f"Invalid model name '{name}'. Must normalize to 3-128 chars matching "
            "[a-z0-9][a-z0-9._-]*[a-z0-9].",
        )
    return normalized


def validate_version_tag(tag: str) -> str:
    """Normalize and validate a searchable version tag."""
    normalized = tag.strip().lower()
    if not _TAG_RE.match(normalized):
        raise RegistryError(
            RegistryErrorCode.INVALID_INPUT,
            f"Invalid version tag '{tag}'. Use 1-63 lowercase chars [a-z0-9._-].",
        )
    return normalized


def ensure_version_transition(current: VersionStatus, target: VersionStatus) -> None:
    """Raise ``INVALID_STATE_TRANSITION`` if ``current -> target`` is disallowed."""
    if target not in ALLOWED_VERSION_TRANSITIONS[current]:
        raise RegistryError(
            RegistryErrorCode.INVALID_STATE_TRANSITION,
            f"Registry version cannot transition from '{current.value}' to '{target.value}'.",
        )
