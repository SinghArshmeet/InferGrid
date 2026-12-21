"""Deterministic semantic versioning (strict MAJOR.MINOR.PATCH only)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import total_ordering

from backend.registry.exceptions import RegistryError, RegistryErrorCode

MAX_VERSION_COMPONENT = 999_999
# Strict MAJOR.MINOR.PATCH with no leading zeros (except standalone '0'),
# no negative numbers, no prerelease suffixes, and no build metadata.
_SEMVER_RE = re.compile(r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")


@total_ordering
@dataclass(frozen=True)
class SemanticVersion:
    """Immutable semantic version ordered numerically (e.g., ``1.10.0 > 1.9.0``).

    Prerelease identifiers (``1.0.0-alpha``) and build metadata (``1.0.0+001``)
    are intentionally unsupported in Phase 4 to keep version resolution strictly
    deterministic.
    """

    major: int
    minor: int
    patch: int

    def __post_init__(self) -> None:
        for label, value in (
            ("major", self.major),
            ("minor", self.minor),
            ("patch", self.patch),
        ):
            if not isinstance(value, int) or isinstance(value, bool):
                raise RegistryError(
                    RegistryErrorCode.INVALID_VERSION,
                    f"Version {label} must be an integer.",
                )
            if value < 0 or value > MAX_VERSION_COMPONENT:
                raise RegistryError(
                    RegistryErrorCode.INVALID_VERSION,
                    f"Version {label} ({value}) out of allowed range [0, {MAX_VERSION_COMPONENT}].",
                )

    @classmethod
    def parse(cls, raw: str) -> SemanticVersion:
        """Parse and validate a strict ``MAJOR.MINOR.PATCH`` string."""
        text = raw.strip()
        match = _SEMVER_RE.match(text)
        if match is None:
            raise RegistryError(
                RegistryErrorCode.INVALID_VERSION,
                f"Invalid semantic version '{raw}'. Expected strict 'MAJOR.MINOR.PATCH' "
                "without leading zeros, negatives, prerelease, or build metadata.",
            )
        major, minor, patch = (int(group) for group in match.groups())
        return cls(major=major, minor=minor, patch=patch)

    def as_tuple(self) -> tuple[int, int, int]:
        return (self.major, self.minor, self.patch)

    def __str__(self) -> str:
        return f"{self.major}.{self.minor}.{self.patch}"

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, SemanticVersion):
            return NotImplemented
        return self.as_tuple() < other.as_tuple()
