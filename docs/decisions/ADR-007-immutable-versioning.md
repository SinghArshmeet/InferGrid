# ADR-007: Strict Immutable Semantic Versioning

- **Status:** Accepted
- **Date:** 2026-12-21
- **Phase:** Phase 4 — Model Registry & Artifact Management

## Decision

Enforce strict `MAJOR.MINOR.PATCH` semantic versions (stored as both text and numeric integer columns `version_major`, `version_minor`, `version_patch` so `1.10.0 > 1.9.0`). Prerelease/build metadata and leading zeros are rejected in Phase 4. Once a version reaches `READY` or `ARCHIVED`, artifact attachment is rejected (`VERSION_IMMUTABLE`). Archival is preferred over hard deletion.

## Trade-offs

- **Pros:** Deterministic ordering, reproducible rollbacks, guaranteed audit provenance, zero silent overwriting of deployed weights.
- **Cons:** Requires creating a new patch version for any weight or metadata correction.
