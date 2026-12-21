# ADR-006: Content-Addressed Artifact Storage Outside PostgreSQL

- **Status:** Accepted
- **Date:** 2026-12-21
- **Phase:** Phase 4 — Model Registry & Artifact Management

## Decision

Store model binaries on disk via a backend-neutral `ArtifactStore` ABC (`LocalArtifactStore` keyed by `sha256/<prefix>/<digest>.bin`) and store only metadata, storage keys, and SHA-256 digests in PostgreSQL.

## Trade-offs

- **Pros:** Natural deduplication, verifiable immutability, zero DB bloat, zero path injection, seamless future migration to S3 / Cloudflare R2.
- **Cons:** Filesystem and database do not share a single atomic transaction — mitigated via write-first staging + `inspect_consistency()` orphan reporting.
