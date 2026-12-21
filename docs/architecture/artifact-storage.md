# InferGrid Artifact Storage & Recovery Design

## Content-Addressed Local Store (`LocalArtifactStore`)

- **Internal storage key format:** `sha256/<first-2-hex>/<64-hex-sha256>.bin`
- **No model binaries in PostgreSQL** (only metadata, digests, and keys) and **no model binaries in Git** (`artifact_store/` ignored).
- **Future S3 / Cloudflare R2 ready:** Services depend solely on `ArtifactStore` ABC (`backend/storage/base.py`) with zero cloud SDKs installed today.

## Artifact Write & Finalization Lifecycle

```mermaid
flowchart LR
    Src["Trusted Source File"] --> Check["Reject symlinks / missing"]
    Check --> Stream["Stream 1 MiB chunks -> .staging/.upload-*.tmp"]
    Stream --> Cap{"<= max_artifact_bytes?"}
    Cap -- No --> Clean["Delete staging file + ARTIFACT_TOO_LARGE"]
    Cap -- Yes --> Hash["fsync + verify SHA-256"]
    Hash -- Mismatch --> Clean2["Delete staging file + CHECKSUM_MISMATCH"]
    Hash -- Match --> Dedup{"Dest key exists?"}
    Dedup -- Yes --> VerifyOld["Verify existing digest -> deduplicated=True"]
    Dedup -- No --> Rename["Atomic os.replace()"]
```

## Transactional Consistency & Recovery

Because PostgreSQL and the filesystem do not share a distributed 2-phase commit transaction:

```mermaid
flowchart TD
    A["Write file atomically to content-addressed store"] --> B["INSERT model_artifacts row in DB"]
    B -- Success --> C["Commit + READY allowed only after verify()"]
    B -- DB Failure --> D["File retained safely (avoid concurrent dedup race)"]
    D --> E["inspect_consistency() flags orphan_in_storage"]
    E --> F["Operator reviews -> explicit delete_unreferenced() if desired"]
```

- `transition_version_status(READY)` verifies every artifact exists and passes SHA-256 streaming verification.
- `inspect_consistency()` is strictly **non-destructive**: it reports `missing_in_storage`, `corrupt_in_storage`, and `orphan_in_storage` without automatically deleting potentially recoverable files.
