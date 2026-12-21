# InferGrid Model Registry Architecture

## Layer Separation

- **`backend/registry/`:** Pure domain contracts, strict semantic versioning (`MAJOR.MINOR.PATCH`), allowed version transitions, digest-pinned precision provenance adapter (`provenance.py`), and `ModelRegistryService` depending solely on `RegistryRepositoryProtocol` + `ArtifactStore`.
- **`backend/database/`:** SQLAlchemy 2.x async ORM models, pooled `asyncpg` session factory, repository implementation (`SqlAlchemyRegistryRepository`), and Alembic migrations.
- **`backend/storage/`:** `ArtifactStore` ABC (S3/R2-ready) + hardened content-addressed `LocalArtifactStore`.
- **`engine/`:** Remains **100% independent** of SQLAlchemy, PostgreSQL, and FastAPI.

## Model Registration Sequence

```mermaid
sequenceDiagram
    participant Caller
    participant Svc as ModelRegistryService
    participant Store as LocalArtifactStore
    participant DB as PostgreSQL 16

    Caller->>Svc: register_model() / create_version()
    Svc->>DB: INSERT models / model_versions + registry_events
    Caller->>Svc: register_artifact(source_path)
    Svc->>Store: put(source_path) [stream -> .staging -> fsync -> SHA-256 -> atomic replace]
    Store-->>Svc: StoredArtifactMetadata (key, sha256, size)
    Svc->>DB: INSERT model_artifacts + registry_events
    Caller->>Svc: transition_version_status(READY)
    Svc->>Store: exists() + verify(sha256)
    Svc->>DB: UPDATE status='ready' + registry_events
```

## Persistent Registry Version Lifecycle

```mermaid
stateDiagram-v2
    [*] --> REGISTERED
    REGISTERED --> VALIDATING
    REGISTERED --> FAILED
    REGISTERED --> ARCHIVED
    VALIDATING --> READY: artifact verified
    VALIDATING --> FAILED
    VALIDATING --> ARCHIVED
    READY --> ARCHIVED
    FAILED --> VALIDATING: retry
    FAILED --> ARCHIVED
    ARCHIVED --> [*]
```

## Registry-to-Engine Integration

```mermaid
flowchart LR
    PG["PostgreSQL (validation_records + model_artifacts)"] --> Adapter["backend/registry/provenance.py"]
    Adapter --> Spec["engine.contracts.ModelSpec"]
    Spec --> Runtime["engine.runtime.RuntimeManager"]
```

Historical evidence is matched strictly on `(artifact_id, artifact_digest, backend, backend_version, device_type, precision, batch_size, input_signature, validation_policy_version)`. Different checksums never inherit validation.
