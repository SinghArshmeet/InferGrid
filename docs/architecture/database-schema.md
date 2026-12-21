# InferGrid Database Schema (PostgreSQL 16)

Managed exclusively via Alembic (`backend/database/migrations/versions/0001_initial_registry_schema.py`), compatible with both local Docker Compose PostgreSQL 16 and future Supabase PostgreSQL via `INFERGRID_DATABASE_URL`.

## Entity-Relationship Diagram

```mermaid
erDiagram
    MODELS ||--o{ MODEL_VERSIONS : "has versions"
    MODEL_VERSIONS ||--o{ MODEL_ARTIFACTS : "stores metadata"
    MODEL_ARTIFACTS ||--o{ MODEL_ARTIFACTS : "source_artifact_id"
    MODEL_ARTIFACTS ||--o{ VALIDATION_RECORDS : "pinned by digest"
    MODEL_VERSIONS ||--o{ VERSION_TAGS : "labeled with"
    MODELS ||--o{ REGISTRY_EVENTS : "audited in"
    MODEL_VERSIONS ||--o{ REGISTRY_EVENTS : "audited in"

    MODELS {
        uuid id PK
        varchar name
        varchar normalized_name UK
        text description
        varchar task_type
        varchar architecture
        timestamptz created_at
        timestamptz updated_at
        timestamptz archived_at
    }
    MODEL_VERSIONS {
        uuid id PK
        uuid model_id FK
        varchar version
        int version_major
        int version_minor
        int version_patch
        varchar framework
        jsonb input_schema
        jsonb output_schema
        jsonb model_metadata
        varchar status
        timestamptz created_at
        timestamptz archived_at
    }
    MODEL_ARTIFACTS {
        uuid id PK
        uuid model_version_id FK
        varchar artifact_format
        varchar storage_backend
        varchar storage_key
        varchar sha256_digest
        bigint size_bytes
        uuid source_artifact_id FK
        jsonb metadata
        timestamptz created_at
    }
    VALIDATION_RECORDS {
        uuid id PK
        uuid artifact_id FK
        varchar artifact_digest
        varchar backend
        varchar backend_version
        varchar device_type
        varchar device_hardware_identity
        varchar precision
        int batch_size
        varchar input_signature
        varchar validation_policy_version
        jsonb numerical_metrics
        varchar validation_status
        timestamptz created_at
    }
    VERSION_TAGS {
        uuid id PK
        uuid model_version_id FK
        varchar tag
        timestamptz created_at
    }
    REGISTRY_EVENTS {
        uuid id PK
        varchar event_type
        uuid model_id FK
        uuid version_id FK
        varchar actor
        jsonb metadata
        varchar correlation_id
        timestamptz created_at
    }
```

## Deletion & Archival Policy

- Foreign keys on `model_versions`, `model_artifacts`, `validation_records`, and `version_tags` use **`ON DELETE RESTRICT`** so historical provenance cannot be accidentally cascaded away.
- Archival sets `archived_at` (and `status='archived'` for versions) rather than hard-deleting rows.
- `registry_events` is append-only (`ON DELETE SET NULL` references preserve audit trails).
