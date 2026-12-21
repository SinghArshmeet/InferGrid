# Phase 4 Learning Guide — Relational Databases, Versioning & Content-Addressed Storage

## 1. Relational Design, Keys & Normalization

Our registry schema (`backend/database/models/registry.py`) separates concerns across 6 tables:
- **Primary keys (`UUID`):** Globally unique, safe to generate client- or server-side without revealing record counts.
- **Foreign keys (`ON DELETE RESTRICT`):** Prevent deleting a model that still owns versions or provenance records.
- **Candidate keys & composite unique constraints:**
  - `models.normalized_name` is `UNIQUE` (prevents `ResNet-18` and `resnet-18` collisions).
  - `model_versions(model_id, version)` is `UNIQUE` (DB is the final authority under concurrent inserts!).
  - `version_tags(model_version_id, tag)` prevents duplicate labels on the same version.
- **Indexes:** `ix_model_versions_model_semver` orders `(model_id, major, minor, patch)` numerically; `ix_model_artifacts_sha256` accelerates provenance lookups.

## 2. Transactions, ACID & Concurrency

Inside `session_scope()` (`backend/database/session.py`), every unit of work either **commits atomically** or **rolls back on exception**. When two concurrent callers try to create `1.0.0` simultaneously, PostgreSQL's unique constraint lets exactly one succeed and raises `IntegrityError` for the other — our repository maps that cleanly to `VERSION_ALREADY_EXISTS` (optimistic concurrency enforced by the database).

## 3. SQLAlchemy 2.x Async, Connection Pooling & Alembic

- `create_async_engine()` maintains a **connection pool** (`pool_size=5, max_overflow=10, pool_pre_ping=True`) so we reuse TCP connections instead of reconnecting per query.
- **Alembic** tracks schema evolution via versioned migrations (`0001_initial_registry_schema.py`) rather than relying on `create_all()`.

## 4. Semantic Versioning & Content-Addressed Storage

- String sorting puts `"1.9.0" > "1.10.0"` (wrong!). Storing integer columns `(version_major, version_minor, version_patch)` guarantees `1.10.0 > 1.9.0`.
- Content-addressed storage keys files by `sha256/<prefix>/<digest>.bin`: identical bytes deduplicate automatically, any single-bit corruption changes the hash, and DB rows store only lightweight metadata/provenance.

## 5. Repository Pattern & Dependency Inversion

`ModelRegistryService` depends on `RegistryRepositoryProtocol` + `ArtifactStore` rather than SQLAlchemy or local disk paths. That lets fast unit tests use an in-memory fake while production uses `SqlAlchemyRegistryRepository` (and future S3/R2 stores).

## 6. Example PostgreSQL Inspection Queries

```sql
-- List registered models and active version counts
SELECT m.normalized_name, m.architecture, COUNT(v.id) AS versions
FROM models m
LEFT JOIN model_versions v ON v.model_id = m.id AND v.archived_at IS NULL
GROUP BY m.id, m.normalized_name, m.architecture;

-- Resolve latest READY version numerically
SELECT version, status, created_at
FROM model_versions
WHERE model_id = '<model-uuid>' AND status = 'ready' AND archived_at IS NULL
ORDER BY version_major DESC, version_minor DESC, version_patch DESC
LIMIT 1;

-- Inspect artifacts and pinned validation evidence
SELECT a.sha256_digest, a.artifact_format, a.size_bytes,
       vr.backend, vr.precision, vr.batch_size, vr.validation_status
FROM model_artifacts a
LEFT JOIN validation_records vr ON vr.artifact_id = a.id
ORDER BY a.created_at DESC;
```
