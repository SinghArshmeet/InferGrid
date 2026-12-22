"""Unit tests for semantic versioning, artifact storage, provenance, and registry service."""

from __future__ import annotations

import hashlib
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest
from backend.database.configuration import DatabaseSettings
from backend.registry import (
    ArtifactFormat,
    ArtifactRecord,
    ModelRecord,
    ModelRegistryService,
    ModelVersionRecord,
    RegistryError,
    RegistryErrorCode,
    RegistryEventRecord,
    SemanticVersion,
    ValidationEvidenceRecord,
    ValidationOutcome,
    VersionStatus,
    VersionTagRecord,
    build_engine_model_spec,
    match_validation_evidence,
    normalize_model_name,
    resolve_precision_eligibility,
    to_engine_validation_record,
    validate_version_tag,
)
from backend.storage import LocalArtifactStore, compute_sha256_file, validate_sha256_hex
from engine.contracts import BackendType, DeviceKind, ExecutionMode, PrecisionKind


class _InMemoryRepo:
    """Lightweight in-memory fake solely for fast domain-logic unit tests.

    NOTE: Real PostgreSQL integration validation lives separately in
    ``tests/integration/test_registry_postgres.py`` and never uses SQLite.
    """

    def __init__(self) -> None:
        self.models: dict[UUID, ModelRecord] = {}
        self.versions: dict[UUID, ModelVersionRecord] = {}
        self.artifacts: dict[UUID, ArtifactRecord] = {}
        self.validations: list[ValidationEvidenceRecord] = []
        self.tags: set[tuple[UUID, str]] = set()
        self.events: list[RegistryEventRecord] = []

    async def create_model(
        self,
        *,
        name: str,
        normalized_name: str,
        description: str,
        task_type: str,
        architecture: str,
        owner_user_id: UUID | None = None,
        visibility: str = "private",
    ) -> ModelRecord:
        for m in self.models.values():
            if m.normalized_name == normalized_name:
                raise RegistryError(RegistryErrorCode.MODEL_ALREADY_EXISTS, "duplicate model")
        now = datetime.now(tz=UTC)
        rec = ModelRecord(
            id=uuid4(),
            name=name,
            normalized_name=normalized_name,
            description=description,
            task_type=task_type,
            architecture=architecture,
            created_at=now,
            updated_at=now,
            owner_user_id=owner_user_id,
            visibility=visibility,
        )
        self.models[rec.id] = rec
        return rec

    async def list_models(
        self,
        *,
        include_archived: bool = False,
        architecture: str | None = None,
        task_type: str | None = None,
        owner_user_id: UUID | None = None,
        include_shared: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> list[ModelRecord]:
        items = [m for m in self.models.values() if include_archived or m.archived_at is None]
        return items[offset : offset + limit]

    async def get_model_by_id(self, model_id: UUID) -> ModelRecord | None:
        return self.models.get(model_id)

    async def get_model_by_normalized_name(self, normalized_name: str) -> ModelRecord | None:
        return next((m for m in self.models.values() if m.normalized_name == normalized_name), None)

    async def archive_model(self, model_id: UUID) -> ModelRecord:
        m = self.models[model_id]
        now = datetime.now(tz=UTC)
        updated = ModelRecord(**{**m.__dict__, "archived_at": now, "updated_at": now})
        self.models[model_id] = updated
        return updated

    async def create_version(
        self,
        *,
        model_id: UUID,
        version: SemanticVersion,
        framework: str,
        input_schema: dict[str, Any],
        output_schema: dict[str, Any],
        model_metadata: dict[str, Any],
        status: VersionStatus,
    ) -> ModelVersionRecord:
        for v in self.versions.values():
            if v.model_id == model_id and v.version == str(version):
                raise RegistryError(RegistryErrorCode.VERSION_ALREADY_EXISTS, "duplicate version")
        rec = ModelVersionRecord(
            id=uuid4(),
            model_id=model_id,
            version=str(version),
            version_major=version.major,
            version_minor=version.minor,
            version_patch=version.patch,
            framework=framework,
            input_schema=input_schema,
            output_schema=output_schema,
            model_metadata=model_metadata,
            status=status,
            created_at=datetime.now(tz=UTC),
        )
        self.versions[rec.id] = rec
        return rec

    async def get_version(self, model_id: UUID, version_str: str) -> ModelVersionRecord | None:
        return next(
            (
                v
                for v in self.versions.values()
                if v.model_id == model_id and v.version == version_str
            ),
            None,
        )

    async def get_version_by_id(self, version_id: UUID) -> ModelVersionRecord | None:
        return self.versions.get(version_id)

    async def list_versions(
        self,
        model_id: UUID,
        *,
        include_archived: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> list[ModelVersionRecord]:
        items = [
            v
            for v in self.versions.values()
            if v.model_id == model_id and (include_archived or v.archived_at is None)
        ]
        items.sort(key=lambda v: (v.version_major, v.version_minor, v.version_patch), reverse=True)
        return items[offset : offset + limit]

    async def update_version_status(
        self,
        version_id: UUID,
        new_status: VersionStatus,
    ) -> ModelVersionRecord:
        v = self.versions[version_id]
        archived_at = (
            datetime.now(tz=UTC) if new_status is VersionStatus.ARCHIVED else v.archived_at
        )
        updated = ModelVersionRecord(
            **{**v.__dict__, "status": new_status, "archived_at": archived_at}
        )
        self.versions[version_id] = updated
        return updated

    async def archive_version(self, version_id: UUID) -> ModelVersionRecord:
        return await self.update_version_status(version_id, VersionStatus.ARCHIVED)

    async def create_artifact(
        self,
        *,
        model_version_id: UUID,
        artifact_format: ArtifactFormat,
        storage_backend: str,
        storage_key: str,
        sha256_digest: str,
        size_bytes: int,
        source_artifact_id: UUID | None,
        metadata: dict[str, Any],
    ) -> ArtifactRecord:
        rec = ArtifactRecord(
            id=uuid4(),
            model_version_id=model_version_id,
            artifact_format=artifact_format,
            storage_backend=storage_backend,
            storage_key=storage_key,
            sha256_digest=sha256_digest,
            size_bytes=size_bytes,
            source_artifact_id=source_artifact_id,
            metadata=metadata,
            created_at=datetime.now(tz=UTC),
        )
        self.artifacts[rec.id] = rec
        return rec

    async def list_artifacts_for_version(self, version_id: UUID) -> list[ArtifactRecord]:
        return [a for a in self.artifacts.values() if a.model_version_id == version_id]

    async def list_all_artifacts(self) -> list[ArtifactRecord]:
        return list(self.artifacts.values())

    async def create_validation_record(
        self,
        *,
        artifact_id: UUID,
        artifact_digest: str,
        backend: str,
        backend_version: str,
        device_type: str,
        device_hardware_identity: str,
        precision: str,
        batch_size: int,
        input_signature: str,
        validation_policy_version: str,
        numerical_metrics: dict[str, Any],
        validation_status: ValidationOutcome,
    ) -> ValidationEvidenceRecord:
        rec = ValidationEvidenceRecord(
            id=uuid4(),
            artifact_id=artifact_id,
            artifact_digest=artifact_digest,
            backend=backend,
            backend_version=backend_version,
            device_type=device_type,
            device_hardware_identity=device_hardware_identity,
            precision=precision,
            batch_size=batch_size,
            input_signature=input_signature,
            validation_policy_version=validation_policy_version,
            numerical_metrics=numerical_metrics,
            validation_status=validation_status,
            created_at=datetime.now(tz=UTC),
        )
        self.validations.append(rec)
        return rec

    async def list_validation_records(self, artifact_id: UUID) -> list[ValidationEvidenceRecord]:
        return [v for v in self.validations if v.artifact_id == artifact_id]

    async def add_tag(self, model_version_id: UUID, tag: str) -> VersionTagRecord:
        if (model_version_id, tag) in self.tags:
            raise RegistryError(RegistryErrorCode.TAG_ALREADY_EXISTS, "duplicate tag")
        self.tags.add((model_version_id, tag))
        return VersionTagRecord(
            id=uuid4(), model_version_id=model_version_id, tag=tag, created_at=datetime.now(tz=UTC)
        )

    async def append_event(
        self,
        *,
        event_type: str,
        model_id: UUID | None,
        version_id: UUID | None,
        actor: str,
        metadata: dict[str, Any],
        correlation_id: str | None,
    ) -> RegistryEventRecord:
        rec = RegistryEventRecord(
            id=uuid4(),
            event_type=event_type,
            model_id=model_id,
            version_id=version_id,
            actor=actor,
            metadata=metadata,
            correlation_id=correlation_id,
            created_at=datetime.now(tz=UTC),
        )
        self.events.append(rec)
        return rec


@pytest.mark.unit
def test_semantic_version_parsing_and_numeric_ordering() -> None:
    versions = [
        SemanticVersion.parse("1.9.0"),
        SemanticVersion.parse("1.10.0"),
        SemanticVersion.parse("1.0.1"),
        SemanticVersion.parse("2.0.0"),
        SemanticVersion.parse("1.0.0"),
    ]
    assert [str(v) for v in sorted(versions)] == ["1.0.0", "1.0.1", "1.9.0", "1.10.0", "2.0.0"]
    assert SemanticVersion.parse("1.10.0") > SemanticVersion.parse("1.9.0")

    for bad in ("01.0.0", "1.02.0", "-1.0.0", "1.0", "1.0.0-alpha", "1.0.0+build1", "abc"):
        with pytest.raises(RegistryError) as exc:
            SemanticVersion.parse(bad)
        assert exc.value.code is RegistryErrorCode.INVALID_VERSION

    with pytest.raises(RegistryError):
        SemanticVersion(major=1_000_000, minor=0, patch=0)


@pytest.mark.unit
def test_database_settings_validation() -> None:
    cfg = DatabaseSettings(
        _env_file=None,  # type: ignore[call-arg]
        database_url="postgresql+asyncpg://user:pass@127.0.0.1:5432/infergrid",
    )
    assert cfg.db_pool_size == 5
    with pytest.raises(ValueError, match="PostgreSQL scheme"):
        DatabaseSettings(_env_file=None, database_url="sqlite:///tmp/nope.db")  # type: ignore[call-arg]


@pytest.mark.unit
def test_local_artifact_store_integrity_dedup_and_security(tmp_path: Path) -> None:
    store_root = tmp_path / "store"
    store = LocalArtifactStore(store_root, max_artifact_bytes=1024, chunk_bytes=128)

    sample = tmp_path / "weights.bin"
    payload = b"infergrid-weights-" * 20
    sample.write_bytes(payload)
    expected_sha = hashlib.sha256(payload).hexdigest()

    # Put + verify + metadata
    meta1 = store.put(sample, expected_sha256=expected_sha)
    assert meta1.sha256_digest == expected_sha
    assert meta1.size_bytes == len(payload)
    assert meta1.deduplicated is False
    assert store.exists(meta1.storage_key) is True
    assert store.verify(meta1.storage_key, expected_sha) is True
    assert store.get_metadata(meta1.storage_key).sha256_digest == expected_sha
    assert compute_sha256_file(store.get(meta1.storage_key))[0] == expected_sha

    # Duplicate content deduplicates cleanly
    meta2 = store.put(sample)
    assert meta2.storage_key == meta1.storage_key
    assert meta2.deduplicated is True

    # Checksum mismatch rejected & staging cleaned up
    with pytest.raises(RegistryError) as exc_hash:
        store.put(sample, expected_sha256="0" * 64)
    assert exc_hash.value.code is RegistryErrorCode.CHECKSUM_MISMATCH
    assert list((store_root / ".staging").glob("*")) == []

    # Oversized artifact rejected while streaming
    big = tmp_path / "big.bin"
    big.write_bytes(b"x" * 2048)
    with pytest.raises(RegistryError) as exc_big:
        store.put(big)
    assert exc_big.value.code is RegistryErrorCode.ARTIFACT_TOO_LARGE
    assert list((store_root / ".staging").glob("*")) == []

    # Path traversal / invalid keys / symlinks rejected
    assert store.exists("../../etc/passwd") is False
    with pytest.raises(RegistryError) as exc_key:
        store.get("../escape.bin")
    assert exc_key.value.code is RegistryErrorCode.INVALID_STORAGE_KEY

    sym = tmp_path / "link.bin"
    os.symlink(sample, sym)
    with pytest.raises(RegistryError):
        store.put(sym)

    # Corrupt file detection
    stored_path = store.get(meta1.storage_key)
    stored_path.write_bytes(b"corrupted!")
    assert store.verify(meta1.storage_key, expected_sha) is False

    # Unreferenced cleanup
    deleted = store.delete_unreferenced(set())
    assert deleted == [meta1.storage_key]
    assert store.exists(meta1.storage_key) is False

    # Staging cleanup helper
    stale = store_root / ".staging" / ".upload-stale.tmp"
    stale.write_bytes(b"partial")
    assert store.cleanup_staging() == 1

    with pytest.raises(ValueError, match="64 lowercase hexadecimal"):
        validate_sha256_hex("not-a-digest")


@pytest.mark.unit
async def test_registry_service_lifecycle_consistency_and_provenance(tmp_path: Path) -> None:
    repo = _InMemoryRepo()
    store = LocalArtifactStore(tmp_path / "store")
    svc = ModelRegistryService(repo, store)

    model = await svc.register_model(
        name="ResNet 18",
        description="Vision classifier",
        task_type="image_classification",
        architecture="resnet18",
        actor="tester",
        correlation_id="corr-1",
    )
    assert model.normalized_name == "resnet-18"
    assert (await svc.get_model_by_name("resnet-18")).id == model.id
    assert normalize_model_name("My Model") == "my-model"
    assert validate_version_tag("Prod-Candidate") == "prod-candidate"

    v1 = await svc.create_version(
        model_id=model.id,
        version="1.9.0",
        framework="pytorch",
        input_schema={"name": "input", "shape": [-1, 3, 224, 224], "dtype": "float32"},
        output_schema={"name": "logits", "shape": [-1, 1000], "dtype": "float32"},
    )
    v2 = await svc.create_version(
        model_id=model.id,
        version="1.10.0",
        framework="pytorch",
        input_schema={"name": "input", "shape": [-1, 3, 224, 224], "dtype": "float32"},
        output_schema={"name": "logits", "shape": [-1, 1000], "dtype": "float32"},
    )

    # Cannot mark READY without artifact
    await svc.transition_version_status(version_id=v1.id, target=VersionStatus.VALIDATING)
    with pytest.raises(RegistryError) as exc_noart:
        await svc.transition_version_status(version_id=v1.id, target=VersionStatus.READY)
    assert exc_noart.value.code is RegistryErrorCode.ARTIFACT_MISSING

    w1 = tmp_path / "w1.bin"
    w1.write_bytes(b"weights-v1.9.0")
    art1 = await svc.register_artifact(version_id=v1.id, source_path=w1)
    await svc.transition_version_status(version_id=v1.id, target=VersionStatus.READY)

    # Immutable once READY: cannot attach new artifact
    with pytest.raises(RegistryError) as exc_imm:
        await svc.register_artifact(version_id=v1.id, source_path=w1)
    assert exc_imm.value.code is RegistryErrorCode.VERSION_IMMUTABLE

    w2 = tmp_path / "w2.bin"
    w2.write_bytes(b"weights-v1.10.0")
    art2 = await svc.register_artifact(version_id=v2.id, source_path=w2)
    await svc.transition_version_status(version_id=v2.id, target=VersionStatus.VALIDATING)
    await svc.transition_version_status(version_id=v2.id, target=VersionStatus.READY)

    # Latest eligible numeric ordering: 1.10.0 > 1.9.0
    latest = await svc.resolve_latest_eligible_version(model.id)
    assert latest.version == "1.10.0"

    # Archiving 1.10.0 falls back to 1.9.0
    await svc.archive_version(version_id=v2.id)
    assert (await svc.resolve_latest_eligible_version(model.id)).version == "1.9.0"

    # Precision provenance: matching digest/version passes; mismatch rejected
    ev_pass = await svc.record_validation_evidence(
        artifact=art1,
        backend="pytorch",
        backend_version="2.15.0+cu132",
        device_type="cuda",
        device_hardware_identity="RTX 4060",
        precision="fp32",
        batch_size=1,
        input_signature="(-1,3,224,224):float32",
        validation_policy_version="combined_v1",
        numerical_metrics={"max_abs_error": 3e-6},
        validation_status=ValidationOutcome.VALIDATED_PASS,
    )
    assert (
        match_validation_evidence(
            [ev_pass],
            artifact=art1,
            backend="pytorch",
            backend_version="2.15.0+cu132",
            device_type="cuda",
            precision="fp32",
            batch_size=1,
            input_signature="(-1,3,224,224):float32",
        )
        is not None
    )
    # Different artifact digest must NOT inherit validation evidence!
    assert (
        match_validation_evidence(
            [ev_pass],
            artifact=art2,
            backend="pytorch",
            backend_version="2.15.0+cu132",
            device_type="cuda",
            precision="fp32",
            batch_size=1,
            input_signature="(-1,3,224,224):float32",
        )
        is None
    )
    # Backend version mismatch must NOT match!
    assert (
        match_validation_evidence(
            [ev_pass],
            artifact=art1,
            backend="pytorch",
            backend_version="2.99.0",
            device_type="cuda",
            precision="fp32",
            batch_size=1,
            input_signature="(-1,3,224,224):float32",
        )
        is None
    )

    eng_rec = to_engine_validation_record(model, ev_pass)
    assert eng_rec.diagnostic_status.value == "validated_pass"
    spec = build_engine_model_spec(
        model=model,
        version=v1,
        artifact=art1,
        evidence=ev_pass,
        backend=BackendType.PYTORCH,
        device=DeviceKind.CUDA,
        precision=PrecisionKind.FP32,
    )
    assert spec.identity.key == "resnet-18:1.9.0"

    # Unvalidated artifact rejected in STANDARD mode, allowed in EXPERIMENTAL
    with pytest.raises(RegistryError) as exc_unval:
        resolve_precision_eligibility(None, artifact=art2, execution_mode=ExecutionMode.STANDARD)
    assert exc_unval.value.code is RegistryErrorCode.PRECISION_NOT_VALIDATED
    assert (
        resolve_precision_eligibility(
            None, artifact=art2, execution_mode=ExecutionMode.EXPERIMENTAL
        )
        is ValidationOutcome.UNVALIDATED
    )

    # Tagging + consistency inspection (clean + orphan detection)
    await svc.add_tag(version_id=v1.id, tag="baseline")
    with pytest.raises(RegistryError):
        await svc.add_tag(version_id=v1.id, tag="baseline")

    report_clean = await svc.inspect_consistency()
    assert report_clean.is_consistent is True

    orphan_file = tmp_path / "orphan.bin"
    orphan_file.write_bytes(b"untracked-artifact")
    store.put(orphan_file)
    report_orphan = await svc.inspect_consistency()
    assert report_orphan.is_consistent is False
    assert len(report_orphan.orphan_in_storage) == 1

    await svc.archive_model(model_id=model.id)
    assert len(repo.events) >= 8


@pytest.mark.unit
def test_postgres_orm_metadata_constraints_and_repo_mappers() -> None:
    """Validate PostgreSQL ORM schema metadata and ORM->domain mappers without SQLite."""
    from backend.database.base import Base
    from backend.database.models import (
        ModelArtifactORM,
        ModelORM,
        ModelVersionORM,
        RegistryEventORM,
        ValidationRecordORM,
        VersionTagORM,
    )
    from backend.database.repositories.registry_repo import (
        _to_artifact,
        _to_event,
        _to_model,
        _to_tag,
        _to_validation,
        _to_version,
    )
    from backend.database.session import create_engine_from_settings, create_session_factory
    from sqlalchemy.dialects import postgresql
    from sqlalchemy.schema import CreateTable

    expected_tables = {
        "models",
        "model_versions",
        "model_artifacts",
        "validation_records",
        "version_tags",
        "registry_events",
    }
    assert expected_tables.issubset(set(Base.metadata.tables.keys()))

    # Verify PostgreSQL DDL compiles cleanly for every table
    pg_dialect = postgresql.dialect()
    for table_name in expected_tables:
        ddl = str(CreateTable(Base.metadata.tables[table_name]).compile(dialect=pg_dialect))
        assert f"CREATE TABLE {table_name}" in ddl

    # Verify engine/session factory creation (no live connection opened)
    settings = DatabaseSettings(
        _env_file=None,  # type: ignore[call-arg]
        database_url="postgresql://user:pass@127.0.0.1:5432/infergrid",
    )
    eng = create_engine_from_settings(settings)
    factory = create_session_factory(eng)
    assert factory.kw.get("expire_on_commit") is False

    # Verify ORM->domain mapper fidelity
    now = datetime.now(tz=UTC)
    m_id, v_id, a_id = uuid4(), uuid4(), uuid4()
    m_rec = _to_model(
        ModelORM(
            id=m_id,
            name="ResNet-18",
            normalized_name="resnet-18",
            description="d",
            task_type="image_classification",
            architecture="resnet18",
            created_at=now,
            updated_at=now,
        )
    )
    assert m_rec.id == m_id and m_rec.normalized_name == "resnet-18"

    v_rec = _to_version(
        ModelVersionORM(
            id=v_id,
            model_id=m_id,
            version="1.0.0",
            version_major=1,
            version_minor=0,
            version_patch=0,
            framework="pytorch",
            input_schema={"shape": [-1, 3, 224, 224]},
            output_schema={"shape": [-1, 1000]},
            model_metadata={},
            status="registered",
            created_at=now,
        )
    )
    assert v_rec.status is VersionStatus.REGISTERED

    a_rec = _to_artifact(
        ModelArtifactORM(
            id=a_id,
            model_version_id=v_id,
            artifact_format="pytorch_state_dict",
            storage_backend="local",
            storage_key="sha256/ab/" + "a" * 64 + ".bin",
            sha256_digest="a" * 64,
            size_bytes=123,
            source_artifact_id=None,
            artifact_metadata={"deduplicated": False},
            created_at=now,
        )
    )
    assert a_rec.artifact_format is ArtifactFormat.PYTORCH_STATE_DICT

    vr_rec = _to_validation(
        ValidationRecordORM(
            id=uuid4(),
            artifact_id=a_id,
            artifact_digest="a" * 64,
            backend="pytorch",
            backend_version="2.15.0+cu132",
            device_type="cuda",
            device_hardware_identity="RTX 4060",
            precision="fp32",
            batch_size=1,
            input_signature="(-1,3,224,224):float32",
            validation_policy_version="combined_v1",
            numerical_metrics={"max_abs_error": 3e-6},
            validation_status="validated_pass",
            created_at=now,
        )
    )
    assert vr_rec.validation_status is ValidationOutcome.VALIDATED_PASS

    t_rec = _to_tag(VersionTagORM(id=uuid4(), model_version_id=v_id, tag="prod", created_at=now))
    assert t_rec.tag == "prod"

    e_rec = _to_event(
        RegistryEventORM(
            id=uuid4(),
            event_type="model.registered",
            model_id=m_id,
            version_id=v_id,
            actor="tester",
            event_metadata={"ok": True},
            correlation_id="c1",
            created_at=now,
        )
    )
    assert e_rec.event_type == "model.registered"
