"""Real PostgreSQL 16 integration tests (never substituted with SQLite).

Automatically skipped when ``INFERGRID_RUN_POSTGRES_TESTS`` is not set to ``1``.
Run against a disposable PostgreSQL 16 database (CI service container or local
``infergrid_test`` database created via Docker Compose).
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError

pytestmark = [
    pytest.mark.postgres,
    pytest.mark.skipif(
        os.environ.get("INFERGRID_RUN_POSTGRES_TESTS") != "1",
        reason="Live PostgreSQL 16 not enabled (set INFERGRID_RUN_POSTGRES_TESTS=1).",
    ),
]


async def test_postgres_registry_full_integration_suite(tmp_path: Path) -> None:
    from backend.database.configuration import DatabaseSettings
    from backend.database.models import ModelORM, RegistryEventORM
    from backend.database.repositories import SqlAlchemyRegistryRepository
    from backend.database.session import (
        create_engine_from_settings,
        create_session_factory,
        session_scope,
    )
    from backend.registry import (
        ArtifactFormat,
        ModelRegistryService,
        RegistryError,
        RegistryErrorCode,
        ValidationOutcome,
        VersionStatus,
        build_engine_model_spec,
        match_validation_evidence,
    )
    from backend.storage import LocalArtifactStore
    from engine.contracts import BackendType, DeviceKind, ExecutionMode, PrecisionKind

    settings = DatabaseSettings()
    engine = create_engine_from_settings(settings)
    factory = create_session_factory(engine)
    store = LocalArtifactStore(tmp_path / "pg_store")

    try:
        # 1. Concurrent duplicate model registration (DB unique constraint is authority)
        async def try_register_model() -> str:
            async with session_scope(factory) as session:
                svc = ModelRegistryService(SqlAlchemyRegistryRepository(session), store)
                try:
                    m = await svc.register_model(
                        name="pg-test-resnet",
                        description="PostgreSQL integration test model",
                        task_type="image_classification",
                        architecture="resnet18",
                        actor="pg_test",
                        correlation_id="corr-reg",
                    )
                    return f"ok:{m.id}"
                except RegistryError as exc:
                    return exc.code.value

        model_outcomes = await asyncio.gather(try_register_model(), try_register_model())
        assert sum(1 for o in model_outcomes if o.startswith("ok:")) == 1
        assert RegistryErrorCode.MODEL_ALREADY_EXISTS.value in model_outcomes

        async with session_scope(factory) as session:
            svc = ModelRegistryService(SqlAlchemyRegistryRepository(session), store)
            model = await svc.get_model_by_name("pg-test-resnet")
            model_id = model.id

        # 2. Transaction rollback leaves zero persisted rows
        with pytest.raises(RuntimeError, match="forced rollback"):
            async with session_scope(factory) as session:
                svc = ModelRegistryService(SqlAlchemyRegistryRepository(session), store)
                await svc.register_model(
                    name="rollback-should-vanish",
                    description="Should roll back",
                    task_type="test",
                    architecture="tiny_conv",
                )
                raise RuntimeError("forced rollback")

        async with session_scope(factory) as session:
            svc = ModelRegistryService(SqlAlchemyRegistryRepository(session), store)
            with pytest.raises(RegistryError) as exc_nf:
                await svc.get_model_by_name("rollback-should-vanish")
            assert exc_nf.value.code is RegistryErrorCode.MODEL_NOT_FOUND

        # 3. Concurrent duplicate version creation (1.0.0)
        async def try_create_v1() -> str:
            async with session_scope(factory) as session:
                svc = ModelRegistryService(SqlAlchemyRegistryRepository(session), store)
                try:
                    await svc.create_version(
                        model_id=model_id,
                        version="1.0.0",
                        framework="pytorch",
                        input_schema={
                            "name": "input",
                            "shape": [-1, 3, 224, 224],
                            "dtype": "float32",
                        },
                        output_schema={"name": "logits", "shape": [-1, 1000], "dtype": "float32"},
                    )
                    return "created"
                except RegistryError as exc:
                    return exc.code.value

        ver_outcomes = await asyncio.gather(try_create_v1(), try_create_v1())
        assert ver_outcomes.count("created") == 1
        assert RegistryErrorCode.VERSION_ALREADY_EXISTS.value in ver_outcomes

        # 4. Foreign key ON DELETE RESTRICT blocks hard-deleting model with versions
        with pytest.raises(IntegrityError):
            async with session_scope(factory) as session:
                await session.execute(delete(ModelORM).where(ModelORM.id == model_id))

        # 5. Numeric semantic version ordering (1.10.0 > 1.9.0 > 1.0.0) & pagination
        sample_v1 = tmp_path / "weights_v1.bin"
        sample_v1.write_bytes(b"real-pg-weights-v1")
        sample_v10 = tmp_path / "weights_v10.bin"
        sample_v10.write_bytes(b"real-pg-weights-v10")

        async with session_scope(factory) as session:
            repo = SqlAlchemyRegistryRepository(session)
            svc = ModelRegistryService(repo, store)
            v1 = (await svc.list_versions(model_id))[0]
            v9 = await svc.create_version(
                model_id=model_id,
                version="1.9.0",
                framework="pytorch",
                input_schema={"name": "input", "shape": [-1, 3, 224, 224], "dtype": "float32"},
                output_schema={"name": "logits", "shape": [-1, 1000], "dtype": "float32"},
            )
            v10 = await svc.create_version(
                model_id=model_id,
                version="1.10.0",
                framework="pytorch",
                input_schema={"name": "input", "shape": [-1, 3, 224, 224], "dtype": "float32"},
                output_schema={"name": "logits", "shape": [-1, 1000], "dtype": "float32"},
            )
            listed = await svc.list_versions(model_id, limit=2, offset=0)
            assert [v.version for v in listed] == ["1.10.0", "1.9.0"]

            # 6. Duplicate artifact handling & immutability after READY
            art1 = await svc.register_artifact(
                version_id=v1.id,
                source_path=sample_v1,
                artifact_format=ArtifactFormat.PYTORCH_STATE_DICT,
            )
            with pytest.raises(RegistryError):
                await svc.register_artifact(
                    version_id=v1.id,
                    source_path=sample_v1,
                    artifact_format=ArtifactFormat.PYTORCH_STATE_DICT,
                )

            await svc.record_validation_evidence(
                artifact=art1,
                backend="pytorch",
                backend_version="2.15.0+cu132",
                device_type="cuda",
                device_hardware_identity="RTX 4060 Laptop GPU",
                precision="fp32",
                batch_size=1,
                input_signature="(-1,3,224,224):float32",
                validation_policy_version="combined_v1",
                numerical_metrics={"max_abs_error": 3.099e-6},
                validation_status=ValidationOutcome.VALIDATED_PASS,
            )
            await svc.transition_version_status(version_id=v1.id, target=VersionStatus.VALIDATING)
            await svc.transition_version_status(version_id=v1.id, target=VersionStatus.READY)
            with pytest.raises(RegistryError) as exc_imm:
                await svc.register_artifact(version_id=v1.id, source_path=sample_v10)
            assert exc_imm.value.code is RegistryErrorCode.VERSION_IMMUTABLE

            art10 = await svc.register_artifact(
                version_id=v10.id,
                source_path=sample_v10,
                artifact_format=ArtifactFormat.PYTORCH_STATE_DICT,
            )
            await svc.transition_version_status(version_id=v10.id, target=VersionStatus.VALIDATING)
            await svc.transition_version_status(version_id=v10.id, target=VersionStatus.READY)

            # Precision provenance: hardware identity mismatch rejected!
            ev_list = await repo.list_validation_records(art1.id)
            assert (
                match_validation_evidence(
                    ev_list,
                    artifact=art1,
                    backend="pytorch",
                    backend_version="2.15.0+cu132",
                    device_type="cuda",
                    device_hardware_identity="RTX 4060 Laptop GPU",
                    precision="fp32",
                    batch_size=1,
                    input_signature="(-1,3,224,224):float32",
                )
                is not None
            )
            assert (
                match_validation_evidence(
                    ev_list,
                    artifact=art1,
                    backend="pytorch",
                    backend_version="2.15.0+cu132",
                    device_type="cuda",
                    device_hardware_identity="A100-SXM4",
                    precision="fp32",
                    batch_size=1,
                    input_signature="(-1,3,224,224):float32",
                )
                is None
            )
            spec = build_engine_model_spec(
                model=model,
                version=v1,
                artifact=art1,
                evidence=ev_list[0],
                backend=BackendType.PYTORCH,
                device=DeviceKind.CUDA,
                precision=PrecisionKind.FP32,
                execution_mode=ExecutionMode.STANDARD,
            )
            assert spec.identity.key == "pg-test-resnet:1.0.0"

            # Archive v10 -> latest eligible falls back to 1.0.0 (v9 is still REGISTERED)
            assert (await svc.resolve_latest_eligible_version(model_id)).version == "1.10.0"
            await svc.archive_version(version_id=v10.id)
            assert (await svc.resolve_latest_eligible_version(model_id)).version == "1.0.0"
            assert v9.status is VersionStatus.REGISTERED

            # Archive model + verify append-only registry_events persisted
            await svc.archive_model(model_id=model_id)
            ev_rows = (
                (
                    await session.execute(
                        select(RegistryEventORM).where(RegistryEventORM.model_id == model_id)
                    )
                )
                .scalars()
                .all()
            )
            assert len(ev_rows) >= 7
            art1_key = art1.storage_key
            art10_key = art10.storage_key

        # 7. DB failure after staging leaves recoverable orphan detected by inspect_consistency()
        orphan_src = tmp_path / "orphan_weights.bin"
        orphan_src.write_bytes(b"staged-before-db-failure")
        orphan_meta = store.put(orphan_src)
        async with session_scope(factory) as session:
            svc = ModelRegistryService(SqlAlchemyRegistryRepository(session), store)
            rep_orphan = await svc.inspect_consistency()
            assert orphan_meta.storage_key in rep_orphan.orphan_in_storage
            assert not rep_orphan.is_consistent

        # 8. Corrupted artifact detection
        corrupt_path = store.get(art10_key)
        original_bytes = corrupt_path.read_bytes()
        corrupt_path.write_bytes(b"bit-flip-corruption")
        async with session_scope(factory) as session:
            svc = ModelRegistryService(SqlAlchemyRegistryRepository(session), store)
            rep_corrupt = await svc.inspect_consistency()
            assert art10_key in rep_corrupt.corrupt_in_storage
        corrupt_path.write_bytes(original_bytes)

        # 9. Missing artifact detection
        art1_path = store.get(art1_key)
        art1_bytes = art1_path.read_bytes()
        art1_path.unlink()
        async with session_scope(factory) as session:
            svc = ModelRegistryService(SqlAlchemyRegistryRepository(session), store)
            rep_missing = await svc.inspect_consistency()
            assert art1_key in rep_missing.missing_in_storage
        art1_path.write_bytes(art1_bytes)
    finally:
        await engine.dispose()
