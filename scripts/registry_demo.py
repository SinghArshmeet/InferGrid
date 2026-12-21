"""Lightweight CLI demonstrating InferGrid PostgreSQL model registry & artifact integrity.

Usage:
    # With PostgreSQL 16 running (e.g., docker compose up -d postgres):
    uv run alembic upgrade head
    uv run python scripts/registry_demo.py
    # Verify persistence after restarting PostgreSQL:
    uv run python scripts/registry_demo.py --verify-only

Uses the existing cached torchvision ResNet-18 checkpoint when present to
avoid unnecessary downloads. Does not expose public REST endpoints.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.database.configuration import DatabaseSettings  # noqa: E402
from backend.database.repositories import SqlAlchemyRegistryRepository  # noqa: E402
from backend.database.session import (  # noqa: E402
    create_engine_from_settings,
    create_session_factory,
    session_scope,
)
from backend.registry import (  # noqa: E402
    ArtifactFormat,
    ModelRegistryService,
    RegistryError,
    ValidationOutcome,
    VersionStatus,
)
from backend.storage import LocalArtifactStore, compute_sha256_file  # noqa: E402


def _find_cached_resnet18() -> Path | None:
    cache_dir = Path.home() / ".cache" / "torch" / "hub" / "checkpoints"
    matches = sorted(cache_dir.glob("resnet18-*.pth"))
    return matches[0] if matches else None


async def run_demo(*, verify_only: bool = False) -> int:
    settings = DatabaseSettings()
    store = LocalArtifactStore(REPO_ROOT / "artifact_store")
    engine = create_engine_from_settings(settings)
    factory = create_session_factory(engine)
    try:
        if verify_only:
            async with session_scope(factory) as session:
                svc = ModelRegistryService(SqlAlchemyRegistryRepository(session), store)
                model = await svc.get_model_by_name("ResNet-18")
                all_versions = await svc.list_versions(model.id, include_archived=True)
                active_versions = await svc.list_versions(model.id, include_archived=False)
                latest_eligible = await svc.resolve_latest_eligible_version(model.id)
                consistency = await svc.inspect_consistency()
                print(
                    f"Persisted model={model.normalized_name} id={model.id} "
                    f"archived_at={model.archived_at}"
                )
                print(
                    "All versions (numeric desc): "
                    f"{[(v.version, v.status.value) for v in all_versions]}"
                )
                print(
                    "Active versions (numeric desc): "
                    f"{[(v.version, v.status.value) for v in active_versions]}"
                )
                print(f"Latest eligible version: {latest_eligible.version}")
                print(
                    f"Consistency check: consistent={consistency.is_consistent} "
                    f"db_artifacts={consistency.checked_db_artifacts} "
                    f"storage_keys={consistency.checked_storage_keys}"
                )
            return 0

        artifact_path = _find_cached_resnet18()
        if artifact_path is None:
            print("Cached ResNet-18 checkpoint not found in ~/.cache/torch/hub/checkpoints.")
            return 1

        actual_sha, actual_size = compute_sha256_file(artifact_path)
        print(f"Using cached artifact: {artifact_path.name} ({actual_size} bytes)")
        print(f"SHA-256: {actual_sha}")

        async with session_scope(factory) as session:
            svc = ModelRegistryService(SqlAlchemyRegistryRepository(session), store)
            model = await svc.register_model(
                name="ResNet-18",
                description="Official torchvision ResNet-18 image classification model.",
                task_type="image_classification",
                architecture="resnet18",
                actor="registry_demo",
            )
            version = await svc.create_version(
                model_id=model.id,
                version="1.0.0",
                framework="pytorch",
                input_schema={"name": "input", "shape": [-1, 3, 224, 224], "dtype": "float32"},
                output_schema={"name": "logits", "shape": [-1, 1000], "dtype": "float32"},
                model_metadata={"weights_id": "ResNet18_Weights.IMAGENET1K_V1"},
                actor="registry_demo",
            )
            artifact = await svc.register_artifact(
                version_id=version.id,
                source_path=artifact_path,
                artifact_format=ArtifactFormat.PYTORCH_STATE_DICT,
                expected_sha256=actual_sha,
                actor="registry_demo",
            )
            print(
                f"Registered model={model.normalized_name} "
                f"v={version.version} key={artifact.storage_key}"
            )

            # Verify database retrieval
            fetched = await svc.get_model_by_name("resnet-18")
            if fetched.id != model.id:
                raise RuntimeError("Retrieved model ID does not match registered model ID.")
            print(f"Retrieved model from PostgreSQL: id={fetched.id}")

            # Verify duplicate model registration rejection (savepoint-safe)
            try:
                await svc.register_model(
                    name="ResNet-18",
                    description="Duplicate attempt",
                    task_type="image_classification",
                    architecture="resnet18",
                    actor="registry_demo",
                )
            except RegistryError as exc:
                print(f"Duplicate model rejected: {exc.code.value}")

            # Verify checksum mismatch rejection
            bad_sha = "0" * 64
            try:
                store.put(artifact_path, expected_sha256=bad_sha)
            except RegistryError as exc:
                print(f"Checksum mismatch rejected: {exc.code.value}")

            await svc.record_validation_evidence(
                artifact=artifact,
                backend="pytorch",
                backend_version="2.15.0+cu132",
                device_type="cuda",
                device_hardware_identity="RTX 4060 Laptop GPU",
                precision="fp32",
                batch_size=1,
                input_signature="(-1,3,224,224):float32",
                validation_policy_version="combined_v1",
                numerical_metrics={"max_abs_error": 3.099e-6, "cosine_similarity": 1.0},
                validation_status=ValidationOutcome.VALIDATED_PASS,
                actor="registry_demo",
            )
            await svc.transition_version_status(
                version_id=version.id, target=VersionStatus.VALIDATING, actor="registry_demo"
            )
            await svc.transition_version_status(
                version_id=version.id, target=VersionStatus.READY, actor="registry_demo"
            )

            # Create newer versions and verify numeric semantic version ordering (1.10.0 > 1.9.0)
            v_19 = await svc.create_version(
                model_id=model.id,
                version="1.9.0",
                framework="pytorch",
                input_schema={"name": "input", "shape": [-1, 3, 224, 224], "dtype": "float32"},
                output_schema={"name": "logits", "shape": [-1, 1000], "dtype": "float32"},
                model_metadata={"note": "ordering check"},
                actor="registry_demo",
            )
            await svc.create_version(
                model_id=model.id,
                version="1.10.0",
                framework="pytorch",
                input_schema={"name": "input", "shape": [-1, 3, 224, 224], "dtype": "float32"},
                output_schema={"name": "logits", "shape": [-1, 1000], "dtype": "float32"},
                model_metadata={"note": "ordering check"},
                actor="registry_demo",
            )
            ordered = await svc.list_versions(model.id, include_archived=True)
            print(f"Numeric version order (desc): {[v.version for v in ordered]}")

            # Archive version 1.9.0 and verify active list excludes it
            await svc.archive_version(version_id=v_19.id, actor="registry_demo")
            active = await svc.list_versions(model.id, include_archived=False)
            print(f"Active versions after archiving 1.9.0: {[v.version for v in active]}")

            consistency = await svc.inspect_consistency()
            print(f"Consistency check: consistent={consistency.is_consistent}")
    finally:
        await engine.dispose()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="InferGrid PostgreSQL registry demo")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Read-only check verifying persisted registry rows after DB restart.",
    )
    args = parser.parse_args()
    return asyncio.run(run_demo(verify_only=args.verify_only))


if __name__ == "__main__":
    raise SystemExit(main())
