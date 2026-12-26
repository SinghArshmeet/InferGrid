"""Disposable-DB EXPLAIN (ANALYZE, BUFFERS) benchmark for Phase 9.5 hot-path queries.

Creates realistic synthetic cardinality inside ``infergrid_bench_p95_explain``
(never touches development data) and records exact query plans, shared buffer
hits/reads, and execution times for:
- API key lookup (separate vs joined with owner)
- API key last_used_at update (unconditional vs conditional debounce)
- JWT user lookup
- Model + route + active deployment lookup (separate vs joined)
- Version lookup (list_versions LIMIT 1000 vs single PK/semver lookup)
- Artifacts for version lookup
- Validation evidence lookup (full N+1 vs targeted exact-signature filtered)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from backend.auth.api_keys import digest_api_key
from backend.database.configuration import DatabaseSettings
from backend.database.models.auth import ApiKeyORM, UserORM
from backend.database.models.deployments import DeploymentORM, ModelRoutingORM
from backend.database.models.registry import (
    ModelArtifactORM,
    ModelORM,
    ModelVersionORM,
    ValidationRecordORM,
)
from backend.database.session import (
    create_engine_from_settings,
    create_session_factory,
    session_scope,
)
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession


def _load_env_map() -> dict[str, str]:
    env: dict[str, str] = {}
    env_file = Path(".env")
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def _admin_db_url(target_db: str) -> str:
    env = _load_env_map()
    base = os.environ.get("INFERGRID_DATABASE_URL") or env["INFERGRID_DATABASE_URL"]
    return base.rsplit("/", 1)[0] + f"/{target_db}"


def _pg_exec(sql: str, db: str = "postgres") -> None:
    env = _load_env_map()
    pg_user = os.environ.get("POSTGRES_USER") or env["POSTGRES_USER"]
    subprocess.run(  # noqa: S603
        [  # noqa: S607
            "docker",
            "exec",
            "infergrid-postgres",
            "psql",
            "-v",
            "ON_ERROR_STOP=1",
            "-U",
            pg_user,
            "-d",
            db,
            "-c",
            sql,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )


async def _seed_cardinality(db_url: str) -> dict[str, Any]:
    eng = create_engine_from_settings(DatabaseSettings(database_url=db_url))
    sf = create_session_factory(eng)
    now = datetime.now(tz=UTC)
    try:
        async with session_scope(sf) as session:
            users: list[UserORM] = []
            for i in range(50):
                u = UserORM(
                    email=f"explain-user-{i}@infergrid.local",
                    password_hash="x" * 60,
                    display_name=f"Explain User {i}",
                    role="developer" if i % 5 else "admin",
                    is_active=True,
                )
                users.append(u)
            session.add_all(users)
            await session.flush()

            keys: list[ApiKeyORM] = []
            target_public_id = ""
            target_key_id: uuid.UUID | None = None
            for i in range(500):
                pid = f"exkey{i:07d}"
                k = ApiKeyORM(
                    user_id=users[i % len(users)].id,
                    name=f"key-{i}",
                    public_id=pid,
                    key_digest=digest_api_key(f"ig_live_{pid}_secret{i}"),
                    scopes=["inference:execute"],
                    last_used_at=now - timedelta(seconds=120)
                    if i == 0
                    else now - timedelta(seconds=i % 300),
                )
                keys.append(k)
                if i == 0:
                    target_public_id = pid
            session.add_all(keys)
            await session.flush()
            target_key_id = keys[0].id

            target_user = users[0]
            model = ModelORM(
                name="Explain ResNet18",
                normalized_name="explain-resnet18",
                description="cardinality fixture",
                task_type="image_classification",
                architecture="resnet18",
                owner_user_id=target_user.id,
                visibility="shared",
            )
            session.add(model)
            await session.flush()

            # 20 background models to make planner choose indexes realistically
            bg_models = [
                ModelORM(
                    name=f"Bg Model {i}",
                    normalized_name=f"bg-model-{i}",
                    description="bg",
                    task_type="image_classification",
                    architecture="resnet18",
                    owner_user_id=users[i % len(users)].id,
                    visibility="private",
                )
                for i in range(20)
            ]
            session.add_all(bg_models)
            await session.flush()

            versions: list[ModelVersionORM] = []
            for maj in range(5):
                for mn in range(10):
                    versions.append(
                        ModelVersionORM(
                            model_id=model.id,
                            version=f"{maj}.{mn}.0",
                            version_major=maj,
                            version_minor=mn,
                            version_patch=0,
                            framework="pytorch",
                            input_schema={
                                "name": "input",
                                "shape": [-1, 3, 224, 224],
                                "dtype": "float32",
                            },
                            output_schema={
                                "name": "logits",
                                "shape": [-1, 1000],
                                "dtype": "float32",
                            },
                            status="ready",
                        )
                    )
            session.add_all(versions)
            await session.flush()
            target_ver = versions[-1]

            artifacts: list[ModelArtifactORM] = []
            for idx in range(5):
                fmt = "pytorch_state_dict" if idx < 3 else "onnx"
                artifacts.append(
                    ModelArtifactORM(
                        model_version_id=target_ver.id,
                        artifact_format=fmt,
                        storage_backend="local",
                        storage_key=f"explain/{target_ver.id}/{idx}.bin",
                        sha256_digest=f"{idx:064x}",
                        size_bytes=45_000_000,
                        artifact_metadata={},
                    )
                )
            session.add_all(artifacts)
            await session.flush()
            target_art = artifacts[0]

            val_rows: list[ValidationRecordORM] = []
            for art in artifacts:
                for backend in ("pytorch", "onnxruntime"):
                    for prec in ("fp32", "fp16"):
                        for bs in (1, 2, 4, 8, 16, 32):
                            for pol in ("combined_v1", "strict_v1"):
                                val_rows.append(
                                    ValidationRecordORM(
                                        artifact_id=art.id,
                                        artifact_digest=art.sha256_digest,
                                        backend=backend,
                                        backend_version="2.15.0+cu132"
                                        if backend == "pytorch"
                                        else "1.32.0",
                                        device_type="cuda",
                                        device_hardware_identity="RTX-4060-LAPTOP",
                                        precision=prec,
                                        batch_size=bs,
                                        input_signature=(
                                            "(-1,3,224,224):float32"
                                            if backend == "pytorch"
                                            else (
                                                "(-1,3,224,224):float32|tf32=0|opt=all"
                                                "|algo=EXHAUSTIVE|iobind=0"
                                            )
                                        ),
                                        validation_policy_version=pol,
                                        numerical_metrics={"max_abs": 1e-6},
                                        validation_status="validated_pass",
                                    )
                                )
            # Extra historical validation records on other versions/artifacts
            for v in versions[:10]:
                a = ModelArtifactORM(
                    model_version_id=v.id,
                    artifact_format="pytorch_state_dict",
                    storage_backend="local",
                    storage_key=f"explain/{v.id}/hist.bin",
                    sha256_digest=uuid.uuid4().hex * 2,
                    size_bytes=45_000_000,
                    artifact_metadata={},
                )
                session.add(a)
                await session.flush()
                for bs in (1, 2, 4, 8, 16, 32):
                    val_rows.append(
                        ValidationRecordORM(
                            artifact_id=a.id,
                            artifact_digest=a.sha256_digest,
                            backend="pytorch",
                            backend_version="2.15.0+cu132",
                            device_type="cuda",
                            device_hardware_identity="RTX-4060-LAPTOP",
                            precision="fp32",
                            batch_size=bs,
                            input_signature="(-1,3,224,224):float32",
                            validation_policy_version="combined_v1",
                            numerical_metrics={"max_abs": 1e-6},
                            validation_status="validated_pass",
                        )
                    )
            session.add_all(val_rows)
            await session.flush()

            dep = DeploymentORM(
                model_id=model.id,
                model_version_id=target_ver.id,
                artifact_id=target_art.id,
                artifact_sha256=target_art.sha256_digest,
                backend="pytorch",
                backend_version="2.15.0+cu132",
                device_type="cuda",
                device_identity="RTX-4060-LAPTOP",
                precision="fp32",
                validated_batch_sizes=[1, 2, 4, 8, 16, 32],
                validation_policy_version="combined_v1",
                max_batch_size=32,
                deployment_config={},
                runtime_instance_key=f"explain-resnet18:{target_ver.version}#dep1",
                desired_state="active",
                observed_state="active",
                generation=1,
                created_by_user_id=target_user.id,
                created_by_actor="admin",
            )
            session.add(dep)
            await session.flush()
            route = ModelRoutingORM(
                model_id=model.id,
                active_deployment_id=dep.id,
                activation_generation=1,
                activated_by="admin",
            )
            session.add(route)
            await session.flush()

        # Run ANALYZE so planner has fresh statistics
        async with eng.begin() as conn:
            await conn.execute(text("ANALYZE"))

        return {
            "user_id": str(target_user.id),
            "api_key_id": str(target_key_id),
            "api_key_public_id": target_public_id,
            "model_id": str(model.id),
            "version_id": str(target_ver.id),
            "version_str": target_ver.version,
            "artifact_id": str(target_art.id),
            "artifact_sha256": target_art.sha256_digest,
            "deployment_id": str(dep.id),
            "counts": {
                "users": 50,
                "api_keys": 500,
                "models": 21,
                "versions_on_target_model": 50,
                "artifacts_on_target_version": 5,
                "validation_records_total": len(val_rows),
            },
        }
    finally:
        await eng.dispose()


async def _explain(
    session: AsyncSession,
    sql: str,
    params: dict[str, Any],
) -> dict[str, Any]:
    res = await session.execute(
        text(f"EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) {sql}"),
        params,
    )
    payload = res.scalar_one()
    doc = payload[0]
    plan = doc["Plan"]
    return {
        "planning_time_ms": round(float(doc.get("Planning Time", 0.0)), 4),
        "execution_time_ms": round(float(doc.get("Execution Time", 0.0)), 4),
        "shared_hit_blocks": int(plan.get("Shared Hit Blocks", 0)),
        "shared_read_blocks": int(plan.get("Shared Read Blocks", 0)),
        "node_type": plan.get("Node Type"),
        "actual_rows": int(plan.get("Actual Rows", 0)),
        "plan": plan,
    }


async def _run_explains(db_url: str, ids: dict[str, Any]) -> dict[str, Any]:
    eng = create_engine_from_settings(DatabaseSettings(database_url=db_url))
    sf = create_session_factory(eng)
    queries: list[tuple[str, str, dict[str, Any]]] = [
        (
            "auth_api_key_separate",
            "SELECT * FROM api_keys WHERE public_id = :pid",
            {"pid": ids["api_key_public_id"]},
        ),
        (
            "auth_owner_separate",
            "SELECT * FROM users WHERE id = CAST(:uid AS uuid)",
            {"uid": ids["user_id"]},
        ),
        (
            "auth_api_key_joined_owner",
            """
            SELECT k.id, k.user_id, k.public_id, k.key_digest, k.scopes,
                   k.expires_at, k.revoked_at, k.last_used_at,
                   u.email, u.display_name, u.role, u.is_active
            FROM api_keys k
            JOIN users u ON u.id = k.user_id
            WHERE k.public_id = :pid
            """,
            {"pid": ids["api_key_public_id"]},
        ),
        (
            "auth_last_used_unconditional_update",
            "UPDATE api_keys SET last_used_at = now() WHERE id = CAST(:kid AS uuid)",
            {"kid": ids["api_key_id"]},
        ),
        (
            "auth_last_used_debounced_update_skip",
            """
            UPDATE api_keys
            SET last_used_at = now()
            WHERE id = CAST(:kid AS uuid)
              AND (last_used_at IS NULL OR last_used_at < now() - interval '60 seconds')
            """,
            {"kid": ids["api_key_id"]},
        ),
        (
            "meta_model_lookup",
            "SELECT * FROM models WHERE id = CAST(:mid AS uuid)",
            {"mid": ids["model_id"]},
        ),
        (
            "meta_route_lookup",
            "SELECT * FROM model_routing WHERE model_id = CAST(:mid AS uuid)",
            {"mid": ids["model_id"]},
        ),
        (
            "meta_deployment_lookup",
            "SELECT * FROM deployments WHERE id = CAST(:did AS uuid)",
            {"did": ids["deployment_id"]},
        ),
        (
            "meta_list_versions_limit_1000",
            """
            SELECT * FROM model_versions
            WHERE model_id = CAST(:mid AS uuid)
            ORDER BY version_major DESC, version_minor DESC, version_patch DESC, id
            LIMIT 1000
            """,
            {"mid": ids["model_id"]},
        ),
        (
            "meta_version_by_id",
            "SELECT * FROM model_versions WHERE id = CAST(:vid AS uuid)",
            {"vid": ids["version_id"]},
        ),
        (
            "meta_artifacts_for_version",
            (
                "SELECT * FROM model_artifacts "
                "WHERE model_version_id = CAST(:vid AS uuid) ORDER BY created_at, id"
            ),
            {"vid": ids["version_id"]},
        ),
        (
            "meta_validation_per_artifact_unfiltered",
            """
            SELECT * FROM validation_records
            WHERE artifact_id = CAST(:aid AS uuid)
            ORDER BY created_at DESC, id
            """,
            {"aid": ids["artifact_id"]},
        ),
        (
            "meta_validation_filtered_exact_config",
            """
            SELECT batch_size, validation_status
            FROM validation_records
            WHERE artifact_id = CAST(:aid AS uuid)
              AND artifact_digest = :sha
              AND backend = 'pytorch'
              AND backend_version = '2.15.0+cu132'
              AND device_type = 'cuda'
              AND device_hardware_identity = 'RTX-4060-LAPTOP'
              AND precision = 'fp32'
              AND input_signature = :sig
              AND validation_policy_version = 'combined_v1'
            """,
            {
                "aid": ids["artifact_id"],
                "sha": ids["artifact_sha256"],
                "sig": "(-1,3,224,224):float32",
            },
        ),
        (
            "meta_joined_active_inference_context",
            """
            SELECT m.id, m.normalized_name, m.architecture, m.owner_user_id,
                   m.visibility, m.archived_at,
                   r.active_deployment_id, r.activation_generation,
                   d.id AS dep_id, d.model_version_id, d.artifact_id, d.artifact_sha256,
                   d.backend, d.backend_version, d.device_type, d.device_identity,
                   d.precision, d.validation_policy_version, d.deployment_config,
                   d.runtime_instance_key, d.observed_state,
                   v.version, v.status AS version_status, v.archived_at AS version_archived_at,
                   v.input_schema, v.output_schema,
                   a.artifact_format, a.sha256_digest
            FROM models m
            JOIN model_routing r ON r.model_id = m.id
            JOIN deployments d ON d.id = r.active_deployment_id
            JOIN model_versions v ON v.id = d.model_version_id
            JOIN model_artifacts a ON a.id = d.artifact_id
            WHERE m.id = CAST(:mid AS uuid)
            """,
            {"mid": ids["model_id"]},
        ),
    ]

    results: dict[str, Any] = {}
    try:
        # Warm buffers once and run inside rolled-back tx so updates don't mutate fixture
        for name, sql, params in queries:
            async with sf() as session:
                res = await _explain(session, sql, params)
                await session.rollback()
                results[name] = res
    finally:
        await eng.dispose()
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="benchmarks/results/phase-09-5/explain_plans.json")
    args = parser.parse_args()

    db_name = "infergrid_bench_p95_explain"
    db_url = _admin_db_url(db_name)
    _pg_exec(f'DROP DATABASE IF EXISTS "{db_name}" WITH (FORCE)')
    _pg_exec(f'CREATE DATABASE "{db_name}"')
    try:
        env = os.environ.copy()
        env["INFERGRID_DATABASE_URL"] = db_url
        subprocess.run(
            [sys.executable, "-m", "alembic", "upgrade", "head"],
            check=True,
            env=env,
        )
        ids = asyncio.run(_seed_cardinality(db_url))
        plans = asyncio.run(_run_explains(db_url, ids))
        out = {
            "generated_at": datetime.now(tz=UTC).isoformat(),
            "database": db_name,
            "cardinality": ids["counts"],
            "queries": plans,
        }
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"Wrote {out_path}")
        print(
            f"{'query':42s} {'exec_ms':>8s} {'plan_ms':>8s} "
            f"{'hit':>5s} {'read':>5s} {'rows':>5s} {'node'}"
        )
        for name, r in plans.items():
            print(
                f"{name:42s} {r['execution_time_ms']:8.4f} {r['planning_time_ms']:8.4f} "
                f"{r['shared_hit_blocks']:5d} {r['shared_read_blocks']:5d} "
                f"{r['actual_rows']:5d} {r['node_type']}"
            )
    finally:
        _pg_exec(f'DROP DATABASE IF EXISTS "{db_name}" WITH (FORCE)')


if __name__ == "__main__":
    main()
