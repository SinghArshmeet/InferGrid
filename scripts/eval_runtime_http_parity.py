"""Section 11 — Real-image ResNet-18 parity across Direct PyTorch, Worker Runtime, and HTTP API.

Requires live PostgreSQL 16 + Redis 7 + verified ImageNetV2 dataset cache.
Usage:
  PYTHONPATH=. uv run python scripts/eval_runtime_http_parity.py --device cuda --samples 50
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import tempfile
import time
from pathlib import Path
from uuid import uuid4

import httpx
import numpy as np
import torch
from backend.api.app import create_app
from backend.auth.passwords import hash_password
from backend.auth.permissions import Role
from backend.core.config import Settings
from backend.database.configuration import DatabaseSettings
from backend.database.models.auth import UserORM
from backend.database.repositories.registry_repo import SqlAlchemyRegistryRepository
from backend.database.session import (
    create_engine_from_settings,
    create_session_factory,
    session_scope,
)
from backend.registry.contracts import ArtifactFormat, ValidationOutcome, VersionStatus
from backend.registry.service import ModelRegistryService
from backend.storage.local import LocalArtifactStore
from engine.contracts.configuration import (
    BackendConfig,
    BackendType,
    DeviceKind,
    ModelIdentity,
    ModelSpec,
    PrecisionKind,
    PrecisionPolicy,
    TensorDType,
    TensorSpec,
)
from engine.contracts.requests import InferenceRequest, TensorPayload
from engine.runtime.manager import RuntimeManager
from engine.runtime.precision import ArtifactBatchValidationSnapshot
from evaluation.adapters.pytorch import PyTorchEvaluationAdapter, get_torchvision_categories
from evaluation.config import DEFAULT_CACHE_ROOT
from evaluation.contracts import EvaluationProfile
from evaluation.datasets.base import select_profile_samples
from evaluation.datasets.imagenet_v2 import load_or_build_imagenet_v2_manifest
from PIL import Image
from sqlalchemy import text


async def _wait_op(
    client: httpx.AsyncClient, headers: dict[str, str], op_id: str, timeout_s: float = 90.0
) -> dict[str, object]:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        r = await client.get(f"/api/v1/deployments/operations/{op_id}", headers=headers)
        r.raise_for_status()
        body: dict[str, object] = r.json()
        if body["status"] in {"succeeded", "failed", "cancelled"}:
            return body
        await asyncio.sleep(0.1)
    raise TimeoutError(f"Operation {op_id} timed out after {timeout_s}s")


async def run_parity(device: str, num_samples: int, output_json: Path) -> None:
    db_url = DatabaseSettings().database_url
    redis_url = os.getenv("INFERGRID_REDIS_URL", "redis://127.0.0.1:6379/15")
    jwt_secret = os.getenv("INFERGRID_JWT_SECRET") or "parity-secret-key-at-least-32-chars-long"
    hw_id = "cpu" if device == "cpu" else str(torch.cuda.get_device_name(0))
    torch_ver = str(torch.__version__)
    raw_cache_path = Path.home() / ".cache/torch/hub/checkpoints/resnet18-f37072fd.pth"
    if not raw_cache_path.is_file():
        raise FileNotFoundError(f"Cached ResNet-18 checkpoint missing: {raw_cache_path}")

    cats = get_torchvision_categories("resnet18")
    manifest = load_or_build_imagenet_v2_manifest(
        DEFAULT_CACHE_ROOT / "imagenetv2", reference_categories=cats, verify_images=False
    )
    samples = select_profile_samples(
        manifest, EvaluationProfile.SMOKE, seed=42, max_samples=num_samples
    )
    ds_dir = Path(manifest.dataset_root)

    # Preprocess EVERY image once with exact official ResNet18_Weights.IMAGENET1K_V1 transform
    # so all 3 tiers receive bit-identical normalized tensors (zero duplicate normalization).
    adapter = PyTorchEvaluationAdapter(model_name="resnet18", device="cpu", precision="fp32")
    adapter.load()
    # Export canonical PyTorch 2.x state_dict (torchvision's legacy f37072fd .pth omits the 20
    # BatchNorm num_batches_tracked buffers, which InferGrid's strict loader rightly requires).
    tmpdir_obj = tempfile.TemporaryDirectory()
    tmp_root = Path(tmpdir_obj.name)
    weight_path = tmp_root / "resnet18_imagenet1k_v1_canonical.pt"
    torch.save(adapter._model.state_dict(), weight_path)
    import hashlib

    weight_sha = hashlib.sha256(weight_path.read_bytes()).hexdigest()

    tensors: list[torch.Tensor] = []
    labels: list[int] = []
    for s in samples:
        with Image.open(ds_dir / s.relative_path) as im:
            tensors.append(adapter.preprocess_image(im).unsqueeze(0))
            labels.append(s.label)

    # Tier 1: Direct PyTorch CPU FP32 reference
    ref_logits_list: list[np.ndarray] = []
    ref_ms: list[float] = []
    for t in tensors:
        res = adapter.execute_batch(t)
        ref_logits_list.append(res.logits[0])
        ref_ms.append(res.model_only_ms)
    adapter.unload()
    ref_logits = np.stack(ref_logits_list, axis=0)
    labels_np = np.asarray(labels, dtype=np.int64)

    # Tier 2: Isolated InferGrid RuntimeManager worker (normalize_input=False!)
    rt = RuntimeManager()
    rt.start()
    worker_logits_list: list[np.ndarray] = []
    worker_ms: list[float] = []
    try:
        spec = ModelSpec(
            identity=ModelIdentity(model_id="resnet18", version="1.0.0"),
            architecture="resnet18",
            input_spec=TensorSpec(name="input", shape=(-1, 3, 224, 224), dtype=TensorDType.FLOAT32),
            output_spec=TensorSpec(name="logits", shape=(-1, 1000), dtype=TensorDType.FLOAT32),
            min_batch_size=1,
            max_batch_size=1,
            normalize_input=False,
            backend_config=BackendConfig(
                backend=BackendType.PYTORCH,
                device=DeviceKind(device),
                precision=PrecisionPolicy(requested=PrecisionKind.FP32),
                artifact_path=str(weight_path),
                artifact_sha256=weight_sha,
            ),
            validation_snapshot=ArtifactBatchValidationSnapshot(
                model_id="resnet18",
                model_version="1.0.0",
                artifact_id="parity-local-canonical",
                artifact_sha256=weight_sha,
                backend="pytorch",
                backend_version=torch_ver,
                device_type=device,
                device_hardware_identity=hw_id,
                precision="fp32",
                input_signature="(1,3,224,224):float32",
                policy_version="combined_v1",
                passed_batch_sizes=frozenset({1}),
            ),
        )
        rt.load_model(spec)
        # Warmup
        w_req = InferenceRequest(
            request_id="parity-warmup",
            model=ModelIdentity(model_id="resnet18", version="1.0.0"),
            tensor=TensorPayload(
                name="input",
                shape=(1, 3, 224, 224),
                dtype=TensorDType.FLOAT32,
                data=tensors[0].numpy().astype(np.float32).tobytes(),
            ),
            precision=PrecisionKind.FP32,
            deadline_ms=30000.0,
        )
        rt.infer(w_req)

        for i, t in enumerate(tensors):
            req = InferenceRequest(
                request_id=f"parity-w-{i}",
                model=ModelIdentity(model_id="resnet18", version="1.0.0"),
                tensor=TensorPayload(
                    name="input",
                    shape=(1, 3, 224, 224),
                    dtype=TensorDType.FLOAT32,
                    data=t.numpy().astype(np.float32).tobytes(),
                ),
                precision=PrecisionKind.FP32,
                deadline_ms=30000.0,
            )
            t0 = time.perf_counter_ns()
            resp = rt.infer(req)
            worker_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)
            arr = np.frombuffer(resp.output.data, dtype=np.float32).reshape(resp.output.shape)
            worker_logits_list.append(arr[0].copy())
    finally:
        rt.shutdown()
    worker_logits = np.stack(worker_logits_list, axis=0)

    # Tier 3: Authenticated InferGrid HTTP inference (real PostgreSQL + Redis + deployment API)
    suffix = uuid4().hex[:8]
    email = f"parity-{suffix}@infergrid.test"
    pw = "ParityPass!123456"
    http_logits_list: list[np.ndarray] = []
    http_ms: list[float] = []
    mid = vid = aid = user_id = None
    dep_id = None
    eng = create_engine_from_settings(DatabaseSettings(database_url=db_url))
    sf = create_session_factory(eng)
    try:
        with tempfile.TemporaryDirectory() as http_tmpdir:
            store_root = Path(http_tmpdir) / "store"
            store = LocalArtifactStore(store_root)
            async with session_scope(sf) as session:
                user = UserORM(
                    email=email,
                    password_hash=hash_password(pw),
                    display_name="Parity Tester",
                    role=Role.ADMIN.value,
                    is_active=True,
                )
                session.add(user)
                await session.flush()
                user_id = user.id
                reg = ModelRegistryService(SqlAlchemyRegistryRepository(session), store)
                model = await reg.register_model(
                    name=f"parity-r18-{suffix}",
                    description="Phase 6.5 ResNet-18 real-image HTTP parity verification",
                    task_type="classification",
                    architecture="resnet18",
                    owner_user_id=user.id,
                )
                mid = model.id
                ver = await reg.create_version(
                    model_id=model.id,
                    version="1.0.0",
                    framework="pytorch",
                    input_schema={"name": "input", "shape": [1, 3, 224, 224], "dtype": "float32"},
                    output_schema={"name": "logits", "shape": [1, 1000], "dtype": "float32"},
                )
                vid = ver.id
                art = await reg.register_artifact(
                    version_id=ver.id,
                    source_path=weight_path,
                    artifact_format=ArtifactFormat.PYTORCH_STATE_DICT,
                )
                aid = art.id
                await reg.transition_version_status(
                    version_id=ver.id, target=VersionStatus.VALIDATING
                )
                await reg.transition_version_status(version_id=ver.id, target=VersionStatus.READY)
                await reg.record_validation_evidence(
                    artifact=art,
                    backend="pytorch",
                    backend_version=torch_ver,
                    device_type=device,
                    device_hardware_identity=hw_id,
                    precision="fp32",
                    batch_size=1,
                    input_signature="(1,3,224,224):float32",
                    validation_policy_version="combined_v1",
                    numerical_metrics={"parity_probe": True},
                    validation_status=ValidationOutcome.VALIDATED_PASS,
                )

            settings = Settings(
                environment="testing",
                database_url=db_url,
                redis_url=redis_url,
                jwt_secret=jwt_secret,
                artifact_store_root=str(store_root),
                inference_enabled=True,
                deployment_manager_enabled=True,
                deployment_reconcile_on_startup=False,
                rate_limit_login_per_min=100,
                rate_limit_api_per_min=500,
                rate_limit_inference_per_min=500,
            )
            app = create_app(settings)
            async with (
                app.router.lifespan_context(app),
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://parity",
                    timeout=60.0,
                ) as client,
            ):
                tok_r = await client.post(
                    "/api/v1/auth/login", json={"email": email, "password": pw}
                )
                tok_r.raise_for_status()
                hdr = {"Authorization": f"Bearer {tok_r.json()['access_token']}"}
                dep_r = await client.post(
                    "/api/v1/deployments",
                    headers=hdr,
                    json={
                        "model_id": str(mid),
                        "version": "1.0.0",
                        "artifact_id": str(aid),
                        "device_type": device,
                        "precision": "fp32",
                        "max_batch_size": 1,
                        "auto_activate": True,
                    },
                )
                dep_r.raise_for_status()
                dep_id = dep_r.json()["deployment_id"]
                op = await _wait_op(client, hdr, dep_r.json()["operation_id"])
                if op["status"] != "succeeded":
                    raise RuntimeError(f"Deployment failed: {op}")

                for t in tensors:
                    flat = t.numpy().astype(np.float32).ravel().tolist()
                    t0 = time.perf_counter_ns()
                    ir = await client.post(
                        f"/api/v1/inference/{mid}",
                        headers=hdr,
                        json={"shape": [1, 3, 224, 224], "dtype": "float32", "data": flat},
                    )
                    http_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)
                    ir.raise_for_status()
                    body = ir.json()
                    http_logits_list.append(np.asarray(body["output_data"], dtype=np.float32))
                await client.post(f"/api/v1/deployments/{dep_id}/stop", headers=hdr)
    finally:
        tmpdir_obj.cleanup()
        # Clean disposable test records so dev DB stays pristine.
        async with eng.begin() as conn:
            if mid is not None:
                await conn.execute(text("DELETE FROM model_routing WHERE model_id=:m"), {"m": mid})
                await conn.execute(text("DELETE FROM deployments WHERE model_id=:m"), {"m": mid})
            if aid is not None:
                await conn.execute(
                    text("DELETE FROM validation_records WHERE artifact_id=:a"), {"a": aid}
                )
            if vid is not None:
                await conn.execute(
                    text("DELETE FROM model_artifacts WHERE model_version_id=:v"), {"v": vid}
                )
            if mid is not None:
                await conn.execute(text("DELETE FROM model_versions WHERE model_id=:m"), {"m": mid})
                await conn.execute(text("DELETE FROM models WHERE id=:m"), {"m": mid})
            if user_id is not None:
                await conn.execute(
                    text("DELETE FROM auth_sessions WHERE user_id=:u"), {"u": user_id}
                )
                await conn.execute(
                    text("DELETE FROM security_audit_events WHERE actor=:a"), {"a": email}
                )
                await conn.execute(text("DELETE FROM users WHERE id=:u"), {"u": user_id})
        await eng.dispose()

    http_logits = np.stack(http_logits_list, axis=0)

    def _summarize(name: str, cand: np.ndarray, lats: list[float]) -> dict[str, object]:
        diff = np.abs(cand.astype(np.float64) - ref_logits.astype(np.float64))
        ref_pred = np.argmax(ref_logits, axis=1)
        cand_pred = np.argmax(cand, axis=1)
        dots = np.sum(ref_logits.astype(np.float64) * cand.astype(np.float64), axis=1)
        norms = np.linalg.norm(ref_logits.astype(np.float64), axis=1) * np.linalg.norm(
            cand.astype(np.float64), axis=1
        )
        return {
            "tier": name,
            "num_samples": len(labels_np),
            "top1_accuracy": float(np.mean(cand_pred == labels_np)),
            "ref_top1_accuracy": float(np.mean(ref_pred == labels_np)),
            "top1_agreement": float(np.mean(cand_pred == ref_pred)),
            "mean_abs_logit_error": float(np.mean(diff)),
            "max_abs_logit_error": float(np.max(diff)),
            "mean_cosine_similarity": float(np.mean(dots / np.maximum(norms, 1e-12))),
            "p50_ms": float(np.quantile(lats, 0.50)),
            "p95_ms": float(np.quantile(lats, 0.95)),
            "mean_ms": float(np.mean(lats)),
        }

    report = {
        "model": "resnet18",
        "device": device,
        "hardware_identity": hw_id,
        "weight_sha256_prefix": "f37072fd",
        "dataset": "imagenet_v2_matched_frequency",
        "num_samples": num_samples,
        "direct_pytorch_cpu_ref": {
            "top1_accuracy": float(np.mean(np.argmax(ref_logits, axis=1) == labels_np)),
            "p50_ms": float(np.quantile(ref_ms, 0.50)),
            "p95_ms": float(np.quantile(ref_ms, 0.95)),
        },
        "worker_runtime": _summarize("infergrid_worker_runtime", worker_logits, worker_ms),
        "http_api": _summarize("infergrid_authenticated_http", http_logits, http_ms),
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    await asyncio.to_thread(output_json.write_text, json.dumps(report, indent=2), "utf-8")
    print(json.dumps(report, indent=2))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--samples", type=int, default=50)
    p.add_argument("--output", type=Path, default=Path("evaluation/results/parity_resnet18.json"))
    args = p.parse_args()
    asyncio.run(run_parity(args.device, args.samples, args.output))


if __name__ == "__main__":
    main()
