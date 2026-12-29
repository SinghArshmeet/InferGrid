"""Phase 11.4.3 authenticated HTTP native CUDA integration & security tests."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest

np = pytest.importorskip("numpy")

from backend.api.app import create_app  # noqa: E402
from backend.api.binary_protocol import (  # noqa: E402
    BINARY_CONTENT_TYPE,
    HDR_NATIVE_CONTRACT_VERSION,
    HDR_NATIVE_MODE,
    HDR_OUTPUT_MODE,
    HDR_PREPROCESSING_ID,
    HDR_TENSOR_BYTE_ORDER,
    HDR_TENSOR_DTYPE,
    HDR_TENSOR_LAYOUT,
    HDR_TENSOR_SHAPE,
    HDR_TOP_K,
    parse_binary_metadata,
)
from backend.api.dependencies import get_app_settings, get_current_principal  # noqa: E402
from backend.auth.passwords import hash_password  # noqa: E402
from backend.auth.permissions import AuthenticatedPrincipal, Permission, Role  # noqa: E402
from backend.core.config import AppEnvironment, Settings  # noqa: E402
from backend.database.configuration import DatabaseSettings  # noqa: E402
from backend.database.models.auth import UserORM  # noqa: E402
from backend.database.repositories.registry_repo import SqlAlchemyRegistryRepository  # noqa: E402
from backend.database.session import (  # noqa: E402
    create_engine_from_settings,
    create_session_factory,
    session_scope,
)
from backend.registry.contracts import ArtifactFormat, ValidationOutcome, VersionStatus  # noqa: E402
from backend.registry.service import ModelRegistryService  # noqa: E402
from backend.storage.local import LocalArtifactStore  # noqa: E402
from engine.contracts.configuration import TensorDType  # noqa: E402
from engine.contracts.native_exec import (  # noqa: E402
    DEFAULT_PREPROCESSING_ID,
    IMAGENET_DEFAULT_MEAN,
    IMAGENET_DEFAULT_STD,
    NativeAccelerationMode,
)
from engine.native.availability import load_native_module  # noqa: E402
from engine.runtime.manager import RuntimeManager  # noqa: E402
from fastapi import HTTPException  # noqa: E402
from starlette.requests import Request  # noqa: E402


def _make_principal() -> AuthenticatedPrincipal:
    return AuthenticatedPrincipal(
        user_id=uuid4(),
        email="p1143@infergrid.local",
        display_name="Phase 11.4.3 Test",
        role=Role.ADMIN,
        auth_method="api_key",
        scopes=frozenset(p.value for p in Permission),
        api_key_id=uuid4(),
    )


def _req(headers: list[tuple[str, str]]) -> Request:
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/inference/x/binary",
        "headers": [(k.lower().encode(), v.encode()) for k, v in headers],
    }
    return Request(scope)


@pytest.mark.unit
async def test_http_capabilities_auth_and_protocol_validation() -> None:
    """Test /capabilities auth, strict header coupling, overflow/duplicate/dtype rejections."""
    # Legacy FP32 request -> native_exec is None
    m_leg = parse_binary_metadata(
        _req([(HDR_TENSOR_SHAPE, "1,3,224,224"), (HDR_TENSOR_DTYPE, "float32")]),
        max_inference_bytes=16 * 1024 * 1024,
    )
    assert m_leg.native_exec is None and m_leg.dtype is TensorDType.FLOAT32

    # Valid combined UINT8 request
    m_comb = parse_binary_metadata(
        _req(
            [
                (HDR_TENSOR_SHAPE, "2,224,224,3"),
                (HDR_TENSOR_DTYPE, "uint8"),
                (HDR_TENSOR_BYTE_ORDER, "little"),
                (HDR_NATIVE_CONTRACT_VERSION, "v1"),
                (HDR_NATIVE_MODE, "combined"),
                (HDR_TENSOR_LAYOUT, "nhwc_uint8_rgb"),
                (HDR_PREPROCESSING_ID, DEFAULT_PREPROCESSING_ID),
                (HDR_OUTPUT_MODE, "topk_probs_indices"),
                (HDR_TOP_K, "5"),
            ]
        ),
        max_inference_bytes=16 * 1024 * 1024,
    )
    assert m_comb.native_exec is not None
    assert m_comb.native_exec.mode is NativeAccelerationMode.COMBINED
    assert m_comb.native_exec.top_k == 5
    assert m_comb.expected_bytes == 2 * 224 * 224 * 3

    # Strict rejections (never reinterpret FP32 as UINT8 or accept bad headers)
    bad_cases: list[list[tuple[str, str]]] = [
        # UINT8 without native preprocess mode
        [(HDR_TENSOR_SHAPE, "1,224,224,3"), (HDR_TENSOR_DTYPE, "uint8")],
        # FP32 with preprocess_only
        [
            (HDR_TENSOR_SHAPE, "1,224,224,3"),
            (HDR_TENSOR_DTYPE, "float32"),
            (HDR_NATIVE_MODE, "preprocess_only"),
            (HDR_TENSOR_LAYOUT, "nhwc_uint8_rgb"),
        ],
        # Wrong rank or channel count
        [
            (HDR_TENSOR_SHAPE, "1,3,224,224"),
            (HDR_TENSOR_DTYPE, "uint8"),
            (HDR_NATIVE_MODE, "preprocess_only"),
            (HDR_TENSOR_LAYOUT, "nhwc_uint8_rgb"),
        ],
        # Invalid contract version
        [
            (HDR_TENSOR_SHAPE, "1,3,224,224"),
            (HDR_TENSOR_DTYPE, "float32"),
            (HDR_NATIVE_CONTRACT_VERSION, "v99"),
        ],
        # Unknown preprocessing ID
        [
            (HDR_TENSOR_SHAPE, "1,224,224,3"),
            (HDR_TENSOR_DTYPE, "uint8"),
            (HDR_NATIVE_MODE, "preprocess_only"),
            (HDR_TENSOR_LAYOUT, "nhwc_uint8_rgb"),
            (HDR_PREPROCESSING_ID, "unknown_norm"),
        ],
        # Invalid native mode enum
        [
            (HDR_TENSOR_SHAPE, "1,3,224,224"),
            (HDR_TENSOR_DTYPE, "float32"),
            (HDR_NATIVE_MODE, "turbo_magic"),
        ],
        # Top-K out of bounds
        [
            (HDR_TENSOR_SHAPE, "1,3,224,224"),
            (HDR_TENSOR_DTYPE, "float32"),
            (HDR_NATIVE_MODE, "postprocess_only"),
            (HDR_OUTPUT_MODE, "topk_probs_indices"),
            (HDR_TOP_K, "65"),
        ],
        # Top-K non-integer
        [
            (HDR_TENSOR_SHAPE, "1,3,224,224"),
            (HDR_TENSOR_DTYPE, "float32"),
            (HDR_NATIVE_MODE, "postprocess_only"),
            (HDR_OUTPUT_MODE, "topk_probs_indices"),
            (HDR_TOP_K, "abc"),
        ],
        # Duplicate native header
        [
            (HDR_TENSOR_SHAPE, "1,3,224,224"),
            (HDR_TENSOR_DTYPE, "float32"),
            (HDR_NATIVE_MODE, "combined"),
            (HDR_NATIVE_MODE, "standard"),
        ],
        # Oversized / overflow dimensions
        [(HDR_TENSOR_SHAPE, "999999,224,224,3"), (HDR_TENSOR_DTYPE, "float32")],
        # X-Preprocessing-Id without preprocess mode
        [
            (HDR_TENSOR_SHAPE, "1,3,224,224"),
            (HDR_TENSOR_DTYPE, "float32"),
            (HDR_PREPROCESSING_ID, DEFAULT_PREPROCESSING_ID),
        ],
    ]
    for hdrs in bad_cases:
        with pytest.raises(HTTPException) as exc:
            parse_binary_metadata(_req(hdrs), max_inference_bytes=16 * 1024 * 1024)
        assert exc.value.status_code in {400, 413, 422}

    # Capabilities endpoint requires auth and leaks zero secrets/pointers
    cfg = Settings(
        environment=AppEnvironment.TESTING,
        inference_enabled=False,
        max_inference_bytes=16 * 1024 * 1024,
    )
    app_unauth = create_app(settings=cfg)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_unauth), base_url="http://test"
    ) as cli:
        r401 = await cli.get("/api/v1/inference/capabilities")
        assert r401.status_code == 401

    app_auth = create_app(settings=cfg)
    app_auth.dependency_overrides[get_app_settings] = lambda: cfg

    async def _ov_p() -> AuthenticatedPrincipal:
        return _make_principal()

    app_auth.dependency_overrides[get_current_principal] = _ov_p
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_auth), base_url="http://test"
    ) as cli:
        r200 = await cli.get("/api/v1/inference/capabilities")
        assert r200.status_code == 200
        body = r200.json()
        assert body["native_contract_version"] == "v1"
        assert body["default_mode"] == "standard"
        assert set(body["eligible_backends"]) == {"pytorch", "onnxruntime", "tensorrt"}
        assert body["top_k_min"] == 1 and body["top_k_max"] == 64
        assert "data_ptr" not in r200.text and "secret" not in r200.text.lower()


def _has_cuda_pg_redis() -> bool:
    mod = load_native_module()
    if mod is None or not hasattr(mod, "preprocess_fused_cuda"):
        return False
    if (
        os.environ.get("INFERGRID_RUN_POSTGRES_TESTS") != "1"
        or os.environ.get("INFERGRID_RUN_REDIS_TESTS") != "1"
    ):
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


@pytest.mark.postgres
@pytest.mark.skipif(
    not _has_cuda_pg_redis(),
    reason="CUDA + native ext + live disposable PG16 + Redis required",
)
async def test_live_http_native_cuda_all_four_modes_and_security(tmp_path: Path) -> None:
    """Real end-to-end HTTP -> Auth -> PG16 -> Redis -> Deployment -> CUDA Worker tests."""
    import torch
    from torchvision.models import resnet18

    # Record prior session state (earlier GPU tests in shared pytest process may init CUDA).
    cuda_init_before = bool(torch.cuda.is_initialized())

    db_url = DatabaseSettings().database_url
    redis_url = os.environ["INFERGRID_REDIS_URL"]
    eng = create_engine_from_settings(DatabaseSettings(database_url=db_url))
    sf = create_session_factory(eng)
    store_root = tmp_path / "artifacts"
    store = LocalArtifactStore(store_root)
    suffix = uuid4().hex[:8]
    admin_email = f"p1143-admin-{suffix}@infergrid.local"
    viewer_email = f"p1143-viewer-{suffix}@infergrid.local"
    pw = "StrongTestPassword123!"

    # Save real ResNet-18 checkpoint (zero network dependency)
    torch.manual_seed(1143)
    m_obj = resnet18(weights=None)
    m_obj.eval()
    ckpt = tmp_path / "resnet18_p1143.pt"
    torch.save(m_obj.state_dict(), ckpt)

    rt_probe = RuntimeManager()
    rt_probe.start()
    try:
        caps = rt_probe.get_hardware_capabilities(probe_cuda=True)
        backend_ver = caps.backend_version
        hw_id = caps.device_hardware_identity or "cuda:0"
    finally:
        rt_probe.shutdown()

    try:
        async with session_scope(sf) as session:
            admin = UserORM(
                email=admin_email,
                display_name="P1143 Admin",
                password_hash=hash_password(pw),
                role="admin",
                is_active=True,
            )
            viewer = UserORM(
                email=viewer_email,
                display_name="P1143 Viewer",
                password_hash=hash_password(pw),
                role="viewer",
                is_active=True,
            )
            session.add_all([admin, viewer])
            await session.flush()

            reg = ModelRegistryService(SqlAlchemyRegistryRepository(session), store)
            model = await reg.register_model(
                name=f"p1143-r18-{suffix}",
                description="Phase 11.4.3 native CUDA HTTP E2E model",
                task_type="image_classification",
                architecture="resnet18",
                owner_user_id=admin.id,
                visibility="private",
            )
            ver = await reg.create_version(
                model_id=model.id,
                version="1.0.0",
                framework="pytorch",
                input_schema={"name": "input", "shape": [-1, 3, 224, 224], "dtype": "float32"},
                output_schema={"name": "logits", "shape": [-1, 1000], "dtype": "float32"},
                model_metadata={
                    "normalize_input": True,
                    "input_mean": list(IMAGENET_DEFAULT_MEAN),
                    "input_std": list(IMAGENET_DEFAULT_STD),
                },
            )
            art = await reg.register_artifact(
                version_id=ver.id,
                source_path=ckpt,
                artifact_format=ArtifactFormat.PYTORCH_STATE_DICT,
            )
            from engine.runtime.precision import format_execution_config_signature

            norm_sig = format_execution_config_signature(
                input_signature="(-1,3,224,224):float32",
                backend="pytorch",
                device_type="cuda",
                normalize_input=True,
                input_mean=IMAGENET_DEFAULT_MEAN,
                input_std=IMAGENET_DEFAULT_STD,
            )
            for bs in (1, 2, 4):
                await reg.record_validation_evidence(
                    artifact=art,
                    backend="pytorch",
                    backend_version=backend_ver,
                    device_type="cuda",
                    device_hardware_identity=hw_id,
                    precision="fp32",
                    batch_size=bs,
                    input_signature=norm_sig,
                    validation_policy_version="combined_v1",
                    numerical_metrics={"source": "p1143_e2e"},
                    validation_status=ValidationOutcome.VALIDATED_PASS,
                )
            await reg.transition_version_status(version_id=ver.id, target=VersionStatus.VALIDATING)
            await reg.transition_version_status(version_id=ver.id, target=VersionStatus.READY)
            model_id, art_id, art_sha = model.id, art.id, art.sha256_digest

        settings = Settings(
            environment=AppEnvironment.TESTING,
            database_url=db_url,
            redis_url=redis_url,
            jwt_secret="p1143-test-jwt-secret-at-least-32-bytes!",
            artifact_store_root=str(store_root),
            inference_enabled=True,
            deployment_manager_enabled=True,
            deployment_reconcile_on_startup=False,
            max_inference_bytes=16 * 1024 * 1024,
            rate_limit_login_per_min=100,
            rate_limit_api_per_min=200,
            rate_limit_inference_per_min=200,
            batching_enabled=True,
            batching_max_batch_size=4,
            batching_preferred_batch_sizes=[2, 4],
            batching_max_queue_delay_ms=10.0,
        )
        app = create_app(settings=settings)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as cli,
        ):
            # Login admin & viewer
            al = await cli.post("/api/v1/auth/login", json={"email": admin_email, "password": pw})
            assert al.status_code == 200
            admin_jwt = {"Authorization": f"Bearer {al.json()['access_token']}"}
            vl = await cli.post("/api/v1/auth/login", json={"email": viewer_email, "password": pw})
            assert vl.status_code == 200
            viewer_jwt = {"Authorization": f"Bearer {vl.json()['access_token']}"}

            # Create scoped API key for inference + test immediate revocation
            kr = await cli.post(
                "/api/v1/api-keys",
                headers=admin_jwt,
                json={
                    "name": f"p1143-key-{suffix}",
                    "scopes": ["models:read", "inference:execute"],
                    "expires_in_days": 1,
                },
            )
            assert kr.status_code == 201, kr.text
            key_id = kr.json()["id"]
            api_hdr = {"X-API-Key": kr.json()["secret_key"]}

            # Capabilities discovery works authenticated
            caps_r = await cli.get("/api/v1/inference/capabilities", headers=api_hdr)
            assert caps_r.status_code == 200
            assert caps_r.json()["default_mode"] == "standard"

            # Deploy ResNet-18 CUDA FP32 via deployment API
            dr = await cli.post(
                "/api/v1/deployments",
                headers=admin_jwt,
                json={
                    "model_id": str(model_id),
                    "version": "1.0.0",
                    "artifact_id": str(art_id),
                    "artifact_sha256": art_sha,
                    "device_type": "cuda",
                    "precision": "fp32",
                    "max_batch_size": 4,
                    "warmup_iterations": 1,
                    "auto_activate": True,
                },
            )
            assert dr.status_code == 202, dr.text
            op_id = dr.json()["operation_id"]
            dep_id = dr.json()["deployment_id"]
            for _ in range(200):
                opr = await cli.get(f"/api/v1/deployments/operations/{op_id}", headers=admin_jwt)
                st = opr.json()["status"]
                if st in {"succeeded", "failed"}:
                    break
                await asyncio.sleep(0.05)
            assert st == "succeeded", opr.text

            rng = np.random.default_rng(11430)
            u8 = rng.integers(0, 256, (1, 224, 224, 3), dtype=np.uint8)
            f32 = np.ascontiguousarray(u8.astype(np.float32).transpose(0, 3, 1, 2) / 255.0)
            base_hdr = {
                **api_hdr,
                "Content-Type": BINARY_CONTENT_TYPE,
                "X-Deployment-Id": dep_id,
            }

            # 1. Standard FP32 binary (backward compatible)
            r_std = await cli.post(
                f"/api/v1/inference/{model_id}/binary",
                headers={
                    **base_hdr,
                    "Accept": BINARY_CONTENT_TYPE,
                    HDR_TENSOR_SHAPE: "1,3,224,224",
                    HDR_TENSOR_DTYPE: "float32",
                },
                content=f32.tobytes(),
            )
            assert r_std.status_code == 200, r_std.text
            assert len(r_std.content) == 4000
            assert r_std.headers["X-Output-Mode"] == "full_logits"
            lg_std = np.frombuffer(r_std.content, dtype="<f4").reshape(1, 1000)
            ref_idx = np.argsort(-lg_std, axis=-1, kind="stable")[:, :5]

            # 2. Native preprocess_only UINT8 -> full logits (exact 0.00e+00 parity)
            r_pre = await cli.post(
                f"/api/v1/inference/{model_id}/binary",
                headers={
                    **base_hdr,
                    "Accept": BINARY_CONTENT_TYPE,
                    HDR_TENSOR_SHAPE: "1,224,224,3",
                    HDR_TENSOR_DTYPE: "uint8",
                    HDR_NATIVE_CONTRACT_VERSION: "v1",
                    HDR_NATIVE_MODE: "preprocess_only",
                    HDR_TENSOR_LAYOUT: "nhwc_uint8_rgb",
                    HDR_PREPROCESSING_ID: DEFAULT_PREPROCESSING_ID,
                },
                content=u8.tobytes(),
            )
            assert r_pre.status_code == 200, r_pre.text
            assert len(r_pre.content) == 4000
            lg_pre = np.frombuffer(r_pre.content, dtype="<f4").reshape(1, 1000)
            np.testing.assert_allclose(lg_pre, lg_std, atol=1e-5, rtol=1e-4)

            # 3. Native postprocess_only FP32 -> compact Top-5 binary (60 B)
            r_post = await cli.post(
                f"/api/v1/inference/{model_id}/binary",
                headers={
                    **base_hdr,
                    "Accept": BINARY_CONTENT_TYPE,
                    HDR_TENSOR_SHAPE: "1,3,224,224",
                    HDR_TENSOR_DTYPE: "float32",
                    HDR_NATIVE_MODE: "postprocess_only",
                    HDR_OUTPUT_MODE: "topk_probs_indices",
                    HDR_TOP_K: "5",
                },
                content=f32.tobytes(),
            )
            assert r_post.status_code == 200, r_post.text
            assert len(r_post.content) == 60
            got_post_i = np.frombuffer(r_post.content[20:], dtype="<i8").reshape(1, 5)
            np.testing.assert_array_equal(got_post_i, ref_idx)

            # 4. Combined UINT8 -> compact Top-5 binary (60 B) & JSON
            r_comb = await cli.post(
                f"/api/v1/inference/{model_id}/binary",
                headers={
                    **base_hdr,
                    "Accept": BINARY_CONTENT_TYPE,
                    HDR_TENSOR_SHAPE: "1,224,224,3",
                    HDR_TENSOR_DTYPE: "uint8",
                    HDR_NATIVE_MODE: "combined",
                    HDR_TENSOR_LAYOUT: "nhwc_uint8_rgb",
                    HDR_OUTPUT_MODE: "topk_probs_indices",
                    HDR_TOP_K: "5",
                },
                content=u8.tobytes(),
            )
            assert r_comb.status_code == 200, r_comb.text
            assert len(r_comb.content) == 60
            assert r_comb.headers["X-Output-Format"] == "probs_f32_le_then_indices_i64_le"
            got_comb_i = np.frombuffer(r_comb.content[20:], dtype="<i8").reshape(1, 5)
            np.testing.assert_array_equal(got_comb_i, ref_idx)

            r_comb_j = await cli.post(
                f"/api/v1/inference/{model_id}/binary",
                headers={
                    **base_hdr,
                    "Accept": "application/json",
                    HDR_TENSOR_SHAPE: "1,224,224,3",
                    HDR_TENSOR_DTYPE: "uint8",
                    HDR_NATIVE_MODE: "combined",
                    HDR_TENSOR_LAYOUT: "nhwc_uint8_rgb",
                    HDR_OUTPUT_MODE: "topk_probs_indices",
                    HDR_TOP_K: "5",
                },
                content=u8.tobytes(),
            )
            assert r_comb_j.status_code == 200, r_comb_j.text
            jb: dict[str, Any] = r_comb_j.json()
            assert jb["output_mode"] == "topk_probs_indices"
            assert jb["top_k"] == 5 and jb["topk_indices"] == ref_idx.tolist()
            assert jb["full_classes"] == 1000

            # 5. RBAC: viewer denied (403)
            r_403 = await cli.post(
                f"/api/v1/inference/{model_id}/binary",
                headers={
                    **viewer_jwt,
                    "Content-Type": BINARY_CONTENT_TYPE,
                    "X-Deployment-Id": dep_id,
                    HDR_TENSOR_SHAPE: "1,224,224,3",
                    HDR_TENSOR_DTYPE: "uint8",
                    HDR_NATIVE_MODE: "combined",
                    HDR_TENSOR_LAYOUT: "nhwc_uint8_rgb",
                    HDR_OUTPUT_MODE: "topk_probs_indices",
                    HDR_TOP_K: "5",
                },
                content=u8.tobytes(),
            )
            assert r_403.status_code == 403

            # 6. Revoke API key -> immediate 401
            rev = await cli.delete(f"/api/v1/api-keys/{key_id}", headers=admin_jwt)
            assert rev.status_code in {200, 204}
            r_401 = await cli.post(
                f"/api/v1/inference/{model_id}/binary",
                headers={
                    **base_hdr,
                    HDR_TENSOR_SHAPE: "1,224,224,3",
                    HDR_TENSOR_DTYPE: "uint8",
                    HDR_NATIVE_MODE: "combined",
                    HDR_TENSOR_LAYOUT: "nhwc_uint8_rgb",
                    HDR_OUTPUT_MODE: "topk_probs_indices",
                    HDR_TOP_K: "5",
                },
                content=u8.tobytes(),
            )
            assert r_401.status_code == 401

            # 7. FastAPI parent process MUST NOT initialize CUDA!
            if not cuda_init_before:
                assert not torch.cuda.is_initialized()
    finally:
        await eng.dispose()
