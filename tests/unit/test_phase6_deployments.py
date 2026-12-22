"""Deterministic unit tests for Phase 6 deployment contracts, lifecycle, admission & routing."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from backend.core.config import Settings, StartupModelConfig
from backend.deployments.admission import (
    ResourceAdmissionController,
    estimate_required_memory_mib,
)
from backend.deployments.contracts import (
    DeploymentConfig,
    DeploymentRecord,
    DeploymentState,
    OperationType,
    compute_request_fingerprint,
)
from backend.deployments.exceptions import DeploymentError, DeploymentErrorCode
from backend.deployments.health import build_deployment_health
from backend.deployments.lifecycle import ALLOWED_DEPLOYMENT_TRANSITIONS, validate_transition
from backend.deployments.routing import DeploymentRouter
from backend.registry.contracts import (
    ArtifactFormat,
    ArtifactRecord,
    ValidationEvidenceRecord,
    ValidationOutcome,
)
from backend.registry.provenance import match_validation_evidence
from backend.services.registry_adapter import build_artifact_validation_snapshot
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
from engine.contracts.metadata import HardwareCapabilities, ModelLifecycleState
from engine.contracts.responses import MemoryUsage
from engine.runtime.precision import ArtifactBatchValidationSnapshot
from engine.workers.protocol import (
    hardware_capabilities_from_dict,
    hardware_capabilities_to_dict,
    memory_usage_from_dict,
    memory_usage_to_dict,
    model_identity_from_dict,
    model_identity_to_dict,
    model_spec_from_dict,
    model_spec_to_dict,
)
from pydantic import ValidationError


def test_model_identity_backward_compat_and_instance_isolation() -> None:
    legacy = ModelIdentity(model_id="resnet18", version="1.0.0")
    assert legacy.key == "resnet18:1.0.0"
    assert model_identity_from_dict(model_identity_to_dict(legacy)) == legacy

    dep_a = ModelIdentity(model_id="resnet18", version="1.0.0", instance_id="dep-a")
    dep_b = ModelIdentity(model_id="resnet18", version="1.0.0", instance_id="dep-b")
    assert dep_a.key == "resnet18:1.0.0#dep-a"
    assert dep_b.key == "resnet18:1.0.0#dep-b"
    assert dep_a.key != dep_b.key
    assert model_identity_from_dict(model_identity_to_dict(dep_a)) == dep_a

    with pytest.raises(ValueError, match="instance_id"):
        ModelIdentity(model_id="resnet18", version="1.0.0", instance_id="bad id")


def test_ipc_roundtrip_extended_contracts() -> None:
    mem = MemoryUsage(
        cpu_rss_mib=120.5,
        gpu_allocated_mib=48.0,
        gpu_reserved_mib=64.0,
        gpu_total_mib=8188.0,
        gpu_free_mib=7000.0,
        cpu_available_mib=8000.0,
    )
    assert memory_usage_from_dict(memory_usage_to_dict(mem)) == mem

    caps = HardwareCapabilities(
        backend_version="2.15.0+cu132",
        cuda_available=True,
        device_index=0,
        device_hardware_identity="NVIDIA GeForce RTX 4060 Laptop GPU",
        gpu_total_mib=8188.0,
        gpu_free_mib=6500.0,
        gpu_allocated_mib=0.0,
        gpu_reserved_mib=0.0,
        cpu_total_mib=11805.0,
        cpu_available_mib=9500.0,
    )
    assert hardware_capabilities_from_dict(hardware_capabilities_to_dict(caps)) == caps

    snap = ArtifactBatchValidationSnapshot(
        model_id="tiny_conv",
        model_version="1.0.0",
        artifact_id=str(uuid4()),
        artifact_sha256="a" * 64,
        backend="pytorch",
        backend_version="2.15.0",
        device_type="cuda",
        device_hardware_identity="RTX 4060",
        precision="fp32",
        input_signature="(1,3,8,8):float32",
        policy_version="combined_v1",
        passed_batch_sizes=frozenset({1, 4}),
        failed_batch_sizes=frozenset({2}),
    )
    spec = ModelSpec(
        identity=ModelIdentity(model_id="tiny_conv", version="1.0.0", instance_id="dep-1"),
        architecture="tiny_conv",
        input_spec=TensorSpec("input", (-1, 3, 8, 8), TensorDType.FLOAT32),
        output_spec=TensorSpec("logits", (-1, 4), TensorDType.FLOAT32),
        backend_config=BackendConfig(
            backend=BackendType.PYTORCH,
            device=DeviceKind.CUDA,
            precision=PrecisionPolicy(requested=PrecisionKind.FP32),
            artifact_sha256="a" * 64,
            artifact_path="/tmp/model.pt",
        ),
        validation_snapshot=snap,
    )
    rt = model_spec_from_dict(model_spec_to_dict(spec))
    assert rt.identity == spec.identity
    assert rt.validation_snapshot == snap


def test_deployment_state_machine_valid_and_invalid_transitions() -> None:
    validate_transition(DeploymentState.PENDING, DeploymentState.VALIDATING)
    validate_transition(DeploymentState.VALIDATING, DeploymentState.LOADING)
    validate_transition(DeploymentState.LOADING, DeploymentState.WARMING)
    validate_transition(DeploymentState.WARMING, DeploymentState.READY)
    validate_transition(DeploymentState.READY, DeploymentState.ACTIVE)
    validate_transition(DeploymentState.ACTIVE, DeploymentState.DRAINING)
    validate_transition(DeploymentState.DRAINING, DeploymentState.STOPPED)
    validate_transition(DeploymentState.ACTIVE, DeploymentState.ACTIVE)  # idempotent self

    # Never allow jumping straight from PENDING or STOPPED to ACTIVE
    for illegal_src in (
        DeploymentState.PENDING,
        DeploymentState.VALIDATING,
        DeploymentState.LOADING,
        DeploymentState.WARMING,
        DeploymentState.STOPPED,
        DeploymentState.FAILED,
    ):
        with pytest.raises(DeploymentError) as exc_info:
            validate_transition(illegal_src, DeploymentState.ACTIVE)
        assert exc_info.value.code is DeploymentErrorCode.INVALID_STATE_TRANSITION

    assert set(DeploymentState) == set(ALLOWED_DEPLOYMENT_TRANSITIONS.keys())


def test_cuda_hardware_identity_required_and_exact_match() -> None:
    art_id = uuid4()
    ver_id = uuid4()
    digest = "b" * 64
    artifact = ArtifactRecord(
        id=art_id,
        model_version_id=ver_id,
        artifact_format=ArtifactFormat.PYTORCH_STATE_DICT,
        storage_backend="local",
        storage_key="k",
        sha256_digest=digest,
        size_bytes=1024,
        source_artifact_id=None,
        metadata={},
        created_at=datetime.now(tz=UTC),
    )
    ev = ValidationEvidenceRecord(
        id=uuid4(),
        artifact_id=art_id,
        artifact_digest=digest,
        backend="pytorch",
        backend_version="2.15.0+cu132",
        device_type="cuda",
        device_hardware_identity="NVIDIA GeForce RTX 4060 Laptop GPU",
        precision="fp32",
        batch_size=1,
        input_signature="(1,3,8,8):float32",
        validation_policy_version="combined_v1",
        numerical_metrics={},
        validation_status=ValidationOutcome.VALIDATED_PASS,
        created_at=datetime.now(tz=UTC),
    )

    # Omitted hardware identity must NOT match when require_hardware_identity=True
    assert (
        match_validation_evidence(
            [ev],
            artifact=artifact,
            backend="pytorch",
            backend_version="2.15.0+cu132",
            device_type="cuda",
            precision="fp32",
            batch_size=1,
            input_signature="(1,3,8,8):float32",
            device_hardware_identity=None,
            require_hardware_identity=True,
        )
        is None
    )
    # Foreign GPU must NOT match
    assert (
        match_validation_evidence(
            [ev],
            artifact=artifact,
            backend="pytorch",
            backend_version="2.15.0+cu132",
            device_type="cuda",
            precision="fp32",
            batch_size=1,
            input_signature="(1,3,8,8):float32",
            device_hardware_identity="NVIDIA A100",
            require_hardware_identity=True,
        )
        is None
    )
    # Exact match succeeds
    assert (
        match_validation_evidence(
            [ev],
            artifact=artifact,
            backend="pytorch",
            backend_version="2.15.0+cu132",
            device_type="cuda",
            precision="fp32",
            batch_size=1,
            input_signature="(1,3,8,8):float32",
            device_hardware_identity="NVIDIA GeForce RTX 4060 Laptop GPU",
            require_hardware_identity=True,
        )
        is ev
    )

    from backend.registry.contracts import ModelRecord, ModelVersionRecord, VersionStatus

    model = ModelRecord(
        id=uuid4(),
        name="tiny",
        normalized_name="tiny",
        description="",
        task_type="classification",
        architecture="tiny_conv",
        created_at=datetime.now(tz=UTC),
        updated_at=datetime.now(tz=UTC),
        archived_at=None,
    )
    ver = ModelVersionRecord(
        id=ver_id,
        model_id=model.id,
        version="1.0.0",
        version_major=1,
        version_minor=0,
        version_patch=0,
        framework="pytorch",
        input_schema={"shape": [1, 3, 8, 8], "dtype": "float32"},
        output_schema={"shape": [1, 4], "dtype": "float32"},
        model_metadata={},
        status=VersionStatus.READY,
        created_at=datetime.now(tz=UTC),
        archived_at=None,
    )
    empty_snap = build_artifact_validation_snapshot(
        [ev],
        model=model,
        version=ver,
        artifact=artifact,
        backend="pytorch",
        backend_version="2.15.0+cu132",
        device_type="cuda",
        device_hardware_identity=None,
        precision="fp32",
        input_signature="(1,3,8,8):float32",
        require_hardware_identity=True,
    )
    assert empty_snap.passed_batch_sizes == frozenset()


def test_resource_estimation_conservative_and_not_file_size_only() -> None:
    tiny_file = 1024  # 1 KiB
    est = estimate_required_memory_mib(
        architecture="resnet18",
        device_type="cuda",
        precision="fp32",
        artifact_size_bytes=tiny_file,
        max_batch_size=1,
    )
    assert est >= 512.0  # architecture baseline dominates tiny file size
    est_bs8 = estimate_required_memory_mib(
        architecture="resnet18",
        device_type="cuda",
        precision="fp32",
        artifact_size_bytes=tiny_file,
        max_batch_size=8,
    )
    assert est_bs8 > est

    with pytest.raises(DeploymentError) as exc_info:
        estimate_required_memory_mib(
            architecture="tiny_conv",
            device_type="cuda",
            precision="fp32",
            artifact_size_bytes=100,
            override_mib=-1.0,
        )
    assert exc_info.value.code is DeploymentErrorCode.INVALID_CONFIGURATION


async def test_concurrent_resource_admission_prevents_oversubscription() -> None:
    ctrl = ResourceAdmissionController(gpu_headroom_mib=512.0)
    caps = HardwareCapabilities(
        backend_version="2.15.0+cu132",
        cuda_available=True,
        device_hardware_identity="RTX 4060",
        gpu_total_mib=8188.0,
        gpu_free_mib=1500.0,  # Fits ONE 600 MiB model (+512 headroom = 1112), NOT two (1712)!
    )

    results = await asyncio.gather(
        ctrl.admit_and_reserve(
            device_type="cuda",
            capabilities=caps,
            estimated_required_mib=600.0,
        ),
        ctrl.admit_and_reserve(
            device_type="cuda",
            capabilities=caps,
            estimated_required_mib=600.0,
        ),
        return_exceptions=True,
    )
    admitted = [r for r in results if not isinstance(r, BaseException)]
    rejected = [r for r in results if isinstance(r, DeploymentError)]
    assert len(admitted) == 1
    assert len(rejected) == 1
    assert rejected[0].code is DeploymentErrorCode.INSUFFICIENT_RESOURCES

    await ctrl.release(admitted[0].reservation_id)
    assert ctrl.reserved_gpu_mib == 0.0

    # CUDA unavailable & missing telemetry errors
    no_cuda = HardwareCapabilities(backend_version="2.15.0", cuda_available=False)
    with pytest.raises(DeploymentError) as exc_dev:
        await ctrl.admit_and_reserve(
            device_type="cuda", capabilities=no_cuda, estimated_required_mib=100.0
        )
    assert exc_dev.value.code is DeploymentErrorCode.DEVICE_UNAVAILABLE

    no_tel = HardwareCapabilities(
        backend_version="2.15.0",
        cuda_available=True,
        device_hardware_identity="RTX 4060",
        gpu_free_mib=None,
    )
    with pytest.raises(DeploymentError) as exc_tel:
        await ctrl.admit_and_reserve(
            device_type="cuda",
            capabilities=no_tel,
            estimated_required_mib=100.0,
            require_telemetry=True,
        )
    assert exc_tel.value.code is DeploymentErrorCode.TELEMETRY_UNAVAILABLE


async def test_router_atomic_swap_drain_and_timeout() -> None:
    router = DeploymentRouter()
    model_id = uuid4()
    dep1 = uuid4()
    dep2 = uuid4()

    await router.register_ready(
        deployment_id=dep1,
        model_id=model_id,
        version="1.0.0",
        runtime_instance_id="inst-1",
    )
    await router.swap_active_route(
        model_id=model_id,
        new_deployment_id=dep1,
        activation_generation=1,
    )
    # Admit one in-flight request on dep1
    assert await router.acquire_slot(dep1) == "inst-1"

    # Register dep2 and atomically swap -> dep1 enters draining, dep2 becomes active
    await router.register_ready(
        deployment_id=dep2,
        model_id=model_id,
        version="2.0.0",
        runtime_instance_id="inst-2",
    )
    old_id = await router.swap_active_route(
        model_id=model_id,
        new_deployment_id=dep2,
        activation_generation=2,
    )
    assert old_id == dep1
    assert await router.get_active_deployment_id(model_id) == dep2

    # New admissions to draining dep1 must be rejected
    with pytest.raises(DeploymentError) as exc_drain:
        await router.acquire_slot(dep1)
    assert exc_drain.value.code is DeploymentErrorCode.DEPLOYMENT_DRAINING

    # Drain times out while dep1 still has an active request
    assert await router.wait_for_drain(dep1, timeout_s=0.05) is False

    # Releasing dep1's slot wakes drain waiter immediately
    drain_task = asyncio.create_task(router.wait_for_drain(dep1, timeout_s=2.0))
    await asyncio.sleep(0.02)
    await router.release_slot(dep1, succeeded=True)
    assert await drain_task is True

    reg, acc, drn, in_flt, last_ok, gen = await router.get_slot_stats(dep1)
    assert (reg, acc, drn, in_flt, gen) == (True, False, True, 0, 1)
    assert last_ok is not None


async def test_health_snapshot_is_lightweight_and_no_inference() -> None:
    router = DeploymentRouter()
    dep_id = uuid4()
    model_id = uuid4()
    now = datetime.now(tz=UTC)
    dep = DeploymentRecord(
        id=dep_id,
        model_id=model_id,
        model_version_id=uuid4(),
        artifact_id=uuid4(),
        artifact_sha256="c" * 64,
        backend="pytorch",
        backend_version="2.15.0",
        device_type="cpu",
        device_identity="cpu",
        precision="fp32",
        validated_batch_sizes=(1,),
        validation_policy_version="combined_v1",
        max_batch_size=1,
        deployment_config=DeploymentConfig().to_dict(),
        runtime_instance_key=f"tiny_conv:1.0.0#{dep_id}",
        desired_state=DeploymentState.ACTIVE,
        observed_state=DeploymentState.ACTIVE,
        generation=2,
        created_by_user_id=None,
        created_by_actor="admin",
        previous_deployment_id=None,
        created_at=now,
        updated_at=now,
        activated_at=now,
        last_health_check_at=None,
        failure_code=None,
        failure_reason=None,
        retry_count=0,
    )

    class _FakeStatus:
        state = ModelLifecycleState.READY
        memory = MemoryUsage(cpu_rss_mib=42.0)

    class _FakeRuntimeHealth:
        worker_alive = True
        memory = MemoryUsage(cpu_rss_mib=42.0)

    class _FakeRuntime:
        def health_check(self, timeout_s: float = 2.0) -> _FakeRuntimeHealth:
            return _FakeRuntimeHealth()

        def loaded_keys(self) -> list[str]:
            return [dep.runtime_instance_key]

        def get_model_status(self, identity: ModelIdentity, timeout_s: float = 2.0) -> _FakeStatus:
            return _FakeStatus()

    await router.register_ready(
        deployment_id=dep_id,
        model_id=model_id,
        version="1.0.0",
        runtime_instance_id=str(dep_id),
        activation_generation=2,
    )
    snap = await build_deployment_health(
        deployment=dep,
        router=router,
        runtime=_FakeRuntime(),  # type: ignore[arg-type]
        is_routed_active=True,
    )
    assert snap.worker_available is True
    assert snap.model_ready is True
    assert snap.is_routed_active is True
    assert snap.activation_generation == 2


def test_config_deployment_manager_mutually_exclusive_with_startup_models() -> None:
    with pytest.raises(ValidationError, match="mutually exclusive"):
        Settings(
            deployment_manager_enabled=True,
            startup_models=[StartupModelConfig(model_name="tiny", version="1.0.0")],
        )

    fp1 = compute_request_fingerprint(OperationType.DEPLOY, {"a": 1, "b": 2})
    fp2 = compute_request_fingerprint(OperationType.DEPLOY, {"b": 2, "a": 1})
    fp3 = compute_request_fingerprint(OperationType.DEPLOY, {"a": 1, "b": 3})
    assert fp1 == fp2
    assert fp1 != fp3


async def test_cpu_admission_and_fallback_estimation_and_router_cleanup() -> None:
    # Fallback estimation for unknown architectures on CPU & CUDA
    est_cuda = estimate_required_memory_mib(
        architecture="custom_vit",
        device_type="cuda",
        precision="fp16",
        artifact_size_bytes=50 * 1024 * 1024,
    )
    est_cpu = estimate_required_memory_mib(
        architecture="custom_vit",
        device_type="cpu",
        precision="fp32",
        artifact_size_bytes=10 * 1024 * 1024,
    )
    assert est_cuda > 256.0
    assert est_cpu > 128.0
    assert (
        estimate_required_memory_mib(
            architecture="tiny_conv",
            device_type="cuda",
            precision="fp32",
            artifact_size_bytes=1024,
            override_mib=128.0,
        )
        == 128.0
    )

    ctrl = ResourceAdmissionController(cpu_headroom_mib=256.0)
    cpu_caps = HardwareCapabilities(
        backend_version="2.15.0",
        cuda_available=False,
        cpu_available_mib=1024.0,
    )
    res = await ctrl.admit_and_reserve(
        device_type="cpu",
        capabilities=cpu_caps,
        estimated_required_mib=512.0,
    )
    assert res.admitted is True
    assert ctrl.reserved_cpu_mib == 512.0

    with pytest.raises(DeploymentError) as exc_cpu_oom:
        await ctrl.admit_and_reserve(
            device_type="cpu",
            capabilities=cpu_caps,
            estimated_required_mib=512.0,
        )
    assert exc_cpu_oom.value.code is DeploymentErrorCode.INSUFFICIENT_RESOURCES

    await ctrl.release(res.reservation_id)
    await ctrl.release(None)
    assert ctrl.reserved_cpu_mib == 0.0

    # Unsupported device & missing CPU telemetry
    with pytest.raises(DeploymentError) as exc_dev:
        await ctrl.admit_and_reserve(
            device_type="tpu", capabilities=cpu_caps, estimated_required_mib=10.0
        )
    assert exc_dev.value.code is DeploymentErrorCode.DEVICE_UNAVAILABLE

    no_cpu_tel = HardwareCapabilities(backend_version="2.15.0", cuda_available=False)
    with pytest.raises(DeploymentError) as exc_tel:
        await ctrl.admit_and_reserve(
            device_type="cpu",
            capabilities=no_cpu_tel,
            estimated_required_mib=10.0,
            require_telemetry=True,
        )
    assert exc_tel.value.code is DeploymentErrorCode.TELEMETRY_UNAVAILABLE

    # Router cleanup & edge branches
    router = DeploymentRouter()
    mid = uuid4()
    did = uuid4()
    assert await router.get_slot_stats(did) == (False, False, False, 0, None, 0)
    assert await router.begin_drain(did) == 0
    assert await router.wait_for_drain(did, timeout_s=0.1) is True
    with pytest.raises(DeploymentError) as exc_miss:
        await router.acquire_slot(did)
    assert exc_miss.value.code is DeploymentErrorCode.DEPLOYMENT_NOT_ACTIVE
    with pytest.raises(DeploymentError):
        await router.swap_active_route(model_id=mid, new_deployment_id=did, activation_generation=1)

    await router.register_ready(
        deployment_id=did,
        model_id=mid,
        version="1.0.0",
        runtime_instance_id="i1",
        accepting=False,
    )
    with pytest.raises(DeploymentError) as exc_na:
        await router.acquire_slot(did)
    assert exc_na.value.code is DeploymentErrorCode.DEPLOYMENT_NOT_ACTIVE

    await router.swap_active_route(model_id=mid, new_deployment_id=did, activation_generation=1)
    await router.clear_active_route(mid, deployment_id=uuid4())  # non-matching no-op
    assert await router.get_active_deployment_id(mid) == did
    await router.begin_drain(did)
    assert await router.get_active_deployment_id(mid) is None
    await router.unregister(did)
    await router.clear()

    cfg = DeploymentConfig(warmup_iterations=3, drain_timeout_s=15.0, estimated_vram_mib=256.0)
    assert DeploymentConfig.from_dict(cfg.to_dict()) == cfg
