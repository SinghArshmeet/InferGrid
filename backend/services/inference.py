"""Inference gateway service coordinating RuntimeManager and artifact provenance."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from uuid import UUID

from engine.contracts.configuration import ModelIdentity, PrecisionKind, TensorDType
from engine.contracts.native_exec import NativeExecutionConfig
from engine.contracts.requests import InferenceRequest, TensorPayload
from engine.contracts.responses import InferenceResponse
from engine.runtime.exceptions import EngineError, EngineErrorCode
from engine.runtime.manager import RuntimeManager
from engine.runtime.precision import ArtifactBatchValidationSnapshot


@dataclass(frozen=True)
class LoadedModelProvenance:
    """Immutable provenance recorded when a registered version is loaded into runtime."""

    model_id: UUID
    normalized_name: str
    version_id: UUID
    version: str
    artifact_id: UUID
    artifact_sha256: str
    device: str
    precision: str
    validation_snapshot: ArtifactBatchValidationSnapshot | None = None
    deployment_id: UUID | None = None
    instance_id: str | None = None
    backend: str = "pytorch"
    device_hardware_identity: str | None = None

    @property
    def runtime_key(self) -> str:
        if self.instance_id is not None:
            return f"{self.normalized_name}:{self.version}#{self.instance_id}"
        return f"{self.normalized_name}:{self.version}"


class InferenceGatewayService:
    """Async façade around a single process-owned ``RuntimeManager`` instance."""

    def __init__(self, runtime: RuntimeManager | None = None) -> None:
        self._runtime = runtime
        self._provenance: dict[str, LoadedModelProvenance] = {}

    @property
    def runtime(self) -> RuntimeManager | None:
        return self._runtime

    def register_loaded_provenance(self, prov: LoadedModelProvenance) -> None:
        self._provenance[prov.runtime_key] = prov

    def remove_provenance(
        self,
        normalized_name: str,
        version: str,
        *,
        instance_id: str | None = None,
    ) -> LoadedModelProvenance | None:
        key = (
            f"{normalized_name}:{version}#{instance_id}"
            if instance_id is not None
            else f"{normalized_name}:{version}"
        )
        return self._provenance.pop(key, None)

    def clear_provenance(self) -> None:
        self._provenance.clear()

    def get_provenance(
        self,
        normalized_name: str,
        version: str,
        *,
        instance_id: str | None = None,
    ) -> LoadedModelProvenance | None:
        key = (
            f"{normalized_name}:{version}#{instance_id}"
            if instance_id is not None
            else f"{normalized_name}:{version}"
        )
        return self._provenance.get(key)

    def update_validation_snapshot(
        self,
        normalized_name: str,
        version: str,
        snapshot: ArtifactBatchValidationSnapshot,
        *,
        instance_id: str | None = None,
    ) -> None:
        from dataclasses import replace

        prov = self.get_provenance(normalized_name, version, instance_id=instance_id)
        if prov is not None and prov.validation_snapshot == snapshot:
            return
        if prov is not None:
            self._provenance[prov.runtime_key] = replace(prov, validation_snapshot=snapshot)
        update_fn = getattr(self._runtime, "update_validation_snapshot", None)
        if callable(update_fn):
            update_fn(
                ModelIdentity(
                    model_id=normalized_name,
                    version=version,
                    instance_id=instance_id,
                ),
                snapshot,
            )

    async def execute_inference(
        self,
        *,
        normalized_name: str,
        version: str,
        request_id: str,
        tensor_name: str,
        shape: tuple[int, ...],
        dtype: TensorDType,
        raw_bytes: bytes,
        precision: PrecisionKind | None = None,
        timeout_s: float | None = None,
        instance_id: str | None = None,
        on_execution_complete: Callable[[], None] | None = None,
        native_exec: NativeExecutionConfig | None = None,
    ) -> tuple[InferenceResponse, LoadedModelProvenance | None]:
        """Submit validated request asynchronously via ``RuntimeManager.async_infer``."""
        if self._runtime is None:
            raise EngineError(
                EngineErrorCode.WORKER_UNAVAILABLE,
                "Inference runtime is not enabled or initialized.",
                retryable=True,
            )
        identity = ModelIdentity(
            model_id=normalized_name,
            version=version,
            instance_id=instance_id,
        )
        payload = TensorPayload(name=tensor_name, shape=shape, dtype=dtype, data=raw_bytes)
        req = InferenceRequest(
            request_id=request_id,
            model=identity,
            tensor=payload,
            precision=precision,
            native_exec=native_exec,
        )
        response = await self._runtime.async_infer(
            req,
            timeout_s=timeout_s,
            on_execution_complete=on_execution_complete,
        )
        return response, self.get_provenance(normalized_name, version, instance_id=instance_id)
