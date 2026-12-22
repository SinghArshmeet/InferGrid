"""Inference gateway service coordinating RuntimeManager and artifact provenance."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from engine.contracts.configuration import ModelIdentity, PrecisionKind, TensorDType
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


class InferenceGatewayService:
    """Async façade around a single process-owned ``RuntimeManager`` instance."""

    def __init__(self, runtime: RuntimeManager | None = None) -> None:
        self._runtime = runtime
        self._provenance: dict[str, LoadedModelProvenance] = {}

    @property
    def runtime(self) -> RuntimeManager | None:
        return self._runtime

    def register_loaded_provenance(self, prov: LoadedModelProvenance) -> None:
        key = f"{prov.normalized_name}:{prov.version}"
        self._provenance[key] = prov

    def clear_provenance(self) -> None:
        self._provenance.clear()

    def get_provenance(self, normalized_name: str, version: str) -> LoadedModelProvenance | None:
        return self._provenance.get(f"{normalized_name}:{version}")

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
    ) -> tuple[InferenceResponse, LoadedModelProvenance | None]:
        """Submit validated request asynchronously via ``RuntimeManager.async_infer``."""
        if self._runtime is None:
            raise EngineError(
                EngineErrorCode.WORKER_UNAVAILABLE,
                "Inference runtime is not enabled or initialized.",
                retryable=True,
            )
        identity = ModelIdentity(model_id=normalized_name, version=version)
        payload = TensorPayload(name=tensor_name, shape=shape, dtype=dtype, data=raw_bytes)
        req = InferenceRequest(
            request_id=request_id,
            model=identity,
            tensor=payload,
            precision=precision,
        )
        response = await self._runtime.async_infer(req, timeout_s=timeout_s)
        return response, self.get_provenance(normalized_name, version)
