"""Authenticated HTTP inference endpoint backed by RuntimeManager.async_infer()."""

from __future__ import annotations

import math
import struct
from typing import Annotated
from uuid import UUID, uuid4

from engine.contracts.configuration import PrecisionKind, TensorDType
from engine.runtime.exceptions import EngineError, EngineErrorCode
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status

from backend.api.dependencies import (
    enforce_rate_limit,
    get_app_settings,
    get_inference_gateway,
    get_registry_service,
    raise_for_registry_error,
    require_permission,
)
from backend.api.v1_schemas import (
    InferenceHttpRequest,
    InferenceHttpResponse,
    InferenceTimingResponse,
)
from backend.auth.permissions import AuthenticatedPrincipal, Permission
from backend.core.config import Settings
from backend.core.logging import get_request_id
from backend.registry.exceptions import RegistryError
from backend.registry.service import ModelRegistryService
from backend.services.inference import InferenceGatewayService

router = APIRouter(prefix="/inference", tags=["inference"])

_ENGINE_ERROR_HTTP_MAP: dict[EngineErrorCode, int] = {
    EngineErrorCode.MODEL_NOT_FOUND: status.HTTP_404_NOT_FOUND,
    EngineErrorCode.MODEL_NOT_READY: status.HTTP_503_SERVICE_UNAVAILABLE,
    EngineErrorCode.INVALID_INPUT: status.HTTP_400_BAD_REQUEST,
    EngineErrorCode.INVALID_SHAPE: status.HTTP_422_UNPROCESSABLE_CONTENT,
    EngineErrorCode.UNSUPPORTED_DTYPE: status.HTTP_422_UNPROCESSABLE_CONTENT,
    EngineErrorCode.UNSUPPORTED_PRECISION: status.HTTP_400_BAD_REQUEST,
    EngineErrorCode.PRECISION_NOT_VALIDATED: status.HTTP_409_CONFLICT,
    EngineErrorCode.QUEUE_FULL: status.HTTP_429_TOO_MANY_REQUESTS,
    EngineErrorCode.REQUEST_TIMEOUT: status.HTTP_504_GATEWAY_TIMEOUT,
    EngineErrorCode.WORKER_UNAVAILABLE: status.HTTP_503_SERVICE_UNAVAILABLE,
    EngineErrorCode.OUT_OF_MEMORY: status.HTTP_503_SERVICE_UNAVAILABLE,
    EngineErrorCode.DUPLICATE_REQUEST_ID: status.HTTP_409_CONFLICT,
    EngineErrorCode.BACKEND_ERROR: status.HTTP_500_INTERNAL_SERVER_ERROR,
}


@router.post(
    "/{model_id}",
    response_model=InferenceHttpResponse,
    summary="Execute inference on a loaded registered model version",
)
async def run_inference(
    model_id: UUID,
    payload: InferenceHttpRequest,
    request: Request,
    response: Response,
    principal: Annotated[
        AuthenticatedPrincipal, Depends(require_permission(Permission.INFERENCE_EXECUTE))
    ],
    registry: Annotated[ModelRegistryService, Depends(get_registry_service)],
    gateway: Annotated[InferenceGatewayService, Depends(get_inference_gateway)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> InferenceHttpResponse:
    await enforce_rate_limit(request, response, "inference", principal.actor_label)

    try:
        model = await registry.get_model_by_id(model_id)
    except RegistryError as exc:
        raise_for_registry_error(exc)

    if not principal.can_read_model(model):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied.")

    # Pre-validate element count and byte size before packing tensors.
    shape_tuple = tuple(int(d) for d in payload.shape)
    if any(d <= 0 for d in shape_tuple):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="All input shape dimensions must be positive integers.",
        )
    elem_count = math.prod(shape_tuple)
    if elem_count != len(payload.data):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"Input data length ({len(payload.data)}) does not match "
                f"shape product ({elem_count})."
            ),
        )
    dtype = TensorDType(payload.dtype)
    byte_size = elem_count * dtype.itemsize
    if byte_size > settings.max_inference_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="Inference tensor payload exceeds maximum allowed size.",
        )

    try:
        raw_bytes = struct.pack(f"<{elem_count}{dtype.struct_format}", *payload.data)
    except (OverflowError, struct.error) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Input tensor values cannot be encoded into requested dtype.",
        ) from exc

    req_id = payload.request_id or get_request_id() or str(uuid4())
    precision = PrecisionKind(payload.precision) if payload.precision is not None else None
    timeout_s = (payload.timeout_ms / 1000.0) if payload.timeout_ms is not None else None

    try:
        infer_resp, prov = await gateway.execute_inference(
            normalized_name=model.normalized_name,
            version=payload.version,
            request_id=req_id,
            tensor_name=payload.tensor_name,
            shape=shape_tuple,
            dtype=dtype,
            raw_bytes=raw_bytes,
            precision=precision,
            timeout_s=timeout_s,
        )
    except EngineError as exc:
        http_status = _ENGINE_ERROR_HTTP_MAP.get(exc.code, status.HTTP_500_INTERNAL_SERVER_ERROR)
        safe_msg = (
            "Inference execution failed."
            if exc.code is EngineErrorCode.BACKEND_ERROR
            else exc.message
        )
        raise HTTPException(status_code=http_status, detail=safe_msg) from exc

    out_vals = list(
        struct.unpack(
            f"<{infer_resp.output.element_count}{infer_resp.output.dtype.struct_format}",
            infer_resp.output.data,
        )
    )
    t = infer_resp.timing
    return InferenceHttpResponse(
        request_id=infer_resp.request_id,
        model_id=str(model.id),
        version=infer_resp.model.version,
        artifact_sha256=prov.artifact_sha256 if prov is not None else None,
        device=infer_resp.device,
        precision=infer_resp.precision.value,
        output_shape=list(infer_resp.output.shape),
        output_dtype=infer_resp.output.dtype.value,
        output_data=out_vals,
        timing=InferenceTimingResponse(
            queue_wait_ms=t.queue_wait_ms,
            h2d_transfer_ms=t.h2d_transfer_ms,
            model_exec_ms=t.model_exec_ms,
            d2h_transfer_ms=t.d2h_transfer_ms,
            worker_total_ms=t.worker_total_ms,
            runtime_total_ms=t.total_ms,
        ),
    )
