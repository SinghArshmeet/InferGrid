"""Shared owner-aware native CUDA pre/postprocessing helper for multi-backend workers.

Centralizes lazy workspace allocation, stream synchronization, generation-bound
transfers, fail-closed non-finite validation, and explicit native VRAM accounting
for PyTorch, ONNX Runtime CUDA (DLPack I/O binding), and TensorRT 11.5.

Never exposes raw integer device pointers in public APIs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from engine.contracts.configuration import TensorDType
from engine.contracts.native_exec import CompactTopKOutput, NativeExecutionConfig
from engine.contracts.requests import TensorPayload
from engine.runtime.exceptions import EngineError, EngineErrorCode
from engine.telemetry.timing import elapsed_ms, now_ns


@dataclass(frozen=True)
class NativeMemoryBreakdown:
    """Explicit separation of PyTorch tensor buffers vs native cudaMalloc allocations."""

    pytorch_in_buf_bytes: int = 0
    pytorch_out_buf_bytes: int = 0
    native_pre_cuda_bytes: int = 0
    native_post_cuda_bytes: int = 0
    pinned_host_bytes: int = 0

    @property
    def total_native_cuda_bytes(self) -> int:
        return self.native_pre_cuda_bytes + self.native_post_cuda_bytes

    @property
    def total_gpu_bytes(self) -> int:
        return (
            self.pytorch_in_buf_bytes
            + self.pytorch_out_buf_bytes
            + self.native_pre_cuda_bytes
            + self.native_post_cuda_bytes
        )


class NativeWorkspaceHolder:
    """Model-owned reusable native CUDA pre/postprocessing workspaces."""

    def __init__(self) -> None:
        self._pre_ws: Any = None
        self._pre_cap: int = 0
        self._in_buf: Any = None
        self._in_shape: tuple[int, ...] | None = None
        self._out_buf: Any = None
        self._out_shape: tuple[int, ...] | None = None
        self._post_ws: Any = None
        self._post_cap: tuple[int, int, int] | None = None

    def memory_breakdown(self) -> NativeMemoryBreakdown:
        pt_in = (
            int(self._in_buf.numel() * self._in_buf.element_size())
            if self._in_buf is not None
            else 0
        )
        pt_out = (
            int(self._out_buf.numel() * self._out_buf.element_size())
            if self._out_buf is not None
            else 0
        )
        pre_u8 = self._pre_cap if self._pre_ws is not None else 0
        pre_fp32 = self._pre_cap * 4 if self._pre_ws is not None else 0
        post_b = 0
        if self._post_ws is not None and self._post_cap is not None:
            mb, mc, mk = self._post_cap
            post_b = (2 * mb * mc * 4) + (mb * mk * 12)
        return NativeMemoryBreakdown(
            pytorch_in_buf_bytes=pt_in,
            pytorch_out_buf_bytes=pt_out,
            native_pre_cuda_bytes=pre_u8 + pre_fp32,
            native_post_cuda_bytes=post_b,
            pinned_host_bytes=pre_u8,
        )

    def ensure_pre_workspace(
        self,
        *,
        batch: int,
        height: int,
        width: int,
        max_batch_size: int,
        dev_idx: int,
        allocate_in_buf: bool = True,
    ) -> tuple[Any, Any | None, bool]:
        """Lazily allocate/grow PreprocessWorkspace and optional PyTorch D2D input tensor."""
        from engine.native.preprocess import PreprocessWorkspace

        needed_elems = batch * height * width * 3
        reused = True
        if self._pre_ws is None or needed_elems > self._pre_cap:
            cap = max(needed_elems, max_batch_size * height * width * 3)
            self._pre_ws = PreprocessWorkspace(cap, device_index=dev_idx, allocate_pinned_host=True)
            self._pre_cap = cap
            reused = False

        in_view: Any | None = None
        if allocate_in_buf:
            import torch

            target_shape = (batch, 3, height, width)
            if (
                self._in_buf is None
                or self._in_shape is None
                or self._in_shape[0] < batch
                or self._in_shape[1:] != target_shape[1:]
            ):
                alloc_b = max(batch, max_batch_size)
                self._in_buf = torch.empty(
                    (alloc_b, 3, height, width),
                    dtype=torch.float32,
                    device=torch.device(f"cuda:{dev_idx}"),
                )
                self._in_shape = (alloc_b, 3, height, width)
                reused = False
            in_view = self._in_buf[:batch]
        return self._pre_ws, in_view, reused

    def ensure_out_buf(self, *, batch: int, classes: int, max_batch_size: int, dev_idx: int) -> Any:
        """Lazily allocate reusable GPU-resident FP32 [max_batch, classes] output tensor."""
        import torch

        if (
            self._out_buf is None
            or self._out_shape is None
            or self._out_shape[0] < batch
            or self._out_shape[1] != classes
        ):
            alloc_b = max(batch, max_batch_size)
            self._out_buf = torch.empty(
                (alloc_b, classes),
                dtype=torch.float32,
                device=torch.device(f"cuda:{dev_idx}"),
            )
            self._out_shape = (alloc_b, classes)
        return self._out_buf[:batch]

    def ensure_post_workspace(
        self, *, batch: int, classes: int, k: int, max_batch_size: int, dev_idx: int
    ) -> tuple[Any, bool]:
        from engine.native.postprocess import PostprocessWorkspace

        if (
            self._post_ws is not None
            and self._post_cap is not None
            and self._post_cap[0] >= batch
            and self._post_cap[1] >= classes
            and self._post_cap[2] >= k
        ):
            return self._post_ws, True

        alloc_b = max(batch, max_batch_size)
        alloc_k = min(max(k, 16), 64)
        self._post_ws = PostprocessWorkspace(alloc_b, classes, max_k=alloc_k, device_index=dev_idx)
        self._post_cap = (alloc_b, classes, alloc_k)
        return self._post_ws, False

    def run_preprocess(
        self,
        *,
        payload: TensorPayload,
        native_exec: NativeExecutionConfig,
        max_batch_size: int,
        dev_idx: int,
        external_dst_view: Any | None = None,
    ) -> tuple[Any, float, float, float, bool]:
        """Run fused CUDA preprocess into ``external_dst_view`` or owned ``_in_buf``."""
        prep_start = now_ns()
        b, h, w, ch = payload.shape
        if payload.dtype is not TensorDType.UINT8 or ch != 3:
            raise EngineError(
                EngineErrorCode.UNSUPPORTED_DTYPE,
                "Native preprocessing requires contiguous RGB uint8 NHWC input.",
            )
        nhwc_u8 = np.frombuffer(payload.data, dtype=np.uint8).reshape((b, h, w, ch))
        pre_ws, owned_view, reused = self.ensure_pre_workspace(
            batch=b,
            height=h,
            width=w,
            max_batch_size=max_batch_size,
            dev_idx=dev_idx,
            allocate_in_buf=(external_dst_view is None),
        )
        dst_view = external_dst_view if external_dst_view is not None else owned_view
        prep_ms = elapsed_ms(prep_start)

        h2d_start = now_ns()
        mean_t = (
            float(native_exec.input_mean[0]),
            float(native_exec.input_mean[1]),
            float(native_exec.input_mean[2]),
        )
        std_t = (
            float(native_exec.input_std[0]),
            float(native_exec.input_std[1]),
            float(native_exec.input_std[2]),
        )
        pt = pre_ws.run_fused_to_torch_tensor(
            nhwc_u8,
            dst_view,
            mean=mean_t,
            std=std_t,
            block_size=native_exec.block_size,
            use_pinned_staging=True,
            sync_transfers=False,
        )
        h2d_ms = pt.stage_ms + pt.h2d_ms
        preprocess_ms = elapsed_ms(h2d_start)
        return dst_view, prep_ms, h2d_ms, preprocess_ms, reused

    def run_postprocess(
        self,
        *,
        logits_gpu: Any,
        native_exec: NativeExecutionConfig,
        max_batch_size: int,
        dev_idx: int,
        output_name: str,
    ) -> tuple[TensorPayload, CompactTopKOutput, float, float, float, bool]:
        """Fail-closed full-row finiteness check + fused Softmax+Top-K + compact D2H."""
        import torch

        from engine.native.postprocess import validate_topk_outputs

        post_start = now_ns()
        logits_c = logits_gpu.detach().contiguous()
        if logits_c.ndim != 2:
            raise EngineError(
                EngineErrorCode.INVALID_SHAPE,
                "Native classification postprocessing expects 2D [B, C] logits, "
                f"got {tuple(logits_c.shape)}.",
            )
        batch_sz, num_cls = int(logits_c.shape[0]), int(logits_c.shape[1])
        top_k = int(native_exec.top_k or 0)
        if top_k < 1 or top_k > num_cls:
            raise EngineError(
                EngineErrorCode.INVALID_INPUT,
                f"Requested top_k={top_k} invalid for {num_cls} output classes.",
            )
        if native_exec.fail_closed_nonfinite and not bool(torch.isfinite(logits_c).all().item()):
            raise EngineError(
                EngineErrorCode.BACKEND_ERROR,
                "Non-finite logit (NaN/Inf) detected across model output row.",
            )

        post_ws, reused = self.ensure_post_workspace(
            batch=batch_sz,
            classes=num_cls,
            k=top_k,
            max_batch_size=max_batch_size,
            dev_idx=dev_idx,
        )
        post_ws.copy_logits_from_torch_tensor(logits_c)
        pt_post = post_ws.run_fused_resident(
            batch_sz,
            num_cls,
            top_k,
            compute_probs=True,
            block_size=native_exec.block_size,
        )
        d2h_start = now_ns()
        vals_np, idx_np = post_ws.download_topk(
            batch_sz,
            top_k,
            expected_generation=pt_post.output_generation,
        )
        d2h_ms = elapsed_ms(d2h_start)

        validate_topk_outputs(
            vals_np,
            idx_np,
            batch=batch_sz,
            k=top_k,
            classes=num_cls,
            are_probabilities=True,
            fail_closed_nonfinite=native_exec.fail_closed_nonfinite,
        )
        probs_bytes = np.ascontiguousarray(vals_np, dtype=np.float32).tobytes()
        idx_bytes = np.ascontiguousarray(idx_np, dtype=np.int64).tobytes()
        compact_out = CompactTopKOutput(
            batch_size=batch_sz,
            k=top_k,
            full_classes=num_cls,
            probabilities_data=probs_bytes,
            indices_data=idx_bytes,
        )
        out_payload = TensorPayload(
            name=f"{output_name}_topk_probs",
            shape=(batch_sz, top_k),
            dtype=TensorDType.FLOAT32,
            data=probs_bytes,
        )
        postprocess_ms = elapsed_ms(post_start)
        out_prep_ms = max(0.0, postprocess_ms - d2h_ms - pt_post.kernel_ms)
        return out_payload, compact_out, d2h_ms, postprocess_ms, out_prep_ms, reused

    def release(self) -> None:
        self._pre_ws = None
        self._pre_cap = 0
        self._in_buf = None
        self._in_shape = None
        self._out_buf = None
        self._out_shape = None
        self._post_ws = None
        self._post_cap = None
