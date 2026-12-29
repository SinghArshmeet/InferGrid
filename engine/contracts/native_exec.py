"""Versioned, typed, opt-in contracts for native CUDA pre/postprocessing (Phase 11.4.1)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

NATIVE_EXEC_CONTRACT_VERSION = "v1"
DEFAULT_PREPROCESSING_ID = "imagenet_rgb_u8_to_nchw_f32_v1"
MAX_NATIVE_TOP_K = 64
IMAGENET_DEFAULT_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_DEFAULT_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


class InputLayout(StrEnum):
    """Explicit input tensor memory layout for inference execution."""

    NCHW_FLOAT = "nchw_float"
    NHWC_UINT8_RGB = "nhwc_uint8_rgb"


class OutputMode(StrEnum):
    """Explicit output representation returned by the worker."""

    FULL_LOGITS = "full_logits"
    TOPK_PROBS_INDICES = "topk_probs_indices"


class NativeAccelerationMode(StrEnum):
    """Independently selectable native CUDA acceleration modes (STANDARD is default)."""

    STANDARD = "standard"
    PREPROCESS_ONLY = "preprocess_only"
    POSTPROCESS_ONLY = "postprocess_only"
    COMBINED = "combined"


@dataclass(frozen=True)
class NativeExecutionConfig:
    """Immutable configuration opting into native CUDA kernels inside the PyTorch worker.

    Defaults strictly preserve Phase 1-10 standard execution behavior.
    """

    contract_version: str = NATIVE_EXEC_CONTRACT_VERSION
    mode: NativeAccelerationMode = NativeAccelerationMode.STANDARD
    input_layout: InputLayout = InputLayout.NCHW_FLOAT
    preprocessing_id: str | None = None
    input_mean: tuple[float, ...] = ()
    input_std: tuple[float, ...] = ()
    output_mode: OutputMode = OutputMode.FULL_LOGITS
    top_k: int | None = None
    validation_profile_id: str | None = None
    block_size: int = 256
    fail_closed_nonfinite: bool = True

    def __post_init__(self) -> None:
        if self.contract_version != NATIVE_EXEC_CONTRACT_VERSION:
            raise ValueError(
                f"Unsupported native_exec contract_version '{self.contract_version}'; "
                f"expected '{NATIVE_EXEC_CONTRACT_VERSION}'."
            )
        if (
            self.block_size < 32
            or self.block_size > 1024
            or (self.block_size & (self.block_size - 1))
        ):
            raise ValueError("native_exec block_size must be a power of two in [32, 1024].")

        use_pre = self.mode in (
            NativeAccelerationMode.PREPROCESS_ONLY,
            NativeAccelerationMode.COMBINED,
        )
        use_post = self.mode in (
            NativeAccelerationMode.POSTPROCESS_ONLY,
            NativeAccelerationMode.COMBINED,
        )

        if use_pre:
            if self.input_layout is not InputLayout.NHWC_UINT8_RGB:
                raise ValueError("Native preprocessing requires input_layout='nhwc_uint8_rgb'.")
            if not self.preprocessing_id or not self.preprocessing_id.strip():
                raise ValueError("Native preprocessing requires a non-empty preprocessing_id.")
            if len(self.input_mean) != 3 or len(self.input_std) != 3:
                raise ValueError(
                    "Native RGB preprocessing requires 3-element input_mean and input_std."
                )
            if any(not math.isfinite(m) for m in self.input_mean):
                raise ValueError("Native input_mean values must be finite.")
            if any(not math.isfinite(s) or s <= 0.0 for s in self.input_std):
                raise ValueError("Native input_std values must be finite and strictly positive.")
        elif self.input_layout is InputLayout.NHWC_UINT8_RGB:
            raise ValueError(
                "input_layout='nhwc_uint8_rgb' requires PREPROCESS_ONLY or COMBINED mode."
            )

        if use_post:
            if self.output_mode is not OutputMode.TOPK_PROBS_INDICES:
                raise ValueError("Native postprocessing requires output_mode='topk_probs_indices'.")
            if (
                self.top_k is None
                or isinstance(self.top_k, bool)
                or not (1 <= self.top_k <= MAX_NATIVE_TOP_K)
            ):
                raise ValueError(
                    f"Native postprocessing requires integer top_k in [1, {MAX_NATIVE_TOP_K}]."
                )
        elif self.output_mode is OutputMode.TOPK_PROBS_INDICES:
            raise ValueError(
                "output_mode='topk_probs_indices' requires POSTPROCESS_ONLY or COMBINED mode."
            )
        elif self.top_k is not None:
            raise ValueError("top_k must be None when output_mode='full_logits'.")

    @property
    def uses_native_preprocess(self) -> bool:
        return self.mode in (
            NativeAccelerationMode.PREPROCESS_ONLY,
            NativeAccelerationMode.COMBINED,
        )

    @property
    def uses_native_postprocess(self) -> bool:
        return self.mode in (
            NativeAccelerationMode.POSTPROCESS_ONLY,
            NativeAccelerationMode.COMBINED,
        )

    @property
    def is_accelerated(self) -> bool:
        return self.mode is not NativeAccelerationMode.STANDARD

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract_version": self.contract_version,
            "mode": self.mode.value,
            "input_layout": self.input_layout.value,
            "preprocessing_id": self.preprocessing_id,
            "input_mean": list(self.input_mean),
            "input_std": list(self.input_std),
            "output_mode": self.output_mode.value,
            "top_k": self.top_k,
            "validation_profile_id": self.validation_profile_id,
            "block_size": self.block_size,
            "fail_closed_nonfinite": self.fail_closed_nonfinite,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NativeExecutionConfig:
        return cls(
            contract_version=str(data.get("contract_version", NATIVE_EXEC_CONTRACT_VERSION)),
            mode=NativeAccelerationMode(data.get("mode", "standard")),
            input_layout=InputLayout(data.get("input_layout", "nchw_float")),
            preprocessing_id=(
                str(data["preprocessing_id"]) if data.get("preprocessing_id") is not None else None
            ),
            input_mean=tuple(float(v) for v in data.get("input_mean", ())),
            input_std=tuple(float(v) for v in data.get("input_std", ())),
            output_mode=OutputMode(data.get("output_mode", "full_logits")),
            top_k=int(data["top_k"]) if data.get("top_k") is not None else None,
            validation_profile_id=(
                str(data["validation_profile_id"])
                if data.get("validation_profile_id") is not None
                else None
            ),
            block_size=int(data.get("block_size", 256)),
            fail_closed_nonfinite=bool(data.get("fail_closed_nonfinite", True)),
        )


@dataclass(frozen=True)
class CompactTopKOutput:
    """Compact GPU-generated classification output (zero full-logits D2H transfer).

    Binary payloads store contiguous little-endian ``[B, K]`` float32 probabilities
    and ``[B, K]`` int64 class indices (``B * K * 12`` bytes total).
    """

    batch_size: int
    k: int
    full_classes: int
    probabilities_data: bytes
    indices_data: bytes
    normalization_mode: str = "full_distribution_online_softmax"
    tie_breaking: str = "lower_index_wins"

    def __post_init__(self) -> None:
        if self.batch_size <= 0 or self.k <= 0 or self.full_classes < self.k:
            raise ValueError("Invalid CompactTopKOutput dimensions.")
        exp_prob_bytes = self.batch_size * self.k * 4
        exp_idx_bytes = self.batch_size * self.k * 8
        if len(self.probabilities_data) != exp_prob_bytes:
            raise ValueError(
                f"probabilities_data byte mismatch: got {len(self.probabilities_data)}, "
                f"expected {exp_prob_bytes}."
            )
        if len(self.indices_data) != exp_idx_bytes:
            raise ValueError(
                f"indices_data byte mismatch: got {len(self.indices_data)}, "
                f"expected {exp_idx_bytes}."
            )

    @property
    def total_bytes(self) -> int:
        return len(self.probabilities_data) + len(self.indices_data)


def estimate_native_workspace_components(
    *,
    native_exec: NativeExecutionConfig | None,
    batch_size: int,
    input_chw: tuple[int, int, int],
    num_classes: int,
    alloc_batch_size: int | None = None,
    include_in_buf: bool = True,
    include_output_buf: bool = False,
) -> tuple[int, int, int]:
    """Return exact persistent GPU bytes as ``(pre_bytes, out_buf_bytes, post_bytes)``.

    Tracked component-wise so sequential ``PREPROCESS_ONLY`` followed by
    ``POSTPROCESS_ONLY`` accounts for both retained workspaces without dropping
    the smaller component.
    """
    if native_exec is None or not native_exec.is_accelerated or batch_size <= 0:
        return 0, 0, 0
    alloc_b = max(int(batch_size), int(alloc_batch_size)) if alloc_batch_size else int(batch_size)
    c_in, h, w = input_chw
    pre_b = 0
    if native_exec.uses_native_preprocess:
        u8_elems = alloc_b * c_in * h * w
        # Native cudaMalloc (UINT8 + FP32 out) + optional PyTorch caching-allocator _in_buf
        pre_b = u8_elems + (u8_elems * 4) + (u8_elems * 4 if include_in_buf else 0)
    out_b = (alloc_b * num_classes * 4) if (include_output_buf and num_classes > 0) else 0
    post_b = 0
    if native_exec.uses_native_postprocess:
        k = int(native_exec.top_k or 0)
        alloc_k = min(max(k, 16), 64)
        # PostprocessWorkspace allocates d_logits + d_probs + d_vals + d_idx
        post_b = (2 * alloc_b * num_classes * 4) + (alloc_b * alloc_k * 12)
    return pre_b, out_b, post_b


def estimate_native_workspace_bytes(
    *,
    native_exec: NativeExecutionConfig | None,
    batch_size: int,
    input_chw: tuple[int, int, int],
    num_classes: int,
    alloc_batch_size: int | None = None,
    include_in_buf: bool = True,
    include_output_buf: bool = False,
) -> int:
    """Exact total GPU byte footprint for persistent native pre/postprocessing workspaces.

    Accounts for ``NativeWorkspaceHolder`` allocation sizing (``max(batch, max_batch_size)``
    and ``alloc_k = min(max(k, 16), 64)``). Pinned host staging RAM is excluded.
    """
    pre_b, out_b, post_b = estimate_native_workspace_components(
        native_exec=native_exec,
        batch_size=batch_size,
        input_chw=input_chw,
        num_classes=num_classes,
        alloc_batch_size=alloc_batch_size,
        include_in_buf=include_in_buf,
        include_output_buf=include_output_buf,
    )
    return pre_b + out_b + post_b
