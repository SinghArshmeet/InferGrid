"""Numerical correctness validation comparing GPU outputs against CPU FP32."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from benchmarks.config import Precision


@dataclass(frozen=True)
class NumericalTolerance:
    """Pre-declared numerical agreement tolerances vs CPU FP32 reference."""

    max_abs_tol: float
    mean_abs_tol: float
    max_rel_tol: float
    min_cosine_sim: float
    min_top1_agreement: float
    min_top5_overlap: float
    rationale: str


# Justified tolerances defined prior to benchmark execution.
# - Strict CUDA FP32 (TF32 disabled) may still exhibit minor floating-point
#   reordering differences from parallel reductions/cuDNN kernels (~1e-5 to 1e-4).
# - FP16 has 10 mantissa bits (~1e-3 relative precision per op), which compounds
#   across deep residual stacks (50 layers in ResNet-50) while preserving
#   ranking semantics (high cosine similarity and top-1/top-5 agreement).
DEFAULT_TOLERANCES: dict[Precision, NumericalTolerance] = {
    Precision.FP32: NumericalTolerance(
        max_abs_tol=1e-4,
        mean_abs_tol=1e-5,
        max_rel_tol=1e-2,
        min_cosine_sim=0.99999,
        min_top1_agreement=1.0,
        min_top5_overlap=1.0,
        rationale=(
            "Strict FP32 (TF32 disabled): permits minor cuDNN parallel-reduction "
            "rounding while enforcing near-identical logits and exact top-1/top-5 rankings."
        ),
    ),
    Precision.FP16: NumericalTolerance(
        max_abs_tol=5e-2,
        mean_abs_tol=5e-3,
        max_rel_tol=1e-1,
        min_cosine_sim=0.999,
        min_top1_agreement=0.95,
        min_top5_overlap=0.90,
        rationale=(
            "FP16 (10-bit mantissa) accumulates rounding error through deep residual "
            "networks; validates numerical stability and high ranking agreement."
        ),
    ),
}


@dataclass(frozen=True)
class CorrectnessResult:
    """Numerical comparison summary between candidate output and CPU FP32 reference."""

    model: str
    batch_size: int
    reference_label: str
    candidate_label: str
    max_abs_error: float
    mean_abs_error: float
    max_rel_error: float
    mean_rel_error: float
    cosine_similarity: float
    top1_agreement: float
    top5_overlap: float
    has_nan: bool
    has_inf: bool
    passed: bool
    failure_reasons: list[str]
    tolerances: dict[str, Any]
    note: str = (
        "Measures numerical agreement against CPU FP32 on synthetic seeded inputs; "
        "not classification accuracy on a labeled dataset."
    )


def compare_outputs(
    reference_cpu_fp32: Any,
    candidate_tensor: Any,
    *,
    model_name: str,
    batch_size: int,
    candidate_precision: Precision,
    candidate_label: str,
    reference_label: str = "cpu_fp32",
    tolerance: NumericalTolerance | None = None,
    eps: float = 1e-6,
) -> CorrectnessResult:
    """Compare candidate logits against CPU FP32 reference logits."""
    import torch

    tol = tolerance if tolerance is not None else DEFAULT_TOLERANCES[candidate_precision]

    ref = reference_cpu_fp32.detach().to(device="cpu", dtype=torch.float32)
    cand = candidate_tensor.detach().to(device="cpu", dtype=torch.float32)

    if ref.shape != cand.shape:
        raise ValueError(f"Output shape mismatch: reference {ref.shape} vs candidate {cand.shape}")

    has_nan = bool(torch.isnan(cand).any().item() or torch.isnan(ref).any().item())
    has_inf = bool(torch.isinf(cand).any().item() or torch.isinf(ref).any().item())

    diff = (cand - ref).abs()
    max_abs_error = float(diff.max().item())
    mean_abs_error = float(diff.mean().item())

    denom = torch.clamp(ref.abs(), min=eps)
    rel = diff / denom
    max_rel_error = float(rel.max().item())
    mean_rel_error = float(rel.mean().item())

    ref_flat = ref.reshape(ref.shape[0], -1)
    cand_flat = cand.reshape(cand.shape[0], -1)
    cos_per_sample = torch.nn.functional.cosine_similarity(ref_flat, cand_flat, dim=1, eps=eps)
    cosine_sim = float(cos_per_sample.mean().item())

    num_classes = ref_flat.shape[1]
    ref_top1 = torch.argmax(ref_flat, dim=1)
    cand_top1 = torch.argmax(cand_flat, dim=1)
    top1_agreement = float((ref_top1 == cand_top1).to(dtype=torch.float32).mean().item())

    k = min(5, num_classes)
    ref_topk = torch.topk(ref_flat, k=k, dim=1).indices.tolist()
    cand_topk = torch.topk(cand_flat, k=k, dim=1).indices.tolist()
    overlaps = [len(set(r) & set(c)) / k for r, c in zip(ref_topk, cand_topk, strict=True)]
    top5_overlap = float(sum(overlaps) / len(overlaps))

    failures: list[str] = []
    if has_nan:
        failures.append("NaN detected in outputs")
    if has_inf:
        failures.append("Inf detected in outputs")
    if max_abs_error > tol.max_abs_tol:
        failures.append(f"max_abs_error {max_abs_error:.3e} > tol {tol.max_abs_tol:.3e}")
    if mean_abs_error > tol.mean_abs_tol:
        failures.append(f"mean_abs_error {mean_abs_error:.3e} > tol {tol.mean_abs_tol:.3e}")
    if max_rel_error > tol.max_rel_tol:
        failures.append(f"max_rel_error {max_rel_error:.3e} > tol {tol.max_rel_tol:.3e}")
    if cosine_sim < tol.min_cosine_sim:
        failures.append(f"cosine_similarity {cosine_sim:.6f} < tol {tol.min_cosine_sim:.6f}")
    if top1_agreement < tol.min_top1_agreement:
        failures.append(f"top1_agreement {top1_agreement:.4f} < tol {tol.min_top1_agreement:.4f}")
    if top5_overlap < tol.min_top5_overlap:
        failures.append(f"top5_overlap {top5_overlap:.4f} < tol {tol.min_top5_overlap:.4f}")

    return CorrectnessResult(
        model=model_name,
        batch_size=batch_size,
        reference_label=reference_label,
        candidate_label=candidate_label,
        max_abs_error=max_abs_error,
        mean_abs_error=mean_abs_error,
        max_rel_error=max_rel_error,
        mean_rel_error=mean_rel_error,
        cosine_similarity=cosine_sim,
        top1_agreement=top1_agreement,
        top5_overlap=top5_overlap,
        has_nan=has_nan,
        has_inf=has_inf,
        passed=not failures,
        failure_reasons=failures,
        tolerances=asdict(tol),
    )
