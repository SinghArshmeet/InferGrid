"""Versioned diagnostic numerical validation and FP16/FP32 error audit utilities.

Preserves Phase 2's strict ``DEFAULT_TOLERANCES`` policy untouched while
providing an independent combined-tolerance diagnostic policy:

    abs(actual - reference) <= atol + rtol * abs(reference)

Policy version: ``combined_v1`` (defined independently of observed results):
- ``fp32``: ``atol=1e-5, rtol=1.3e-6`` (exact PyTorch ``assert_close`` default
  for ``torch.float32`` single-precision tensors).
- ``fp16``: ``atol=1e-2, rtol=1e-2`` (accounts for IEEE-754 binary16 machine
  epsilon ``2^-10 ~= 9.77e-4`` compounding across ~18-50 residual layers,
  ~10x single-op epsilon, independent of measured benchmark outcomes).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from benchmarks.config import Precision
from benchmarks.correctness import compare_outputs

DIAGNOSTIC_POLICY_VERSION = "combined_v1"

MAGNITUDE_BINS: tuple[tuple[str, float, float], ...] = (
    ("[0, 1e-6)", 0.0, 1e-6),
    ("[1e-6, 1e-4)", 1e-6, 1e-4),
    ("[1e-4, 1e-3)", 1e-4, 1e-3),
    ("[1e-3, 1e-2)", 1e-3, 1e-2),
    ("[1e-2, 1e-1)", 1e-2, 1e-1),
    ("[1e-1, 1)", 1e-1, 1.0),
    ("[1, inf)", 1.0, float("inf")),
)


@dataclass(frozen=True)
class CombinedTolerance:
    """Combined absolute + relative tolerance policy parameters."""

    policy_version: str
    atol: float
    rtol: float
    rationale: str


DIAGNOSTIC_TOLERANCES: dict[Precision, CombinedTolerance] = {
    Precision.FP32: CombinedTolerance(
        policy_version=DIAGNOSTIC_POLICY_VERSION,
        atol=1e-5,
        rtol=1.3e-6,
        rationale=(
            "PyTorch canonical default tolerance for torch.float32 "
            "(torch.testing.assert_close defaults: atol=1e-5, rtol=1.3e-6)."
        ),
    ),
    Precision.FP16: CombinedTolerance(
        policy_version=DIAGNOSTIC_POLICY_VERSION,
        atol=1e-2,
        rtol=1e-2,
        rationale=(
            "Independent IEEE-754 binary16 multi-layer forward bound: "
            "eps_fp16 = 2^-10 ~= 9.77e-4; ~10x epsilon bounds rounding "
            "accumulation across deep residual conv stacks without masking bugs."
        ),
    ),
}


@dataclass(frozen=True)
class ErrorElementDetail:
    """Details for a single tensor element (e.g., worst violation)."""

    flat_index: int
    sample_index: int
    class_index: int
    reference_value: float
    candidate_value: float
    abs_error: float
    rel_error: float
    allowed_error: float
    excess_ratio: float


@dataclass(frozen=True)
class MagnitudeBinStats:
    """Error breakdown restricted to one |reference| magnitude bucket."""

    label: str
    count: int
    pct_of_total: float
    max_abs_error: float | None
    mean_abs_error: float | None
    max_rel_error: float | None
    median_rel_error: float | None
    combined_fail_count: int


@dataclass(frozen=True)
class DiagnosticValidationReport:
    """Complete dual-policy audit result for one (model, batch_size, candidate)."""

    model: str
    batch_size: int
    seed: int
    reference_label: str
    candidate_label: str
    policy_version: str
    atol: float
    rtol: float
    original_strict_passed: bool
    original_strict_failures: list[str]
    combined_passed: bool
    assert_close_passed: bool
    assert_close_error: str | None
    total_elements: int
    failing_elements: int
    failing_elements_pct: float
    failing_samples: int
    failing_sample_indices: list[int]
    nan_count: int
    inf_count: int
    near_zero_1e3_pct: float
    near_zero_1e2_pct: float
    max_abs_error: float
    max_rel_error: float
    worst_abs_element: ErrorElementDetail
    worst_rel_element: ErrorElementDetail
    worst_violations: list[ErrorElementDetail]
    abs_percentiles: dict[str, float]
    rel_percentiles: dict[str, float]
    rmse: float
    normalized_l2_error: float
    cosine_similarity: float
    top1_agreement: float
    top5_overlap: float
    magnitude_bins: list[MagnitudeBinStats]


@dataclass(frozen=True)
class TopKMismatchSample:
    """Detailed Top-10 comparison for a sample whose Top-5 differs."""

    sample_index: int
    cpu_top10_indices: list[int]
    cpu_top10_logits: list[float]
    cuda_top10_indices: list[int]
    cuda_top10_logits: list[float]
    cpu_rank5_rank6_margin: float
    cuda_rank5_rank6_margin: float
    missing_from_cuda_top5: list[int]
    added_in_cuda_top5: list[int]
    class_logit_diffs: dict[str, dict[str, float]]


def _element_detail(
    flat_idx: int,
    num_classes: int,
    ref_val: float,
    cand_val: float,
    atol: float,
    rtol: float,
    eps: float = 1e-6,
) -> ErrorElementDetail:
    abs_err = abs(cand_val - ref_val)
    rel_err = abs_err / max(abs(ref_val), eps)
    allowed = atol + rtol * abs(ref_val)
    ratio = abs_err / allowed if allowed > 0 else float("inf")
    return ErrorElementDetail(
        flat_index=flat_idx,
        sample_index=flat_idx // num_classes,
        class_index=flat_idx % num_classes,
        reference_value=ref_val,
        candidate_value=cand_val,
        abs_error=abs_err,
        rel_error=rel_err,
        allowed_error=allowed,
        excess_ratio=ratio,
    )


def evaluate_combined_tolerance(
    reference_cpu_fp32: Any,
    candidate_tensor: Any,
    *,
    model_name: str,
    batch_size: int,
    seed: int,
    candidate_precision: Precision,
    candidate_label: str,
    reference_label: str = "cpu_fp32",
    tolerance: CombinedTolerance | None = None,
    eps: float = 1e-6,
) -> DiagnosticValidationReport:
    """Evaluate both original strict policy and diagnostic ``combined_v1`` policy."""
    import torch

    tol = tolerance if tolerance is not None else DIAGNOSTIC_TOLERANCES[candidate_precision]

    strict = compare_outputs(
        reference_cpu_fp32,
        candidate_tensor,
        model_name=model_name,
        batch_size=batch_size,
        candidate_precision=candidate_precision,
        candidate_label=candidate_label,
        reference_label=reference_label,
        eps=eps,
    )

    ref = reference_cpu_fp32.detach().to(device="cpu", dtype=torch.float32)
    cand = candidate_tensor.detach().to(device="cpu", dtype=torch.float32)
    if ref.shape != cand.shape:
        raise ValueError(f"Output shape mismatch: reference {ref.shape} vs candidate {cand.shape}")

    ref_2d = ref.reshape(ref.shape[0], -1)
    cand_2d = cand.reshape(cand.shape[0], -1)
    num_samples, num_classes = int(ref_2d.shape[0]), int(ref_2d.shape[1])

    ref_flat = ref_2d.reshape(-1)
    cand_flat = cand_2d.reshape(-1)
    ref_abs = ref_flat.abs()
    diff = (cand_flat - ref_flat).abs()
    denom = torch.clamp(ref_abs, min=eps)
    rel = diff / denom
    allowed = tol.atol + tol.rtol * ref_abs

    nan_mask = torch.isnan(cand_flat) | torch.isnan(ref_flat)
    inf_mask = torch.isinf(cand_flat) | torch.isinf(ref_flat)
    nan_count = int(nan_mask.sum().item())
    inf_count = int(inf_mask.sum().item())

    # NaN or Inf elements always count as failing.
    fail_mask = (diff > allowed) | nan_mask | inf_mask
    total_elements = int(ref_flat.numel())
    failing_elements = int(fail_mask.sum().item())
    failing_elements_pct = (failing_elements / total_elements * 100.0) if total_elements else 0.0

    fail_2d = fail_mask.reshape(num_samples, num_classes)
    sample_fail_mask = fail_2d.any(dim=1)
    failing_sample_indices = torch.nonzero(sample_fail_mask, as_tuple=False).flatten().tolist()

    # Cross-check with torch.testing.assert_close directly.
    assert_close_passed = True
    assert_close_error: str | None = None
    try:
        torch.testing.assert_close(cand, ref, atol=tol.atol, rtol=tol.rtol)
    except AssertionError as exc:
        assert_close_passed = False
        assert_close_error = str(exc).splitlines()[0]

    # Identify worst absolute, worst relative, and worst combined-tolerance violations.
    finite_diff = torch.where(nan_mask | inf_mask, torch.tensor(-1.0), diff)
    finite_rel = torch.where(nan_mask | inf_mask, torch.tensor(-1.0), rel)
    worst_abs_idx = int(torch.argmax(finite_diff).item())
    worst_rel_idx = int(torch.argmax(finite_rel).item())

    worst_abs_el = _element_detail(
        worst_abs_idx,
        num_classes,
        float(ref_flat[worst_abs_idx].item()),
        float(cand_flat[worst_abs_idx].item()),
        tol.atol,
        tol.rtol,
        eps,
    )
    worst_rel_el = _element_detail(
        worst_rel_idx,
        num_classes,
        float(ref_flat[worst_rel_idx].item()),
        float(cand_flat[worst_rel_idx].item()),
        tol.atol,
        tol.rtol,
        eps,
    )

    excess = torch.where(
        fail_mask,
        torch.where(nan_mask | inf_mask, torch.tensor(float("inf")), diff / allowed),
        torch.tensor(0.0),
    )
    top_k = min(5, failing_elements)
    worst_violations: list[ErrorElementDetail] = []
    if top_k > 0:
        top_indices = torch.topk(excess, k=top_k).indices.tolist()
        for idx in top_indices:
            worst_violations.append(
                _element_detail(
                    int(idx),
                    num_classes,
                    float(ref_flat[idx].item()),
                    float(cand_flat[idx].item()),
                    tol.atol,
                    tol.rtol,
                    eps,
                )
            )

    qs = torch.tensor([0.50, 0.90, 0.95, 0.99, 0.999], dtype=torch.float64)
    q_labels = ("p50", "p90", "p95", "p99", "p99_9")
    valid_diff = diff[~(nan_mask | inf_mask)].to(dtype=torch.float64)
    valid_rel = rel[~(nan_mask | inf_mask)].to(dtype=torch.float64)

    if valid_diff.numel() > 0:
        abs_q_vals = torch.quantile(valid_diff, qs).tolist()
        rel_q_vals = torch.quantile(valid_rel, qs).tolist()
        abs_pcts = {lbl: float(v) for lbl, v in zip(q_labels, abs_q_vals, strict=True)}
        rel_pcts = {lbl: float(v) for lbl, v in zip(q_labels, rel_q_vals, strict=True)}
    else:
        abs_pcts = dict.fromkeys(q_labels, float("nan"))
        rel_pcts = dict.fromkeys(q_labels, float("nan"))

    rmse = float(torch.sqrt(torch.mean((cand_flat - ref_flat) ** 2)).item())
    ref_norm = float(torch.linalg.vector_norm(ref_flat).item())
    diff_norm = float(torch.linalg.vector_norm(cand_flat - ref_flat).item())
    norm_l2 = diff_norm / max(ref_norm, eps)

    near_zero_1e3_pct = float((ref_abs < 1e-3).to(dtype=torch.float32).mean().item() * 100.0)
    near_zero_1e2_pct = float((ref_abs < 1e-2).to(dtype=torch.float32).mean().item() * 100.0)

    mag_bins: list[MagnitudeBinStats] = []
    for label, lo, hi in MAGNITUDE_BINS:
        mask = ref_abs >= lo if hi == float("inf") else (ref_abs >= lo) & (ref_abs < hi)
        cnt = int(mask.sum().item())
        if cnt == 0:
            mag_bins.append(
                MagnitudeBinStats(
                    label=label,
                    count=0,
                    pct_of_total=0.0,
                    max_abs_error=None,
                    mean_abs_error=None,
                    max_rel_error=None,
                    median_rel_error=None,
                    combined_fail_count=0,
                )
            )
            continue
        b_diff = diff[mask]
        b_rel = rel[mask]
        b_fail = int(fail_mask[mask].sum().item())
        b_valid_rel = b_rel[torch.isfinite(b_rel)]
        mag_bins.append(
            MagnitudeBinStats(
                label=label,
                count=cnt,
                pct_of_total=round(cnt / total_elements * 100.0, 4),
                max_abs_error=float(b_diff.max().item()),
                mean_abs_error=float(b_diff.mean().item()),
                max_rel_error=float(b_valid_rel.max().item()) if b_valid_rel.numel() else None,
                median_rel_error=float(b_valid_rel.median().item())
                if b_valid_rel.numel()
                else None,
                combined_fail_count=b_fail,
            )
        )

    return DiagnosticValidationReport(
        model=model_name,
        batch_size=batch_size,
        seed=seed,
        reference_label=reference_label,
        candidate_label=candidate_label,
        policy_version=tol.policy_version,
        atol=tol.atol,
        rtol=tol.rtol,
        original_strict_passed=strict.passed,
        original_strict_failures=strict.failure_reasons,
        combined_passed=(failing_elements == 0),
        assert_close_passed=assert_close_passed,
        assert_close_error=assert_close_error,
        total_elements=total_elements,
        failing_elements=failing_elements,
        failing_elements_pct=round(failing_elements_pct, 6),
        failing_samples=len(failing_sample_indices),
        failing_sample_indices=[int(i) for i in failing_sample_indices],
        nan_count=nan_count,
        inf_count=inf_count,
        near_zero_1e3_pct=round(near_zero_1e3_pct, 4),
        near_zero_1e2_pct=round(near_zero_1e2_pct, 4),
        max_abs_error=strict.max_abs_error,
        max_rel_error=strict.max_rel_error,
        worst_abs_element=worst_abs_el,
        worst_rel_element=worst_rel_el,
        worst_violations=worst_violations,
        abs_percentiles=abs_pcts,
        rel_percentiles=rel_pcts,
        rmse=rmse,
        normalized_l2_error=norm_l2,
        cosine_similarity=strict.cosine_similarity,
        top1_agreement=strict.top1_agreement,
        top5_overlap=strict.top5_overlap,
        magnitude_bins=mag_bins,
    )


def trace_top5_mismatches(
    reference_cpu_fp32: Any,
    candidate_tensor: Any,
    k_display: int = 10,
) -> list[TopKMismatchSample]:
    """Identify every sample whose Top-5 differs and extract Top-10 margins."""
    import torch

    ref = reference_cpu_fp32.detach().to(device="cpu", dtype=torch.float32)
    cand = candidate_tensor.detach().to(device="cpu", dtype=torch.float32)
    ref_2d = ref.reshape(ref.shape[0], -1)
    cand_2d = cand.reshape(cand.shape[0], -1)
    k_disp = min(k_display, int(ref_2d.shape[1]))

    mismatches: list[TopKMismatchSample] = []
    for sample_idx in range(int(ref_2d.shape[0])):
        r_row = ref_2d[sample_idx]
        c_row = cand_2d[sample_idx]
        r_top = torch.topk(r_row, k=k_disp)
        c_top = torch.topk(c_row, k=k_disp)
        r_idx = [int(i) for i in r_top.indices.tolist()]
        c_idx = [int(i) for i in c_top.indices.tolist()]
        r_vals = [float(v) for v in r_top.values.tolist()]
        c_vals = [float(v) for v in c_top.values.tolist()]

        r_set5 = set(r_idx[:5])
        c_set5 = set(c_idx[:5])
        if r_set5 != c_set5:
            missing = sorted(r_set5 - c_set5)
            added = sorted(c_set5 - r_set5)
            involved = sorted(r_set5 | c_set5)
            diffs: dict[str, dict[str, float]] = {}
            for cls_id in involved:
                rv = float(r_row[cls_id].item())
                cv = float(c_row[cls_id].item())
                diffs[str(cls_id)] = {
                    "cpu_logit": rv,
                    "cuda_logit": cv,
                    "abs_diff": abs(cv - rv),
                    "signed_diff": cv - rv,
                }
            cpu_margin = r_vals[4] - r_vals[5] if k_disp >= 6 else 0.0
            cuda_margin = c_vals[4] - c_vals[5] if k_disp >= 6 else 0.0
            mismatches.append(
                TopKMismatchSample(
                    sample_index=sample_idx,
                    cpu_top10_indices=r_idx,
                    cpu_top10_logits=r_vals,
                    cuda_top10_indices=c_idx,
                    cuda_top10_logits=c_vals,
                    cpu_rank5_rank6_margin=cpu_margin,
                    cuda_rank5_rank6_margin=cuda_margin,
                    missing_from_cuda_top5=missing,
                    added_in_cuda_top5=added,
                    class_logit_diffs=diffs,
                )
            )
    return mismatches


def report_to_dict(report: DiagnosticValidationReport) -> dict[str, Any]:
    """Convert a ``DiagnosticValidationReport`` into a JSON-serializable dict."""
    return asdict(report)
