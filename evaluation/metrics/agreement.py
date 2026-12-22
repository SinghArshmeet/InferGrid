"""Paired prediction-agreement and accuracy-preservation comparisons."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from evaluation.config import DEFAULT_QUALITY_POLICY_V1
from evaluation.contracts import (
    AgreementReport,
    EfficiencyMetrics,
    PolicyVerdict,
    QualityThresholdPolicy,
)
from evaluation.metrics.classification import deterministic_topk_indices
from evaluation.metrics.efficiency import compute_efficiency_comparison
from evaluation.metrics.statistics import (
    mcnemar_test,
    paired_stratified_bootstrap_ci,
    wilson_confidence_interval,
)


def align_paired_samples(
    ref_ids: Sequence[str],
    cand_ids: Sequence[str],
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Return index arrays aligning reference and candidate rows by stable ``sample_id``."""
    if len(ref_ids) != len(set(ref_ids)):
        raise ValueError("Duplicate sample_id entries found in reference predictions")
    if len(cand_ids) != len(set(cand_ids)):
        raise ValueError("Duplicate sample_id entries found in candidate predictions")
    ref_map = {sid: idx for idx, sid in enumerate(ref_ids)}
    cand_map = {sid: idx for idx, sid in enumerate(cand_ids)}
    if set(ref_map.keys()) != set(cand_map.keys()):
        missing_in_cand = len(set(ref_map) - set(cand_map))
        missing_in_ref = len(set(cand_map) - set(ref_map))
        raise ValueError(
            f"Paired sample IDs mismatch: missing_in_candidate={missing_in_cand}, "
            f"missing_in_reference={missing_in_ref}"
        )
    shared = sorted(ref_map.keys())
    if not shared:
        raise ValueError("No paired samples available for comparison")
    ref_idx = np.array([ref_map[sid] for sid in shared], dtype=np.int64)
    cand_idx = np.array([cand_map[sid] for sid in shared], dtype=np.int64)
    return ref_idx, cand_idx


def compare_predictions(
    *,
    reference_run_id: str,
    candidate_run_id: str,
    ref_sample_ids: Sequence[str],
    cand_sample_ids: Sequence[str],
    labels: np.ndarray[Any, Any],
    ref_top5: np.ndarray[Any, Any],
    cand_top5: np.ndarray[Any, Any],
    mean_abs_logit_error: float = 0.0,
    max_abs_logit_error: float = 0.0,
    mean_cosine_similarity: float = 1.0,
    policy: QualityThresholdPolicy = DEFAULT_QUALITY_POLICY_V1,
    ref_efficiency: EfficiencyMetrics | None = None,
    cand_efficiency: EfficiencyMetrics | None = None,
    bootstrap_iterations: int = 1000,
    bootstrap_seed: int = 42,
) -> AgreementReport:
    """Compare paired reference and candidate predictions using strict ID alignment."""
    ref_idx, cand_idx = align_paired_samples(ref_sample_ids, cand_sample_ids)
    y = labels[ref_idx].astype(np.int64, copy=False)
    r_top5 = ref_top5[ref_idx].astype(np.int64, copy=False)
    c_top5 = cand_top5[cand_idx].astype(np.int64, copy=False)
    n = int(y.shape[0])

    r_top1 = r_top5[:, 0]
    c_top1 = c_top5[:, 0]
    r_ok1 = r_top1 == y
    c_ok1 = c_top1 == y
    r_ok5 = np.any(r_top5 == y[:, None], axis=1)
    c_ok5 = np.any(c_top5 == y[:, None], axis=1)

    ref_top1_acc = float(np.mean(r_ok1))
    cand_top1_acc = float(np.mean(c_ok1))
    ref_top5_acc = float(np.mean(r_ok5))
    cand_top5_acc = float(np.mean(c_ok5))

    top1_diff_pp = (cand_top1_acc - ref_top1_acc) * 100.0
    top5_diff_pp = (cand_top5_acc - ref_top5_acc) * 100.0
    top1_rel_pct = (
        ((cand_top1_acc - ref_top1_acc) / ref_top1_acc) * 100.0 if ref_top1_acc > 0.0 else 0.0
    )
    top5_rel_pct = (
        ((cand_top5_acc - ref_top5_acc) / ref_top5_acc) * 100.0 if ref_top5_acc > 0.0 else 0.0
    )
    top1_ret_pct = (cand_top1_acc / ref_top1_acc) * 100.0 if ref_top1_acc > 0.0 else 0.0
    top5_ret_pct = (cand_top5_acc / ref_top5_acc) * 100.0 if ref_top5_acc > 0.0 else 0.0

    changed_mask = r_top1 != c_top1
    changed_count = int(np.sum(changed_mask))
    agreement = 1.0 - (changed_count / float(n))

    c2i = int(np.sum(r_ok1 & (~c_ok1)))
    i2c = int(np.sum((~r_ok1) & c_ok1))
    i2i = int(np.sum((~r_ok1) & (~c_ok1) & changed_mask))

    k = max(1, int(r_top5.shape[1]))
    # Vectorized exact Top-K set overlap fraction per sample.
    overlap_sum = 0.0
    for i in range(n):
        overlap_sum += len(set(r_top5[i].tolist()) & set(c_top5[i].tolist())) / float(k)
    top5_overlap = overlap_sum / float(n)

    # Evaluate versioned provisional quality thresholds without auto-tuning.
    reasons: list[str] = []
    if n < policy.min_samples_for_verdict:
        verdict = PolicyVerdict.INCONCLUSIVE
        reasons.append(f"Sample count {n} below policy minimum {policy.min_samples_for_verdict}.")
    else:
        failed = False
        if (-top1_diff_pp) > policy.max_top1_drop_pp:
            failed = True
            reasons.append(
                f"Top-1 drop {-top1_diff_pp:.4f} pp exceeds limit {policy.max_top1_drop_pp:.4f} pp."
            )
        if (-top5_diff_pp) > policy.max_top5_drop_pp:
            failed = True
            reasons.append(
                f"Top-5 drop {-top5_diff_pp:.4f} pp exceeds limit {policy.max_top5_drop_pp:.4f} pp."
            )
        if agreement < policy.min_top1_agreement:
            failed = True
            reasons.append(
                f"Top-1 agreement {agreement:.4f} below limit {policy.min_top1_agreement:.4f}."
            )
        verdict = PolicyVerdict.FAIL if failed else PolicyVerdict.PASS
        if not reasons:
            reasons.append("All provisional accuracy-preservation thresholds satisfied.")

    # Paired statistics (Wilson CI for candidate, stratified bootstrap CI for diffs, McNemar).
    w1_lo, w1_hi = wilson_confidence_interval(int(np.sum(c_ok1)), n)
    w5_lo, w5_hi = wilson_confidence_interval(int(np.sum(c_ok5)), n)
    b1_lo, b1_hi = paired_stratified_bootstrap_ci(
        r_ok1.astype(np.float64),
        c_ok1.astype(np.float64),
        y,
        iterations=bootstrap_iterations,
        seed=bootstrap_seed,
    )
    b5_lo, b5_hi = paired_stratified_bootstrap_ci(
        r_ok5.astype(np.float64),
        c_ok5.astype(np.float64),
        y,
        iterations=bootstrap_iterations,
        seed=bootstrap_seed + 1,
    )
    mc_b, mc_c, mc_stat, mc_p, mc_method = mcnemar_test(r_ok1, c_ok1)

    from evaluation.contracts import StatisticalReport

    stats = StatisticalReport(
        num_samples=n,
        top1_wilson_95_low=w1_lo,
        top1_wilson_95_high=w1_hi,
        top5_wilson_95_low=w5_lo,
        top5_wilson_95_high=w5_hi,
        top1_diff_bootstrap_95_low=b1_lo,
        top1_diff_bootstrap_95_high=b1_hi,
        top5_diff_bootstrap_95_low=b5_lo,
        top5_diff_bootstrap_95_high=b5_hi,
        bootstrap_iterations=bootstrap_iterations,
        bootstrap_seed=bootstrap_seed,
        stratified=True,
        mcnemar_b_ref_only=mc_b,
        mcnemar_c_cand_only=mc_c,
        mcnemar_statistic=mc_stat,
        mcnemar_p_value=mc_p,
        mcnemar_method=mc_method,
    )

    speedup: float | None = None
    lat_red: float | None = None
    thr_imp: float | None = None
    vram_red: float | None = None
    if ref_efficiency is not None and cand_efficiency is not None:
        eff_cmp = compute_efficiency_comparison(ref_efficiency, cand_efficiency)
        speedup = eff_cmp["speedup"]
        lat_red = eff_cmp["latency_reduction_pct"]
        thr_imp = eff_cmp["throughput_improvement_pct"]
        vram_red = eff_cmp["vram_reduction_pct"]

    return AgreementReport(
        reference_run_id=reference_run_id,
        candidate_run_id=candidate_run_id,
        paired_sample_count=n,
        reference_top1=ref_top1_acc,
        candidate_top1=cand_top1_acc,
        top1_diff_pp=top1_diff_pp,
        top1_relative_change_pct=top1_rel_pct,
        top1_retention_pct=top1_ret_pct,
        reference_top5=ref_top5_acc,
        candidate_top5=cand_top5_acc,
        top5_diff_pp=top5_diff_pp,
        top5_relative_change_pct=top5_rel_pct,
        top5_retention_pct=top5_ret_pct,
        top1_prediction_agreement=agreement,
        top5_mean_overlap=top5_overlap,
        changed_predictions=changed_count,
        correct_to_incorrect=c2i,
        incorrect_to_correct=i2c,
        incorrect_to_different_incorrect=i2i,
        mean_abs_logit_error=mean_abs_logit_error,
        max_abs_logit_error=max_abs_logit_error,
        mean_cosine_similarity=mean_cosine_similarity,
        policy=policy,
        verdict=verdict,
        verdict_reasons=tuple(reasons),
        speedup=speedup,
        latency_reduction_pct=lat_red,
        throughput_improvement_pct=thr_imp,
        vram_reduction_pct=vram_red,
        statistics=stats,
    )


def compute_batch_logit_errors(
    ref_logits: np.ndarray[Any, Any],
    cand_logits: np.ndarray[Any, Any],
) -> tuple[float, float, float]:
    """Return ``(sum_abs_err, max_abs_err, sum_cosine_sim)`` over one paired batch in FP64."""
    r = ref_logits.astype(np.float64, copy=False)
    c = cand_logits.astype(np.float64, copy=False)
    diff = np.abs(c - r)
    sum_abs = float(np.sum(diff))
    max_abs = float(np.max(diff)) if diff.size > 0 else 0.0
    r_norm = np.linalg.norm(r, axis=1)
    c_norm = np.linalg.norm(c, axis=1)
    denom = r_norm * c_norm
    dots = np.sum(r * c, axis=1)
    cos = np.divide(dots, denom, out=np.ones_like(dots), where=denom > 0.0)
    return sum_abs, max_abs, float(np.sum(cos))


def topk_from_logits(logits: np.ndarray[Any, Any], k: int = 5) -> np.ndarray[Any, Any]:
    """Re-export deterministic Top-K helper for callers computing agreement tables."""
    return deterministic_topk_indices(logits, k=k)
