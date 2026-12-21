"""Unit tests for Phase 2.5 combined-tolerance diagnostic validation."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from benchmarks.config import Precision  # noqa: E402
from benchmarks.validation_audit import (  # noqa: E402
    CombinedTolerance,
    evaluate_combined_tolerance,
    trace_top5_mismatches,
)


@pytest.mark.unit
def test_exact_zeros_and_near_zero_values() -> None:
    ref = torch.tensor([[0.0, 1e-7, 1e-5, -1e-4, 2.0, -5.0]], dtype=torch.float32)
    cand = torch.tensor([[0.0, 1.5e-3, 1e-5, -2e-4, 2.005, -5.01]], dtype=torch.float32)

    report = evaluate_combined_tolerance(
        ref,
        cand,
        model_name="synthetic",
        batch_size=1,
        seed=0,
        candidate_precision=Precision.FP16,
        candidate_label="synthetic_fp16",
    )
    # Near-zero element causes huge relative error (fails original strict max_rel_tol=0.1)
    assert report.original_strict_passed is False
    assert report.worst_rel_element.class_index == 1
    assert report.max_rel_error > 100.0
    # Combined tolerance atol=1e-2, rtol=1e-2 passes cleanly because |diff| <= atol + rtol*|ref|
    assert report.combined_passed is True
    assert report.assert_close_passed is True
    assert report.failing_elements == 0
    assert report.nan_count == 0
    assert report.inf_count == 0


@pytest.mark.unit
def test_tolerance_boundaries_exact() -> None:
    tol = CombinedTolerance(
        policy_version="boundary_test",
        atol=0.01,
        rtol=0.1,
        rationale="Unit test boundary check.",
    )
    # ref=1.0 -> allowed = 0.01 + 0.1*1.0 = 0.11
    ref = torch.tensor([[1.0, 1.0]], dtype=torch.float32)
    inside = torch.tensor([[1.109, 0.891]], dtype=torch.float32)
    outside = torch.tensor([[1.12, 1.0]], dtype=torch.float32)

    ok_rep = evaluate_combined_tolerance(
        ref,
        inside,
        model_name="boundary",
        batch_size=1,
        seed=0,
        candidate_precision=Precision.FP32,
        candidate_label="inside",
        tolerance=tol,
    )
    assert ok_rep.combined_passed is True
    assert ok_rep.failing_elements == 0

    fail_rep = evaluate_combined_tolerance(
        ref,
        outside,
        model_name="boundary",
        batch_size=1,
        seed=0,
        candidate_precision=Precision.FP32,
        candidate_label="outside",
        tolerance=tol,
    )
    assert fail_rep.combined_passed is False
    assert fail_rep.assert_close_passed is False
    assert fail_rep.failing_elements == 1
    assert fail_rep.failing_sample_indices == [0]
    assert fail_rep.worst_violations[0].class_index == 0


@pytest.mark.unit
def test_large_values_nan_and_inf_detected() -> None:
    ref = torch.tensor([[1000.0, -500.0, 1.0, 2.0]], dtype=torch.float32)
    cand_large_ok = torch.tensor([[1005.0, -502.0, 1.0, 2.0]], dtype=torch.float32)
    rep_ok = evaluate_combined_tolerance(
        ref,
        cand_large_ok,
        model_name="large",
        batch_size=1,
        seed=0,
        candidate_precision=Precision.FP16,
        candidate_label="large_ok",
    )
    assert rep_ok.combined_passed is True

    cand_nan = torch.tensor([[1000.0, float("nan"), 1.0, 2.0]], dtype=torch.float32)
    rep_nan = evaluate_combined_tolerance(
        ref,
        cand_nan,
        model_name="nan",
        batch_size=1,
        seed=0,
        candidate_precision=Precision.FP32,
        candidate_label="with_nan",
    )
    assert rep_nan.combined_passed is False
    assert rep_nan.assert_close_passed is False
    assert rep_nan.nan_count == 1
    assert rep_nan.failing_elements == 1

    cand_inf = torch.tensor([[1000.0, float("inf"), 1.0, 2.0]], dtype=torch.float32)
    rep_inf = evaluate_combined_tolerance(
        ref,
        cand_inf,
        model_name="inf",
        batch_size=1,
        seed=0,
        candidate_precision=Precision.FP32,
        candidate_label="with_inf",
    )
    assert rep_inf.combined_passed is False
    assert rep_inf.inf_count == 1
    assert rep_inf.failing_elements == 1


@pytest.mark.unit
def test_magnitude_bins_cover_all_elements() -> None:
    ref = torch.tensor(
        [[0.0, 5e-6, 5e-4, 5e-3, 5e-2, 5e-1, 5.0]],
        dtype=torch.float32,
    )
    cand = ref.clone()
    rep = evaluate_combined_tolerance(
        ref,
        cand,
        model_name="bins",
        batch_size=1,
        seed=0,
        candidate_precision=Precision.FP32,
        candidate_label="exact",
    )
    assert len(rep.magnitude_bins) == 7
    assert sum(b.count for b in rep.magnitude_bins) == ref.numel()
    assert all(b.count == 1 for b in rep.magnitude_bins)


@pytest.mark.unit
def test_trace_top5_mismatches_detects_near_tie_flip() -> None:
    # Two samples: sample 0 matches; sample 1 flips rank 5 & 6 by 1e-5.
    ref = torch.tensor(
        [
            [10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 1.0, 0.0],
            [10.0, 9.0, 8.0, 7.0, 5.000005, 5.000000, 1.0, 0.0],
        ],
        dtype=torch.float32,
    )
    cand = torch.tensor(
        [
            [10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 1.0, 0.0],
            [10.0, 9.0, 8.0, 7.0, 5.000000, 5.000006, 1.0, 0.0],
        ],
        dtype=torch.float32,
    )
    mismatches = trace_top5_mismatches(ref, cand, k_display=8)
    assert len(mismatches) == 1
    m = mismatches[0]
    assert m.sample_index == 1
    assert m.missing_from_cuda_top5 == [4]
    assert m.added_in_cuda_top5 == [5]
    # float32 ULP at magnitude 5.0 is 2^-21 ~= 4.768e-7, so 5.000005 - 5.0 ~= 4.768e-6.
    assert m.cpu_rank5_rank6_margin == pytest.approx(5e-6, abs=5e-7)
    assert m.cuda_rank5_rank6_margin == pytest.approx(6e-6, abs=5e-7)
