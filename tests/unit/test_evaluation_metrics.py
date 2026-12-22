"""Comprehensive unit tests for evaluation metrics, agreement, stats, and calibration."""

from __future__ import annotations

import math

import pytest

np = pytest.importorskip("numpy")

from evaluation.config import DEFAULT_QUALITY_POLICY_V1  # noqa: E402
from evaluation.contracts import PolicyVerdict, QualityThresholdPolicy  # noqa: E402
from evaluation.metrics.agreement import (  # noqa: E402
    align_paired_samples,
    compare_predictions,
    compute_batch_logit_errors,
    topk_from_logits,
)
from evaluation.metrics.calibration import compute_calibration_metrics  # noqa: E402
from evaluation.metrics.classification import (  # noqa: E402
    ClassificationAccumulator,
    compute_classification_metrics,
    deterministic_topk_indices,
)
from evaluation.metrics.efficiency import (  # noqa: E402
    compute_efficiency_comparison,
    compute_efficiency_metrics,
)
from evaluation.metrics.statistics import (  # noqa: E402
    mcnemar_test,
    paired_stratified_bootstrap_ci,
    wilson_confidence_interval,
)

pytestmark = pytest.mark.unit


def test_classification_metrics_exact_values_and_confusion_matrix() -> None:
    # 3 classes, 6 samples:
    # label=0: pred 0, 0  (TP=2, FN=0)
    # label=1: pred 1, 0  (TP=1, FN=1)
    # label=2: pred 2, 1  (TP=1, FN=1)
    logits = np.array(
        [
            [5.0, 1.0, 0.0],
            [4.0, 2.0, 1.0],
            [0.0, 5.0, 1.0],
            [3.0, 2.0, 0.5],
            [0.0, 1.0, 4.0],
            [0.0, 3.0, 2.0],
        ],
        dtype=np.float32,
    )
    labels = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    metrics, cm = compute_classification_metrics(logits, labels, num_classes=3)

    assert cm.tolist() == [[2, 0, 0], [1, 1, 0], [0, 1, 1]]
    assert metrics.top1_correct == 4
    assert metrics.top1_incorrect == 2
    assert math.isclose(metrics.top1_accuracy, 4 / 6)
    assert math.isclose(metrics.micro_precision, 4 / 6)
    assert math.isclose(metrics.micro_recall, 4 / 6)
    assert metrics.top5_correct == 6
    assert math.isclose(metrics.top5_accuracy, 1.0)
    # Precision: class0=2/3, class1=1/2, class2=1/1
    assert math.isclose(metrics.per_class_precision[0], 2 / 3)
    assert math.isclose(metrics.per_class_precision[1], 1 / 2)
    assert math.isclose(metrics.per_class_precision[2], 1.0)
    # Recall: class0=1.0, class1=0.5, class2=0.5
    assert math.isclose(metrics.balanced_accuracy, (1.0 + 0.5 + 0.5) / 3.0)
    expected_macro_p = (2 / 3 + 0.5 + 1.0) / 3.0
    assert math.isclose(metrics.macro_precision, expected_macro_p)
    assert metrics.num_classes_present == 3
    assert metrics.num_classes_total == 3


def test_classification_zero_division_and_absent_class_handling() -> None:
    logits = np.array([[5.0, 0.0, 0.0], [4.0, 1.0, 0.0]], dtype=np.float32)
    labels = np.array([0, 1], dtype=np.int64)  # class 2 absent!
    m_present, _ = compute_classification_metrics(
        logits, labels, num_classes=3, include_absent_in_macro=False
    )
    m_all, _ = compute_classification_metrics(
        logits, labels, num_classes=3, include_absent_in_macro=True
    )
    assert m_present.num_classes_present == 2
    assert m_present.absent_classes_included_in_macro is False
    # Class 0: P=0.5, R=1.0, F1=2/3; Class 1: P=0, R=0, F1=0; Class 2: absent
    assert math.isclose(m_present.macro_precision, 0.25)
    assert math.isclose(m_all.macro_precision, 0.5 / 3.0)
    assert m_all.per_class_precision[2] == 0.0


def test_equal_logit_deterministic_tie_breaking() -> None:
    logits = np.array([[1.0, 1.0, 1.0, 1.0, 1.0, 1.0]], dtype=np.float32)
    topk = deterministic_topk_indices(logits, k=5)
    assert topk[0].tolist() == [0, 1, 2, 3, 4]


@pytest.mark.parametrize(
    ("bad_logits", "bad_labels"),
    [
        (np.array([1.0, 2.0]), np.array([0])),  # 1D logits
        (np.array([[1.0, 2.0]]), np.array([[0]])),  # 2D labels
        (np.array([[1.0, 2.0]]), np.array([0, 1])),  # N mismatch
        (np.array([[1.0, 2.0, 3.0]]), np.array([0])),  # C mismatch
        (np.array([[float("nan"), 0.0]]), np.array([0])),  # NaN
        (np.array([[float("inf"), 0.0]]), np.array([0])),  # Inf
        (np.array([[1.0, 0.0]]), np.array([2])),  # label out of range
        (np.array([[1.0, 0.0]]), np.array([-1])),  # negative label
    ],
)
def test_classification_rejects_invalid_inputs(
    bad_logits: np.ndarray, bad_labels: np.ndarray
) -> None:
    acc = ClassificationAccumulator(num_classes=2)
    with pytest.raises(ValueError):
        acc.update(bad_logits, bad_labels)


def test_classification_empty_finalize_rejected() -> None:
    with pytest.raises(ValueError):
        ClassificationAccumulator(num_classes=2).finalize()


def test_paired_sample_alignment_and_agreement_breakdown() -> None:
    # Reordered candidate IDs must still align identically.
    ref_ids = ["s0", "s1", "s2", "s3"]
    cand_ids = ["s3", "s1", "s0", "s2"]
    ri, ci = align_paired_samples(ref_ids, cand_ids)
    assert [ref_ids[i] for i in ri] == [cand_ids[i] for i in ci]

    labels = np.array([0, 1, 2, 3], dtype=np.int64)
    # s0: ref=0(ok), cand=1(wrong) -> C->I
    # s1: ref=0(wrong), cand=1(ok) -> I->C
    # s2: ref=0(wrong), cand=1(wrong, different) -> I->I'
    # s3: ref=3(ok), cand=3(ok) -> match
    ref_top5 = np.array([[0, 1], [0, 2], [0, 2], [3, 0]], dtype=np.int64)
    cand_top5 = np.array([[1, 0], [1, 0], [1, 2], [3, 1]], dtype=np.int64)
    # Reorder cand_top5 to match cand_ids = ["s3", "s1", "s0", "s2"]
    cand_top5_reordered = cand_top5[[3, 1, 0, 2]]

    cmp = compare_predictions(
        reference_run_id="ref",
        candidate_run_id="cand",
        ref_sample_ids=ref_ids,
        cand_sample_ids=cand_ids,
        labels=labels,
        ref_top5=ref_top5,
        cand_top5=cand_top5_reordered,
        policy=QualityThresholdPolicy(policy_version="test_v1", min_samples_for_verdict=4),
        bootstrap_iterations=200,
    )
    assert cmp.correct_to_incorrect == 1
    assert cmp.incorrect_to_correct == 1
    assert cmp.incorrect_to_different_incorrect == 1
    assert cmp.changed_predictions == 3
    assert math.isclose(cmp.top1_prediction_agreement, 0.25)
    assert math.isclose(cmp.top1_diff_pp, 0.0)
    assert cmp.verdict is PolicyVerdict.FAIL  # agreement 25% < 99%

    # Below min_samples_for_verdict -> INCONCLUSIVE
    cmp_inc = compare_predictions(
        reference_run_id="ref",
        candidate_run_id="cand",
        ref_sample_ids=ref_ids,
        cand_sample_ids=cand_ids,
        labels=labels,
        ref_top5=ref_top5,
        cand_top5=ref_top5[[3, 1, 0, 2]],
        policy=DEFAULT_QUALITY_POLICY_V1,
        bootstrap_iterations=50,
    )
    assert cmp_inc.verdict is PolicyVerdict.INCONCLUSIVE

    with pytest.raises(ValueError, match="Duplicate"):
        align_paired_samples(["a", "a"], ["a", "b"])
    with pytest.raises(ValueError, match="mismatch"):
        align_paired_samples(["a", "b"], ["a", "c"])


def test_batch_logit_errors_and_topk_helper() -> None:
    r = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    c = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    s_abs, m_abs, s_cos = compute_batch_logit_errors(r, c)
    assert s_abs == 0.0
    assert m_abs == 0.0
    assert math.isclose(s_cos, 2.0)
    assert topk_from_logits(r, k=2)[0].tolist() == [2, 1]


def test_wilson_bootstrap_and_mcnemar_statistics() -> None:
    lo, hi = wilson_confidence_interval(50, 100)
    assert 0.40 < lo < 0.50 < hi < 0.60
    assert wilson_confidence_interval(0, 10)[0] == 0.0
    assert math.isclose(wilson_confidence_interval(10, 10)[1], 1.0)
    with pytest.raises(ValueError):
        wilson_confidence_interval(-1, 10)
    with pytest.raises(ValueError):
        wilson_confidence_interval(1, 0)

    # Stratified bootstrap on balanced 2-class data
    labels = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    ref_ok = np.array([1, 1, 0, 1, 0, 0], dtype=np.float64)
    cand_ok = np.array([1, 1, 1, 1, 0, 0], dtype=np.float64)
    b_lo, b_hi = paired_stratified_bootstrap_ci(ref_ok, cand_ok, labels, iterations=500, seed=7)
    assert b_lo <= b_hi
    assert (b_lo, b_hi) == paired_stratified_bootstrap_ci(
        ref_ok, cand_ok, labels, iterations=500, seed=7
    )

    # Exact McNemar for small discordant counts (<25)
    b, c, _stat, p_val, method = mcnemar_test(np.array([1, 1, 0]), np.array([1, 0, 0]))
    assert (b, c, method) == (1, 0, "exact_binomial")
    assert math.isclose(p_val, 1.0)

    # Continuity-corrected chi2 for large discordant counts (>=25)
    ref_big = np.array([1] * 30 + [0] * 10)
    cand_big = np.array([0] * 30 + [1] * 10)
    b2, c2, stat2, p2, method2 = mcnemar_test(ref_big, cand_big)
    assert (b2, c2, method2) == (30, 10, "chi2_continuity_corrected")
    assert stat2 > 0.0
    assert p2 < 0.01


def test_calibration_metrics_numerical_stability() -> None:
    # Extreme logits (1000.0) must NOT overflow FP64 log-softmax!
    logits = np.array([[1000.0, 999.0], [0.0, 0.0], [10.0, -10.0]], dtype=np.float32)
    labels = np.array([0, 1, 0], dtype=np.int64)
    cal = compute_calibration_metrics(logits, labels, num_classes=2, num_bins=10)
    assert math.isfinite(cal.negative_log_likelihood)
    assert 0.0 <= cal.expected_calibration_error <= 1.0
    assert 0.0 <= cal.brier_score <= 2.0
    assert len(cal.bins) == 10
    assert sum(b.count for b in cal.bins) == 3

    with pytest.raises(ValueError):
        compute_calibration_metrics(np.array([[float("nan"), 0.0]]), np.array([0]), num_classes=2)


def test_efficiency_metrics_and_comparison() -> None:
    ref = compute_efficiency_metrics(
        model_load_time_s=0.5,
        steady_state_elapsed_s=2.0,
        num_samples=100,
        top1_correct=70,
        batch_size=10,
        timing_method="perf_counter_ns",
        model_only_batch_ms=[20.0] * 10,
        end_to_end_batch_ms=[25.0] * 10,
        data_load_batch_ms=[3.0] * 10,
        preprocess_batch_ms=[2.0] * 10,
        h2d_batch_ms=[0.0] * 10,
        d2h_batch_ms=[0.0] * 10,
        peak_gpu_allocated_mib=400.0,
    )
    cand = compute_efficiency_metrics(
        model_load_time_s=0.5,
        steady_state_elapsed_s=0.5,
        num_samples=100,
        top1_correct=68,
        batch_size=10,
        timing_method="cuda_event",
        model_only_batch_ms=[5.0] * 10,
        end_to_end_batch_ms=[10.0] * 10,
        data_load_batch_ms=[3.0] * 10,
        preprocess_batch_ms=[2.0] * 10,
        h2d_batch_ms=[0.2] * 10,
        d2h_batch_ms=[0.1] * 10,
        peak_gpu_allocated_mib=200.0,
    )
    assert math.isclose(ref.images_per_sec, 50.0)
    assert math.isclose(ref.correct_predictions_per_sec, 35.0)
    cmp = compute_efficiency_comparison(ref, cand)
    assert math.isclose(cmp["speedup"] or 0.0, 4.0)
    assert math.isclose(cmp["latency_reduction_pct"] or 0.0, 75.0)
    assert math.isclose(cmp["throughput_improvement_pct"] or 0.0, 300.0)
    assert math.isclose(cmp["vram_reduction_pct"] or 0.0, 50.0)
