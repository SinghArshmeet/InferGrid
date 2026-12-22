"""Categorized metrics aggregation interface for future InferGrid dashboards.

IMPORTANT: This module intentionally does NOT compute an arbitrary composite
overall percentage score. Weighting, normalization targets, and missing-data
rules must be defined explicitly before any composite index is introduced.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from evaluation.contracts import AgreementReport, EvaluationRunResult


@dataclass(frozen=True)
class CategoryScorecard:
    """Separate, non-aggregated evaluation categories for dashboard consumption."""

    run_id: str
    model_name: str
    backend: str
    device: str
    precision: str
    profile: str
    classification_quality: dict[str, Any]
    accuracy_preservation: dict[str, Any] | None
    inference_performance: dict[str, Any]
    resource_efficiency: dict[str, Any]
    reliability: dict[str, Any]
    deployment_performance: dict[str, Any] | None
    composite_score_defined: bool = False
    composite_score_note: str = (
        "No composite overall score is computed; normalization targets, category weights, "
        "and missing-data rules are deferred to dashboard design."
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_scorecard(
    run: EvaluationRunResult,
    *,
    comparison: AgreementReport | None = None,
    deployment_performance: dict[str, Any] | None = None,
) -> CategoryScorecard:
    """Project an evaluation run into clean, unmerged dashboard categories."""
    classification_quality = {
        "top1_accuracy": run.classification.top1_accuracy,
        "top5_accuracy": run.classification.top5_accuracy,
        "macro_f1": run.classification.macro_f1,
        "weighted_f1": run.classification.weighted_f1,
        "balanced_accuracy": run.classification.balanced_accuracy,
        "expected_calibration_error": run.calibration.expected_calibration_error,
        "negative_log_likelihood": run.calibration.negative_log_likelihood,
        "brier_score": run.calibration.brier_score,
        "sample_count": run.classification.num_samples,
        "top1_wilson_95_ci": [
            run.statistics.top1_wilson_95_low,
            run.statistics.top1_wilson_95_high,
        ],
    }

    accuracy_preservation: dict[str, Any] | None = None
    if comparison is not None:
        accuracy_preservation = {
            "reference_run_id": comparison.reference_run_id,
            "top1_diff_pp": comparison.top1_diff_pp,
            "top5_diff_pp": comparison.top5_diff_pp,
            "top1_retention_pct": comparison.top1_retention_pct,
            "top1_prediction_agreement": comparison.top1_prediction_agreement,
            "top5_mean_overlap": comparison.top5_mean_overlap,
            "mean_cosine_similarity": comparison.mean_cosine_similarity,
            "verdict": comparison.verdict.value,
            "policy_version": comparison.policy.policy_version,
        }

    inference_performance = {
        "images_per_sec": run.efficiency.images_per_sec,
        "correct_predictions_per_sec": run.efficiency.correct_predictions_per_sec,
        "model_only_p50_ms": run.efficiency.model_only_p50_ms,
        "model_only_p95_ms": run.efficiency.model_only_p95_ms,
        "model_only_p99_ms": run.efficiency.model_only_p99_ms,
        "end_to_end_p50_ms": run.efficiency.end_to_end_p50_ms,
        "end_to_end_p95_ms": run.efficiency.end_to_end_p95_ms,
        "end_to_end_p99_ms": run.efficiency.end_to_end_p99_ms,
        "model_load_time_s": run.efficiency.model_load_time_s,
    }

    resource_efficiency = {
        "peak_gpu_allocated_mib": run.efficiency.peak_gpu_allocated_mib,
        "peak_gpu_reserved_mib": run.efficiency.peak_gpu_reserved_mib,
        "mean_cpu_util_pct": run.efficiency.mean_cpu_util_pct,
        "mean_gpu_util_pct": run.efficiency.mean_gpu_util_pct,
        "speedup_vs_reference": comparison.speedup if comparison else None,
        "vram_reduction_pct_vs_reference": (comparison.vram_reduction_pct if comparison else None),
    }

    reliability = {
        "run_status": run.status,
        "research_diagnostic_only": run.config.research_diagnostic_only,
        "deployment_eligibility_note": run.deployment_eligibility_note,
        "corrupted_dataset_files": len(run.dataset_summary.get("corrupted_files", ())),
        "note": (
            "Passing tests and code coverage measure software engineering checks, "
            "not model accuracy or production reliability."
        ),
    }

    return CategoryScorecard(
        run_id=run.run_id,
        model_name=run.config.model_name,
        backend=run.config.backend,
        device=run.config.device,
        precision=run.config.precision,
        profile=run.config.profile.value,
        classification_quality=classification_quality,
        accuracy_preservation=accuracy_preservation,
        inference_performance=inference_performance,
        resource_efficiency=resource_efficiency,
        reliability=reliability,
        deployment_performance=deployment_performance,
    )
