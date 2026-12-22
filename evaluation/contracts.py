"""Immutable typed contracts for real-world model evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any


class EvaluationProfile(StrEnum):
    """Standard deterministic sample-count evaluation profiles."""

    SMOKE = "smoke"
    QUICK = "quick"
    FULL = "full"


class PolicyVerdict(StrEnum):
    """Evaluation policy outcome kept separate from deployment eligibility."""

    PASS = "pass"  # noqa: S105
    FAIL = "fail"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True)
class PreprocessingConfig:
    """Exact image preprocessing specification bound to a pretrained weight enum."""

    weight_enum: str
    weight_url: str
    weight_sha256: str | None
    resize_size: tuple[int, ...]
    crop_size: tuple[int, ...]
    rgb_conversion: bool
    mean: tuple[float, ...]
    std: tuple[float, ...]
    interpolation: str
    input_resolution: tuple[int, int]
    tensor_dtype: str
    tensor_layout: str = "NCHW"
    normalize_in_adapter: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SampleRecord:
    """One labeled evaluation sample with stable deterministic identifier."""

    sample_id: str
    relative_path: str
    label: int
    class_name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DatasetManifest:
    """Verified provenance and integrity manifest for a labeled evaluation dataset."""

    dataset_name: str
    variant: str
    source_url: str
    source_revision: str
    license_note: str
    dataset_root: str
    num_classes: int
    total_samples: int
    expected_samples: int | None
    expected_per_class: int | None
    archive_sha256_local: str | None
    archive_sha256_published: str | None
    manifest_sha256: str
    class_counts: dict[str, int]
    corrupted_files: tuple[str, ...]
    mapping_verification: str
    created_at_utc: str
    samples: tuple[SampleRecord, ...] = field(default_factory=tuple)

    def to_summary_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("samples", None)
        return d

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class QualityThresholdPolicy:
    """Versioned provisional thresholds for accuracy-preservation evaluation.

    These thresholds govern research-only accuracy evaluation reports and NEVER
    overwrite InferGrid's production deployment precision eligibility policy.
    """

    policy_version: str
    max_top1_drop_pp: float = 1.0
    max_top5_drop_pp: float = 0.5
    min_top1_agreement: float = 0.99
    min_samples_for_verdict: int = 100

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EvaluationConfig:
    """Complete immutable configuration describing one evaluation run."""

    run_id: str
    model_name: str
    backend: str
    device: str
    precision: str
    batch_size: int
    profile: EvaluationProfile
    seed: int
    dataset_name: str
    dataset_variant: str
    num_classes: int
    max_samples: int | None = None
    warmup_batches: int = 2
    calibration_bins: int = 15
    bootstrap_iterations: int = 1000
    bootstrap_seed: int = 42
    allow_tf32: bool = False
    research_diagnostic_only: bool = False
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["profile"] = self.profile.value
        return d


@dataclass(frozen=True)
class ClassificationMetrics:
    """Comprehensive multiclass classification metrics."""

    num_samples: int
    num_classes_total: int
    num_classes_present: int
    absent_classes_included_in_macro: bool
    zero_division_policy: str
    top1_correct: int
    top1_incorrect: int
    top1_accuracy: float
    top5_correct: int
    top5_accuracy: float
    micro_precision: float
    macro_precision: float
    weighted_precision: float
    micro_recall: float
    macro_recall: float
    weighted_recall: float
    macro_f1: float
    weighted_f1: float
    balanced_accuracy: float
    per_class_accuracy: tuple[float, ...]
    per_class_precision: tuple[float, ...]
    per_class_recall: tuple[float, ...]
    per_class_f1: tuple[float, ...]
    per_class_support: tuple[int, ...]

    def to_summary_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for key in (
            "per_class_accuracy",
            "per_class_precision",
            "per_class_recall",
            "per_class_f1",
            "per_class_support",
        ):
            d.pop(key, None)
        return d


@dataclass(frozen=True)
class CalibrationBin:
    """Single bin of a reliability diagram."""

    bin_index: int
    lower_bound: float
    upper_bound: float
    count: int
    avg_confidence: float
    avg_accuracy: float
    abs_gap: float


@dataclass(frozen=True)
class CalibrationReport:
    """Calibration metrics computed in FP64 with stable softmax/log-softmax."""

    num_samples: int
    num_bins: int
    binning_scheme: str
    mean_confidence: float
    accuracy: float
    negative_log_likelihood: float
    expected_calibration_error: float
    brier_score: float
    bins: tuple[CalibrationBin, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EfficiencyMetrics:
    """Timing, throughput, and memory metrics for an evaluation run."""

    model_load_time_s: float
    steady_state_elapsed_s: float
    num_samples: int
    batch_size: int
    timing_method: str
    images_per_sec: float
    correct_predictions_per_sec: float
    model_only_p50_ms: float
    model_only_p95_ms: float
    model_only_p99_ms: float
    model_only_mean_ms: float
    end_to_end_p50_ms: float
    end_to_end_p95_ms: float
    end_to_end_p99_ms: float
    end_to_end_mean_ms: float
    mean_data_load_ms: float
    mean_preprocess_ms: float
    mean_h2d_ms: float
    mean_d2h_ms: float
    peak_gpu_allocated_mib: float | None = None
    peak_gpu_reserved_mib: float | None = None
    mean_cpu_util_pct: float | None = None
    mean_gpu_util_pct: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StatisticalReport:
    """Uncertainty quantification for accuracy and paired differences."""

    num_samples: int
    top1_wilson_95_low: float
    top1_wilson_95_high: float
    top5_wilson_95_low: float
    top5_wilson_95_high: float
    top1_diff_bootstrap_95_low: float | None = None
    top1_diff_bootstrap_95_high: float | None = None
    top5_diff_bootstrap_95_low: float | None = None
    top5_diff_bootstrap_95_high: float | None = None
    bootstrap_iterations: int = 0
    bootstrap_seed: int | None = None
    stratified: bool = False
    mcnemar_b_ref_only: int | None = None
    mcnemar_c_cand_only: int | None = None
    mcnemar_statistic: float | None = None
    mcnemar_p_value: float | None = None
    mcnemar_method: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AgreementReport:
    """Paired accuracy-preservation and numerical-agreement comparison vs reference."""

    reference_run_id: str
    candidate_run_id: str
    paired_sample_count: int
    reference_top1: float
    candidate_top1: float
    top1_diff_pp: float
    top1_relative_change_pct: float
    top1_retention_pct: float
    reference_top5: float
    candidate_top5: float
    top5_diff_pp: float
    top5_relative_change_pct: float
    top5_retention_pct: float
    top1_prediction_agreement: float
    top5_mean_overlap: float
    changed_predictions: int
    correct_to_incorrect: int
    incorrect_to_correct: int
    incorrect_to_different_incorrect: int
    mean_abs_logit_error: float
    max_abs_logit_error: float
    mean_cosine_similarity: float
    policy: QualityThresholdPolicy
    verdict: PolicyVerdict
    verdict_reasons: tuple[str, ...]
    speedup: float | None = None
    latency_reduction_pct: float | None = None
    throughput_improvement_pct: float | None = None
    vram_reduction_pct: float | None = None
    statistics: StatisticalReport | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["verdict"] = self.verdict.value
        return d


@dataclass(frozen=True)
class EvaluationRunResult:
    """Complete self-contained summary of one completed evaluation run."""

    run_id: str
    status: str
    timestamp_utc: str
    git_revision: str
    config: EvaluationConfig
    preprocessing: PreprocessingConfig
    dataset_summary: dict[str, Any]
    hardware: dict[str, Any]
    backend_version: str
    classification: ClassificationMetrics
    calibration: CalibrationReport
    efficiency: EfficiencyMetrics
    statistics: StatisticalReport
    deployment_eligibility_note: str
    run_dir: str

    def to_metrics_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "status": self.status,
            "timestamp_utc": self.timestamp_utc,
            "git_revision": self.git_revision,
            "backend_version": self.backend_version,
            "deployment_eligibility_note": self.deployment_eligibility_note,
            "classification": self.classification.to_summary_dict(),
            "calibration": self.calibration.to_dict(),
            "efficiency": self.efficiency.to_dict(),
            "statistics": self.statistics.to_dict(),
        }
