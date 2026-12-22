"""InferGrid reusable real-world model accuracy and performance evaluation package.

Note: Evaluation modules are intentionally decoupled from ``engine/`` so the
production inference engine never imports evaluation or dataset dependencies.
"""

from evaluation.config import (
    DEFAULT_CACHE_ROOT,
    DEFAULT_QUALITY_POLICY_V1,
    IMAGENET_V2_MATCHED_FREQ_META,
    PROFILE_SAMPLE_COUNTS,
)
from evaluation.contracts import (
    AgreementReport,
    CalibrationReport,
    ClassificationMetrics,
    DatasetManifest,
    EfficiencyMetrics,
    EvaluationConfig,
    EvaluationProfile,
    EvaluationRunResult,
    PolicyVerdict,
    PreprocessingConfig,
    QualityThresholdPolicy,
    SampleRecord,
    StatisticalReport,
)
from evaluation.scorecard import CategoryScorecard, build_scorecard

__all__ = [
    "DEFAULT_CACHE_ROOT",
    "DEFAULT_QUALITY_POLICY_V1",
    "IMAGENET_V2_MATCHED_FREQ_META",
    "PROFILE_SAMPLE_COUNTS",
    "AgreementReport",
    "CalibrationReport",
    "CategoryScorecard",
    "ClassificationMetrics",
    "DatasetManifest",
    "EfficiencyMetrics",
    "EvaluationConfig",
    "EvaluationProfile",
    "EvaluationRunResult",
    "PolicyVerdict",
    "PreprocessingConfig",
    "QualityThresholdPolicy",
    "SampleRecord",
    "StatisticalReport",
    "build_scorecard",
]
