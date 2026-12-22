"""Pure-NumPy classification, agreement, statistical, calibration, and efficiency metrics."""

from evaluation.metrics.agreement import compare_predictions
from evaluation.metrics.calibration import compute_calibration_metrics
from evaluation.metrics.classification import (
    ClassificationAccumulator,
    compute_classification_metrics,
)
from evaluation.metrics.efficiency import compute_efficiency_comparison, compute_efficiency_metrics
from evaluation.metrics.statistics import (
    mcnemar_test,
    paired_stratified_bootstrap_ci,
    wilson_confidence_interval,
)

__all__ = [
    "ClassificationAccumulator",
    "compare_predictions",
    "compute_calibration_metrics",
    "compute_classification_metrics",
    "compute_efficiency_comparison",
    "compute_efficiency_metrics",
    "mcnemar_test",
    "paired_stratified_bootstrap_ci",
    "wilson_confidence_interval",
]
