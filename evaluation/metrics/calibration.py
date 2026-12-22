"""Numerically stable confidence and calibration metrics computed in FP64."""

from __future__ import annotations

from typing import Any

import numpy as np

from evaluation.contracts import CalibrationBin, CalibrationReport


def _stable_log_softmax_fp64(logits: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    x = logits.astype(np.float64, copy=False)
    shifted = x - np.max(x, axis=1, keepdims=True)
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    return shifted - log_sum_exp


class CalibrationAccumulator:
    """Streaming FP64 accumulator for NLL, Brier score, and reliability-diagram bins."""

    def __init__(self, num_classes: int, num_bins: int = 15) -> None:
        if num_classes <= 0:
            raise ValueError("num_classes must be positive")
        if num_bins <= 0:
            raise ValueError("num_bins must be positive")
        self.num_classes = num_classes
        self.num_bins = num_bins
        self.bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
        self.bin_counts = np.zeros(num_bins, dtype=np.int64)
        self.bin_conf_sum = np.zeros(num_bins, dtype=np.float64)
        self.bin_acc_sum = np.zeros(num_bins, dtype=np.float64)
        self.nll_sum = 0.0
        self.brier_sum = 0.0
        self.conf_sum = 0.0
        self.correct_sum = 0
        self.num_samples = 0

    def update(self, logits: np.ndarray[Any, Any], labels: np.ndarray[Any, Any]) -> None:
        if logits.shape[0] == 0:
            return
        if not np.all(np.isfinite(logits)):
            raise ValueError("logits contain NaN or infinity values")
        y = labels.astype(np.int64, copy=False)
        log_probs = _stable_log_softmax_fp64(logits)
        probs = np.exp(log_probs)
        n = int(y.shape[0])
        row_idx = np.arange(n)

        # NLL = -mean(log p_y)
        self.nll_sum += float(-np.sum(log_probs[row_idx, y]))
        # Multiclass Brier = mean(sum_c (p_c - 1_{c==y})^2) = mean(sum_c p_c^2 - 2*p_y + 1)
        sum_p2 = np.sum(probs * probs, axis=1)
        p_true = probs[row_idx, y]
        self.brier_sum += float(np.sum(sum_p2 - 2.0 * p_true + 1.0))

        # Top-1 confidence and correctness using deterministic lowest-index tie break.
        preds = np.argmax(logits.astype(np.float64, copy=False), axis=1)
        confs = probs[row_idx, preds]
        correct = (preds == y).astype(np.float64)

        self.conf_sum += float(np.sum(confs))
        self.correct_sum += int(np.sum(correct))
        self.num_samples += n

        # Equal-width bins: [0, 1/M], (1/M, 2/M], ..., ((M-1)/M, 1].
        bin_ids = np.clip((confs * self.num_bins).astype(np.int64), 0, self.num_bins - 1)
        np.add.at(self.bin_counts, bin_ids, 1)
        np.add.at(self.bin_conf_sum, bin_ids, confs)
        np.add.at(self.bin_acc_sum, bin_ids, correct)

    def finalize(self) -> CalibrationReport:
        if self.num_samples == 0:
            raise ValueError("Cannot finalize calibration metrics with zero samples")
        total = float(self.num_samples)
        bins: list[CalibrationBin] = []
        ece = 0.0
        for i in range(self.num_bins):
            cnt = int(self.bin_counts[i])
            if cnt > 0:
                avg_c = float(self.bin_conf_sum[i] / cnt)
                avg_a = float(self.bin_acc_sum[i] / cnt)
                gap = abs(avg_a - avg_c)
                ece += (cnt / total) * gap
            else:
                avg_c = 0.0
                avg_a = 0.0
                gap = 0.0
            bins.append(
                CalibrationBin(
                    bin_index=i,
                    lower_bound=float(self.bin_edges[i]),
                    upper_bound=float(self.bin_edges[i + 1]),
                    count=cnt,
                    avg_confidence=avg_c,
                    avg_accuracy=avg_a,
                    abs_gap=gap,
                )
            )
        return CalibrationReport(
            num_samples=self.num_samples,
            num_bins=self.num_bins,
            binning_scheme="equal_width_top1_confidence",
            mean_confidence=float(self.conf_sum / total),
            accuracy=float(self.correct_sum / total),
            negative_log_likelihood=float(self.nll_sum / total),
            expected_calibration_error=float(ece),
            brier_score=float(self.brier_sum / total),
            bins=tuple(bins),
        )


def compute_calibration_metrics(
    logits: np.ndarray[Any, Any],
    labels: np.ndarray[Any, Any],
    num_classes: int,
    *,
    num_bins: int = 15,
) -> CalibrationReport:
    """Compute calibration metrics in one call for in-memory logits."""
    acc = CalibrationAccumulator(num_classes=num_classes, num_bins=num_bins)
    acc.update(logits, labels)
    return acc.finalize()
