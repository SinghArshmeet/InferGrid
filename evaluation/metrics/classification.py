"""Streaming multiclass classification metrics with deterministic tie handling."""

from __future__ import annotations

from typing import Any

import numpy as np

from evaluation.contracts import ClassificationMetrics


def _validate_logits_and_labels(
    logits: np.ndarray[Any, Any],
    labels: np.ndarray[Any, Any],
    num_classes: int,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    if logits.ndim != 2:
        raise ValueError(f"logits must be 2D [N, C], got shape {logits.shape}")
    if labels.ndim != 1:
        raise ValueError(f"labels must be 1D [N], got shape {labels.shape}")
    if logits.shape[0] != labels.shape[0]:
        raise ValueError(
            f"Sample count mismatch: logits N={logits.shape[0]} vs labels N={labels.shape[0]}"
        )
    if logits.shape[1] != num_classes:
        raise ValueError(
            f"Class dimension mismatch: logits C={logits.shape[1]} vs num_classes={num_classes}"
        )
    if not np.all(np.isfinite(logits)):
        raise ValueError("logits contain NaN or infinity values")
    if labels.size > 0:
        labels_int = labels.astype(np.int64, copy=False)
        if int(labels_int.min()) < 0 or int(labels_int.max()) >= num_classes:
            raise ValueError(
                f"labels out of range [0, {num_classes - 1}]: "
                f"min={int(labels_int.min())}, max={int(labels_int.max())}"
            )
    return logits, labels.astype(np.int64, copy=False)


def deterministic_topk_indices(logits: np.ndarray[Any, Any], k: int) -> np.ndarray[Any, Any]:
    """Return top-k class indices per row with lowest-class-index tie breaking.

    Negating logits and running stable mergesort guarantees that equal logits
    always rank the smaller class index ahead deterministically across platforms.
    """
    k_eff = min(k, int(logits.shape[1]))
    # Double negation avoids unsigned issues; cast to float64 preserves exact FP32/FP16 order.
    order = np.argsort(-logits.astype(np.float64, copy=False), axis=1, kind="mergesort")
    return order[:, :k_eff].astype(np.int64, copy=False)


class ClassificationAccumulator:
    """Streaming accumulator for confusion matrix and Top-K counts without retaining logits."""

    def __init__(self, num_classes: int) -> None:
        if num_classes <= 0:
            raise ValueError(f"num_classes must be positive, got {num_classes}")
        self.num_classes = num_classes
        self.confusion_matrix: np.ndarray[Any, Any] = np.zeros(
            (num_classes, num_classes), dtype=np.int64
        )
        self.num_samples = 0
        self.top1_correct = 0
        self.top5_correct = 0

    def update(self, logits: np.ndarray[Any, Any], labels: np.ndarray[Any, Any]) -> None:
        """Validate and fold one batch of logits and integer labels into running totals."""
        logits_v, labels_v = _validate_logits_and_labels(logits, labels, self.num_classes)
        n = int(labels_v.shape[0])
        if n == 0:
            return
        topk = deterministic_topk_indices(logits_v, k=5)
        preds = topk[:, 0]
        np.add.at(self.confusion_matrix, (labels_v, preds), 1)
        self.top1_correct += int(np.sum(preds == labels_v))
        self.top5_correct += int(np.sum(np.any(topk == labels_v[:, None], axis=1)))
        self.num_samples += n

    def finalize(self, *, include_absent_in_macro: bool = False) -> ClassificationMetrics:
        """Compute exact classification metrics from the accumulated confusion matrix.

        Zero-division policy: ``zero_as_0.0`` (classes with 0 support or 0 predicted
        count yield 0.0 for recall/precision/F1 rather than NaN).
        For incomplete subsets where some classes have zero ground-truth support,
        ``include_absent_in_macro=False`` (default) averages macro metrics over
        present classes only and records both ``num_classes_present`` and
        ``num_classes_total`` explicitly.
        """
        if self.num_samples == 0:
            raise ValueError("Cannot finalize classification metrics with zero samples")

        cm = self.confusion_matrix
        tp = np.diag(cm).astype(np.float64)
        support = cm.sum(axis=1).astype(np.int64)
        pred_count = cm.sum(axis=0).astype(np.float64)
        support_f = support.astype(np.float64)

        per_class_precision = np.divide(
            tp, pred_count, out=np.zeros_like(tp), where=pred_count > 0.0
        )
        per_class_recall = np.divide(tp, support_f, out=np.zeros_like(tp), where=support_f > 0.0)
        denom_f1 = per_class_precision + per_class_recall
        per_class_f1 = np.divide(
            2.0 * per_class_precision * per_class_recall,
            denom_f1,
            out=np.zeros_like(tp),
            where=denom_f1 > 0.0,
        )

        present_mask = support > 0
        num_present = int(np.sum(present_mask))
        macro_mask = (
            np.ones(self.num_classes, dtype=bool) if include_absent_in_macro else present_mask
        )

        macro_precision = (
            float(np.mean(per_class_precision[macro_mask])) if np.any(macro_mask) else 0.0
        )
        macro_recall = float(np.mean(per_class_recall[macro_mask])) if np.any(macro_mask) else 0.0
        macro_f1 = float(np.mean(per_class_f1[macro_mask])) if np.any(macro_mask) else 0.0
        # Balanced accuracy is always the mean recall across classes with ground-truth support.
        balanced_acc = float(np.mean(per_class_recall[present_mask])) if num_present > 0 else 0.0

        total_f = float(self.num_samples)
        weighted_precision = float(np.sum(per_class_precision * support_f) / total_f)
        weighted_recall = float(np.sum(per_class_recall * support_f) / total_f)
        weighted_f1 = float(np.sum(per_class_f1 * support_f) / total_f)

        micro_acc = self.top1_correct / total_f
        top5_acc = self.top5_correct / total_f

        return ClassificationMetrics(
            num_samples=self.num_samples,
            num_classes_total=self.num_classes,
            num_classes_present=num_present,
            absent_classes_included_in_macro=include_absent_in_macro,
            zero_division_policy="zero_as_0.0",
            top1_correct=self.top1_correct,
            top1_incorrect=self.num_samples - self.top1_correct,
            top1_accuracy=float(micro_acc),
            top5_correct=self.top5_correct,
            top5_accuracy=float(top5_acc),
            micro_precision=float(micro_acc),
            macro_precision=macro_precision,
            weighted_precision=weighted_precision,
            micro_recall=float(micro_acc),
            macro_recall=macro_recall,
            weighted_recall=weighted_recall,
            macro_f1=macro_f1,
            weighted_f1=weighted_f1,
            balanced_accuracy=balanced_acc,
            per_class_accuracy=tuple(float(x) for x in per_class_recall),
            per_class_precision=tuple(float(x) for x in per_class_precision),
            per_class_recall=tuple(float(x) for x in per_class_recall),
            per_class_f1=tuple(float(x) for x in per_class_f1),
            per_class_support=tuple(int(x) for x in support),
        )


def compute_classification_metrics(
    logits: np.ndarray[Any, Any],
    labels: np.ndarray[Any, Any],
    num_classes: int,
    *,
    include_absent_in_macro: bool = False,
) -> tuple[ClassificationMetrics, np.ndarray[Any, Any]]:
    """Compute metrics and confusion matrix in one call for in-memory arrays."""
    acc = ClassificationAccumulator(num_classes)
    acc.update(logits, labels)
    return acc.finalize(include_absent_in_macro=include_absent_in_macro), acc.confusion_matrix
