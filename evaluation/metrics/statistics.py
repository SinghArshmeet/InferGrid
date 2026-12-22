"""Statistical uncertainty metrics: Wilson CI, paired stratified bootstrap, McNemar test."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def wilson_confidence_interval(
    successes: int,
    trials: int,
    *,
    z: float = 1.959963984540054,
) -> tuple[float, float]:
    """Compute the two-sided Wilson score confidence interval (default 95%)."""
    if trials <= 0:
        raise ValueError("trials must be positive")
    if successes < 0 or successes > trials:
        raise ValueError(f"successes ({successes}) must be in [0, {trials}]")
    n = float(trials)
    p = float(successes) / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def paired_stratified_bootstrap_ci(
    ref_correct: np.ndarray[Any, Any],
    cand_correct: np.ndarray[Any, Any],
    labels: np.ndarray[Any, Any],
    *,
    iterations: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Paired bootstrap CI for ``mean(cand_correct - ref_correct)`` stratified by class.

    Stratified resampling preserves the exact per-class sample balance (e.g.
    10 images/class in ImageNetV2 MatchedFrequency) in every replicate.
    """
    n = int(labels.shape[0])
    if n == 0 or iterations <= 0:
        return 0.0, 0.0
    diffs = cand_correct.astype(np.float64) - ref_correct.astype(np.float64)
    rng = np.random.default_rng(seed)

    # Group indices by class label for fast stratified resampling.
    unique_classes, inverse = np.unique(labels, return_inverse=True)
    class_groups: list[np.ndarray[Any, Any]] = [
        diffs[inverse == ci] for ci in range(int(unique_classes.shape[0]))
    ]

    # Fast path when all classes have identical size (e.g. ImageNetV2 FULL=10, QUICK=1).
    sizes = {int(g.shape[0]) for g in class_groups}
    boot_means = np.empty(iterations, dtype=np.float64)
    if len(sizes) == 1:
        k = next(iter(sizes))
        mat = np.stack(class_groups, axis=0)  # [C, k]
        c_count = int(mat.shape[0])
        if k == 1:
            # With 1 sample/class, within-class resampling is constant; fall back to paired.
            for b in range(iterations):
                idx = rng.integers(0, n, size=n)
                boot_means[b] = float(np.mean(diffs[idx]))
        else:
            row_idx = np.arange(c_count)[:, None]
            for b in range(iterations):
                col_idx = rng.integers(0, k, size=(c_count, k))
                boot_means[b] = float(np.mean(mat[row_idx, col_idx]))
    else:
        for b in range(iterations):
            total = 0.0
            for g in class_groups:
                m = int(g.shape[0])
                total += float(np.sum(g[rng.integers(0, m, size=m)]))
            boot_means[b] = total / float(n)

    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return lo, hi


def _exact_mcnemar_two_sided_p(b: int, c: int) -> float:
    """Exact two-sided binomial test p-value for McNemar discordant pairs (p=0.5)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum binomial probabilities in log space for numerical stability at large n.
    log_half_n = -n * math.log(2.0)
    log_n_fact = math.lgamma(n + 1)
    prob = 0.0
    for i in range(k + 1):
        log_pmf = log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
        prob += math.exp(log_pmf)
    return min(1.0, 2.0 * prob)


def mcnemar_test(
    ref_correct: np.ndarray[Any, Any],
    cand_correct: np.ndarray[Any, Any],
) -> tuple[int, int, float, float, str]:
    """Compute McNemar contingency counts ``(b, c)``, statistic, p-value, and method.

    Uses exact two-sided binomial test when ``b + c < 25`` and Edwards'
    continuity-corrected chi-square approximation otherwise.
    """
    r = ref_correct.astype(bool, copy=False)
    c_arr = cand_correct.astype(bool, copy=False)
    b = int(np.sum(r & (~c_arr)))  # ref correct, cand incorrect
    c = int(np.sum((~r) & c_arr))  # ref incorrect, cand correct
    discordant = b + c
    if discordant == 0:
        return b, c, 0.0, 1.0, "exact_binomial"
    if discordant < 25:
        return b, c, float(min(b, c)), _exact_mcnemar_two_sided_p(b, c), "exact_binomial"
    stat = ((abs(b - c) - 1.0) ** 2) / float(discordant)
    # Complementary error function gives exact 1-df chi-square survival function.
    p_val = math.erfc(math.sqrt(stat / 2.0))
    return b, c, float(stat), float(p_val), "chi2_continuity_corrected"
