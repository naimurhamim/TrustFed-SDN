"""Statistical hypothesis testing, bootstrap confidence intervals, and multiple-testing control."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.stats import rankdata, wilcoxon


def paired_wilcoxon_with_ci(
    values_a: Sequence[float],
    values_b: Sequence[float],
    *,
    n_bootstrap: int = 10000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired Wilcoxon signed-rank test, bootstrap CI, and paired effect sizes.

    Parameters
    ----------
    values_a, values_b:
        Equal-length paired observations (for example, per-seed macro-F1 percentages).
    n_bootstrap:
        Number of paired bootstrap resamples for the percentile confidence interval of
        ``mean(values_a - values_b)``.
    ci_level:
        Confidence level in ``(0, 1)`` (defaults to ``0.95``).
    seed:
        Deterministic RNG seed for bootstrap resampling.
    """
    if not 0.0 < float(ci_level) < 1.0:
        raise ValueError(f"ci_level must be in (0, 1), got {ci_level}.")
    if int(n_bootstrap) < 100:
        raise ValueError(f"n_bootstrap must be >= 100, got {n_bootstrap}.")

    arr_a = np.asarray(list(values_a), dtype=np.float64)
    arr_b = np.asarray(list(values_b), dtype=np.float64)
    if arr_a.ndim != 1 or arr_b.ndim != 1 or arr_a.shape != arr_b.shape:
        raise ValueError(f"Mismatched 1-D vector shapes: {arr_a.shape} vs {arr_b.shape}.")
    n = int(arr_a.shape[0])
    if n < 2:
        raise ValueError(f"At least 2 paired observations are required, got {n}.")

    diffs = arr_a - arr_b
    mean_diff = float(np.mean(diffs))
    std_diff_pop = float(np.std(diffs, ddof=0))
    std_diff_sample = float(np.std(diffs, ddof=1))

    if np.allclose(diffs, 0.0):
        stat = 0.0
        pval = 1.0
        rank_biserial = 0.0
    else:
        res = wilcoxon(diffs, zero_method="zsplit", alternative="two-sided")
        stat = float(res.statistic)
        pval = float(res.pvalue)

        nz_mask = np.abs(diffs) > 0.0
        nz_diffs = diffs[nz_mask]
        ranks = rankdata(np.abs(nz_diffs), method="average")
        w_pos = float(np.sum(ranks[nz_diffs > 0.0]))
        w_neg = float(np.sum(ranks[nz_diffs < 0.0]))
        denom = w_pos + w_neg
        rank_biserial = float((w_pos - w_neg) / denom) if denom > 0.0 else 0.0

    cohens_d = float(mean_diff / std_diff_sample) if std_diff_sample > 1e-12 else 0.0

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_bootstrap), n))
    boot_means = np.mean(diffs[idx], axis=1)
    alpha = (1.0 - float(ci_level)) * 0.5
    ci_low, ci_high = np.percentile(boot_means, [alpha * 100.0, (1.0 - alpha) * 100.0])

    return {
        "n_pairs": n,
        "mean_a": float(np.mean(arr_a)),
        "std_a": float(np.std(arr_a, ddof=0)),
        "mean_b": float(np.mean(arr_b)),
        "std_b": float(np.std(arr_b, ddof=0)),
        "mean_diff": mean_diff,
        "std_diff": std_diff_pop,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "cohens_d": cohens_d,
        "rank_biserial_r": rank_biserial,
        "wilcoxon_stat": stat,
        "p_value": pval,
        "significant_p05": bool(pval < 0.05),
        "wins_a_gt_b": int(np.sum(diffs > 0.0)),
    }


def holm_bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
    """Apply step-down Holm-Bonferroni family-wise error correction."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda pair: pair[1])
    adjusted = [1.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        scaled = (m - rank) * max(0.0, min(1.0, p_val))
        running_max = max(running_max, min(1.0, scaled))
        adjusted[orig_idx] = running_max
    return adjusted
