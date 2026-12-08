"""Statistical Significance Protocol (Section 7.3).

Implements:
- 5-fold x 3-seed aggregation (`mean ± std`)
- Paired Wilcoxon signed-rank test across folds + step-down Holm-Bonferroni correction
- Non-parametric 95% Bootstrap confidence intervals
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.stats import wilcoxon


def summarize_repeated_cv(scores: list[float]) -> dict[str, float]:
    """Aggregate metrics across 5 folds x 3 seeds into mean and sample std."""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "std": 0.0, "n_runs": 0.0}
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return {"mean": float(np.mean(arr)), "std": std, "n_runs": float(arr.size)}


def bootstrap_confidence_interval(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_iterations: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Compute non-parametric bootstrap confidence interval for a primary metric."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    n = len(yt)
    point = float(metric_fn(yt, yp))
    if n < 2:
        return {"estimate": point, "ci_lower": point, "ci_upper": point}

    rng = np.random.default_rng(seed)
    boot_vals = np.empty(n_iterations, dtype=np.float64)
    for i in range(n_iterations):
        idx = rng.integers(0, n, size=n)
        boot_vals[i] = metric_fn(yt[idx], yp[idx])

    alpha = 1.0 - confidence
    lo = float(np.quantile(boot_vals, alpha / 2.0))
    hi = float(np.quantile(boot_vals, 1.0 - alpha / 2.0))
    return {"estimate": point, "ci_lower": lo, "ci_upper": hi}


def holm_bonferroni_correction(p_values: dict[str, float]) -> dict[str, float]:
    """Apply step-down Holm-Bonferroni multiple testing correction to a map of p-values."""
    m = len(p_values)
    if m == 0:
        return {}
    sorted_items = sorted(p_values.items(), key=lambda kv: kv[1])
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank_idx, (name, raw_p) in enumerate(sorted_items):
        adj = min(1.0, raw_p * (m - rank_idx))
        running_max = max(running_max, adj)
        adjusted[name] = float(running_max)
    return adjusted


def compare_models_wilcoxon(
    baseline_fold_scores: list[float],
    candidates_fold_scores: dict[str, list[float]],
    alpha: float = 0.05,
) -> list[dict[str, Any]]:
    """Compare multiple candidate models against a baseline across paired CV folds."""
    base = np.asarray(baseline_fold_scores, dtype=np.float64)
    raw_ps: dict[str, float] = {}
    diffs_mean: dict[str, float] = {}

    for name, scores in candidates_fold_scores.items():
        cand = np.asarray(scores, dtype=np.float64)
        if len(cand) != len(base) or len(base) < 2:
            raw_ps[name] = 1.0
            diffs_mean[name] = float(np.mean(cand) - np.mean(base)) if len(cand) else 0.0
            continue
        diff = cand - base
        diffs_mean[name] = float(np.mean(diff))
        if np.allclose(diff, 0.0):
            raw_ps[name] = 1.0
        else:
            try:
                _, pval = wilcoxon(cand, base, zero_method="wilcox", alternative="two-sided")
                raw_ps[name] = float(pval)
            except ValueError:
                raw_ps[name] = 1.0

    adj_ps = holm_bonferroni_correction(raw_ps)
    results: list[dict[str, Any]] = []
    for name in candidates_fold_scores:
        results.append(
            {
                "candidate": name,
                "mean_diff_vs_baseline": diffs_mean[name],
                "p_value_raw": raw_ps[name],
                "p_value_holm": adj_ps[name],
                "significant": bool(adj_ps[name] < alpha),
            }
        )
    return results
