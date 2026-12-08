"""Multi-dimensional Evaluation Metrics (Section 6.3 & Section 8).

Covers:
- Accuracy: RMSE, MAE, R2, Spearman, Binary F1 / ROC-AUC / PR-AUC, Multiclass Macro-F1 / QWK, NDCG@k
- Calibration: Brier Score, Expected Calibration Error (ECE)
- Business Utility: Precision@top_10%, Lift@top_10%
- System Latency: Inference p50 and p95 in milliseconds
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.stats import spearmanr


def compute_regression_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, top_frac: float = 0.10
) -> dict[str, float]:
    """Compute core regression and top-decile hit discovery utility metrics."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    err = yp - yt

    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

    if len(yt) > 2 and np.std(yt) > 1e-12 and np.std(yp) > 1e-12:
        corr, _ = spearmanr(yt, yp)
        spearman = 0.0 if np.isnan(corr) else float(corr)
    else:
        spearman = 0.0

    # Utility: Precision@top_10% and Lift over random selection
    k = max(1, int(round(len(yt) * top_frac)))
    true_top_threshold = float(np.quantile(yt, 1.0 - top_frac))
    actual_positives = yt >= true_top_threshold
    base_rate = float(np.mean(actual_positives))
    top_pred_idx = np.argsort(-yp)[:k]
    prec_at_top = float(np.mean(actual_positives[top_pred_idx]))
    lift_at_top = prec_at_top / base_rate if base_rate > 1e-12 else 1.0

    return {
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "spearman": spearman,
        "precision_at_top10pct": prec_at_top,
        "lift_at_top10pct": lift_at_top,
    }


def compute_binary_classification_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5, n_bins: int = 10
) -> dict[str, float]:
    """Compute F1, ROC-AUC, PR-AUC, Brier Score, and Expected Calibration Error (ECE)."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    pred_cls = (yp >= threshold).astype(np.int64)

    tp = int(np.sum((pred_cls == 1) & (yt == 1)))
    fp = int(np.sum((pred_cls == 1) & (yt == 0)))
    fn = int(np.sum((pred_cls == 0) & (yt == 1)))
    f1 = (2.0 * tp) / max(2 * tp + fp + fn, 1)

    # Exact rank-based ROC-AUC & trapezoidal PR-AUC
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos > 0 and n_neg > 0:
        order = np.argsort(-yp)
        yt_sorted = yt[order]
        tps = np.cumsum(yt_sorted == 1)
        fps = np.cumsum(yt_sorted == 0)
        tpr = np.concatenate([[0.0], tps / n_pos, [1.0]])
        fpr = np.concatenate([[0.0], fps / n_neg, [1.0]])
        roc_auc = float(np.trapezoid(tpr, fpr))

        precisions = tps / np.maximum(tps + fps, 1)
        recalls = tps / n_pos
        pr_auc = float(
            np.trapezoid(
                np.concatenate([[1.0], precisions]),
                np.concatenate([[0.0], recalls]),
            )
        )
    else:
        roc_auc = 0.5
        pr_auc = float(np.mean(yt))

    brier = float(np.mean((yp - yt) ** 2))

    # Expected Calibration Error (ECE)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        if b == n_bins - 1:
            mask = (yp >= bin_edges[b]) & (yp <= bin_edges[b + 1])
        else:
            mask = (yp >= bin_edges[b]) & (yp < bin_edges[b + 1])
        if np.any(mask):
            acc = float(np.mean(yt[mask]))
            conf = float(np.mean(yp[mask]))
            ece += (np.sum(mask) / len(yt)) * abs(acc - conf)

    return {
        "f1": float(f1),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier_score": brier,
        "ece": float(ece),
    }


def compute_multiclass_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 5
) -> dict[str, float]:
    """Compute Macro-F1 and Quadratic Weighted Kappa (QWK) for 5-tier popularity."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)

    f1s: list[float] = []
    conf_mat = np.zeros((n_classes, n_classes), dtype=np.float64)
    for t, p in zip(yt, yp, strict=False):
        if 0 <= t < n_classes and 0 <= p < n_classes:
            conf_mat[t, p] += 1.0

    for c in range(n_classes):
        tp = conf_mat[c, c]
        fp = conf_mat[:, c].sum() - tp
        fn = conf_mat[c, :].sum() - tp
        denom = 2.0 * tp + fp + fn
        if conf_mat[c, :].sum() > 0 or conf_mat[:, c].sum() > 0:
            f1s.append(float(2.0 * tp / denom) if denom > 0 else 0.0)

    macro_f1 = float(np.mean(f1s)) if f1s else 0.0

    # Quadratic Weighted Kappa
    hist_true = conf_mat.sum(axis=1)
    hist_pred = conf_mat.sum(axis=0)
    total = max(conf_mat.sum(), 1.0)
    expected = np.outer(hist_true, hist_pred) / total

    idx = np.arange(n_classes, dtype=np.float64)
    weights = ((idx[:, None] - idx[None, :]) ** 2) / max((n_classes - 1) ** 2, 1)
    num = float(np.sum(weights * conf_mat))
    den = float(np.sum(weights * expected))
    qwk = 1.0 - (num / den) if den > 1e-12 else 0.0

    return {"macro_f1": macro_f1, "qwk": qwk}


def compute_ndcg_at_k(
    y_true: np.ndarray,
    y_score: np.ndarray,
    groups: np.ndarray | None = None,
    k: int = 10,
) -> float:
    """Compute mean NDCG@k across query groups (e.g., same genre & release_year)."""
    yt = np.clip(np.asarray(y_true, dtype=np.float64), 0.0, None)
    ys = np.asarray(y_score, dtype=np.float64)

    if groups is None:
        group_ids = np.zeros(len(yt), dtype=np.int64)
    else:
        group_ids = groups

    ndcgs: list[float] = []
    for g in np.unique(group_ids):
        mask = group_ids == g
        if np.sum(mask) < 2:
            continue
        rel = yt[mask]
        scr = ys[mask]
        top_k = min(k, len(rel))

        pred_order = np.argsort(-scr)[:top_k]
        ideal_order = np.argsort(-rel)[:top_k]
        discounts = np.log2(np.arange(2, top_k + 2))

        dcg = float(np.sum(rel[pred_order] / discounts))
        idcg = float(np.sum(rel[ideal_order] / discounts))
        if idcg > 1e-12:
            ndcgs.append(dcg / idcg)

    return float(np.mean(ndcgs)) if ndcgs else 0.0


def measure_inference_latency(
    predict_fn: Callable[[Any], Any], sample_input: Any, n_runs: int = 25
) -> dict[str, float]:
    """Measure p50 and p95 inference latency in milliseconds (Section 8)."""
    durations_ms: list[float] = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        predict_fn(sample_input)
        durations_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(durations_ms, dtype=np.float64)
    return {
        "latency_p50_ms": float(np.percentile(arr, 50)),
        "latency_p95_ms": float(np.percentile(arr, 95)),
    }
