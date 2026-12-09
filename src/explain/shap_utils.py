"""SHAP Explainability, Block-Level Attribution, Stability, and Error Analysis (Section 9)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def compute_feature_attributions(
    model_or_predict_fn: Any,
    x_explain: np.ndarray,
    x_background: np.ndarray,
    feature_names: list[str],
) -> np.ndarray:
    """Compute local SHAP attributions [N, D] (`shap` or marginal interventional Shapley)."""
    x_exp = np.nan_to_num(np.asarray(x_explain, dtype=np.float32), nan=0.0)
    x_bg = np.nan_to_num(np.asarray(x_background, dtype=np.float32), nan=0.0)

    predict_fn: Callable[[np.ndarray], np.ndarray] = (
        model_or_predict_fn.predict
        if hasattr(model_or_predict_fn, "predict")
        else model_or_predict_fn
    )

    try:
        import shap

        bg_sub = x_bg[: min(64, len(x_bg))]
        explainer = shap.Explainer(predict_fn, bg_sub, feature_names=feature_names)
        sv = explainer(x_exp)
        vals = np.asarray(sv.values, dtype=np.float32)
        if vals.ndim == 2:
            return vals
    except Exception:
        pass

    # Deterministic interventional marginal attribution against background mean
    bg_mean = np.mean(x_bg, axis=0, keepdims=True)
    base_preds = np.asarray(predict_fn(x_exp), dtype=np.float32)
    attributions = np.zeros_like(x_exp, dtype=np.float32)

    for j in range(x_exp.shape[1]):
        perturbed = x_exp.copy()
        perturbed[:, j] = bg_mean[0, j]
        ablated_preds = np.asarray(predict_fn(perturbed), dtype=np.float32)
        attributions[:, j] = base_preds - ablated_preds

    return attributions


def aggregate_block_level_shap(
    shap_values: np.ndarray,
    feature_names: list[str],
    block_feature_map: dict[str, list[str]],
) -> dict[str, Any]:
    """Sum feature attributions within each modality/block (A..F) per Section 9."""
    name_to_idx = {name: i for i, name in enumerate(feature_names)}
    local_blocks: dict[str, np.ndarray] = {}
    global_mean_abs: dict[str, float] = {}

    for block_id, cols in block_feature_map.items():
        idxs = [name_to_idx[c] for c in cols if c in name_to_idx]
        if not idxs:
            continue
        # Sum signed SHAP contributions across all dimensions inside the block (additivity)
        block_contrib = np.sum(shap_values[:, idxs], axis=1)
        local_blocks[block_id] = block_contrib
        global_mean_abs[block_id] = float(np.mean(np.abs(block_contrib)))

    return {
        "global_mean_abs_by_block": global_mean_abs,
        "local_block_contributions": local_blocks,
    }


def top_k_contributors_for_instance(
    shap_row: np.ndarray, feature_names: list[str], k: int = 5
) -> list[dict[str, Any]]:
    """Extract top-k signed feature contributors for FastAPI /predict response."""
    order = np.argsort(-np.abs(shap_row))[: min(k, len(feature_names))]
    return [
        {
            "feature": feature_names[idx],
            "contribution": float(shap_row[idx]),
            "direction": "positive" if shap_row[idx] >= 0 else "negative",
        }
        for idx in order
    ]


def compute_shap_stability(global_importance_runs: list[np.ndarray]) -> float:
    """Mean pairwise Spearman correlation of global |SHAP| vectors across folds & seeds."""
    n_runs = len(global_importance_runs)
    if n_runs < 2:
        return 1.0
    corrs: list[float] = []
    for i in range(n_runs):
        for j in range(i + 1, n_runs):
            r, _ = spearmanr(global_importance_runs[i], global_importance_runs[j])
            if not np.isnan(r):
                corrs.append(float(r))
    return float(np.mean(corrs)) if corrs else 0.0


def analyze_prediction_errors(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    top_n: int = 50,
) -> dict[str, Any]:
    """Identify Top-N worst error tracks and quantile regression-to-the-mean bias (Section 9)."""
    work = df.copy().reset_index(drop=True)
    work["y_true"] = np.asarray(y_true, dtype=np.float32)
    work["y_pred"] = np.asarray(y_pred, dtype=np.float32)
    work["residual"] = work["y_pred"] - work["y_true"]
    work["abs_error"] = np.abs(work["residual"])

    worst = work.sort_values("abs_error", ascending=False).head(top_n)
    cols_keep = [
        c
        for c in [
            "track_id",
            "track_name",
            "artist_name",
            "genre",
            "release_year",
            "y_true",
            "y_pred",
            "residual",
            "abs_error",
        ]
        if c in worst.columns
    ]

    # Quantile bucket analysis showing pull-toward-mean behavior
    work["pop_bucket"] = pd.cut(
        work["y_true"],
        bins=[-0.1, 20.0, 40.0, 60.0, 80.0, 100.1],
        labels=["0-20", "20-40", "40-60", "60-80", "80-100"],
    )
    bucket_summary = (
        work.groupby("pop_bucket", observed=False)[["abs_error", "residual"]]
        .agg(
            count=("abs_error", "count"),
            mae=("abs_error", "mean"),
            signed_bias=("residual", "mean"),
        )
        .reset_index()
        .to_dict(orient="records")
    )

    return {
        "top_errors": worst[cols_keep].to_dict(orient="records"),
        "quantile_bias_summary": bucket_summary,
    }
