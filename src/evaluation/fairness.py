"""Fairness & Subgroup Bias Auditing (Section 8, Section 9, Experiment E8).

Audits prediction MAE, RMSE, signed bias (over/under-prediction), and error ratios across:
- `genre`
- `language`
- `label_country` (geographic region)
- `artist_tier` (derived from follower scale: cold_start, emerging, mid_tier, superstar)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def assign_artist_scale_tier(followers: pd.Series) -> pd.Series:
    """Bucket artist follower counts into interpretable scale tiers."""
    vals = pd.to_numeric(followers, errors="coerce").fillna(0.0)
    return pd.cut(
        vals,
        bins=[-1.0, 1_000.0, 50_000.0, 1_000_000.0, float("inf")],
        labels=["indie_micro", "emerging", "established", "superstar"],
    ).astype(str)


def audit_subgroup_fairness(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    group_cols: list[str] | None = None,
    min_group_size: int = 3,
) -> dict[str, Any]:
    """Compute subgroup MAE, signed bias, max MAE gap, and error ratios."""
    work = df.copy().reset_index(drop=True)
    if "artist_tier" not in work.columns and "artist_followers" in work.columns:
        work["artist_tier"] = assign_artist_scale_tier(work["artist_followers"])

    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    abs_err = np.abs(yp - yt)
    signed_err = yp - yt  # Positive => model over-predicts group; Negative => under-predicts
    overall_mae = max(float(np.mean(abs_err)), 1e-8)

    cols = group_cols or ["genre", "language", "label_country", "artist_tier"]
    reports: dict[str, Any] = {"overall_mae": overall_mae, "dimensions": {}}

    for col in cols:
        if col not in work.columns:
            continue
        groups = work[col].fillna("unknown").astype(str)
        rows: list[dict[str, Any]] = []
        for g_val, idx in groups.groupby(groups).groups.items():
            pos = np.asarray(list(idx), dtype=int)
            if len(pos) < min_group_size:
                continue
            g_mae = float(np.mean(abs_err[pos]))
            g_rmse = float(np.sqrt(np.mean(signed_err[pos] ** 2)))
            g_bias = float(np.mean(signed_err[pos]))
            rows.append(
                {
                    "group": str(g_val),
                    "count": int(len(pos)),
                    "mae": g_mae,
                    "rmse": g_rmse,
                    "signed_bias": g_bias,
                    "mae_ratio_vs_overall": g_mae / overall_mae,
                }
            )

        rows.sort(key=lambda r: r["mae"], reverse=True)
        maes = [r["mae"] for r in rows]
        mae_gap = (max(maes) - min(maes)) if len(maes) >= 2 else 0.0
        max_ratio = (max(maes) / max(min(maes), 1e-8)) if len(maes) >= 2 else 1.0

        reports["dimensions"][col] = {
            "mae_gap": float(mae_gap),
            "worst_to_best_mae_ratio": float(max_ratio),
            "subgroups": rows,
        }

    return reports


def compute_fairness_sample_weights(
    df: pd.DataFrame, group_col: str = "language", power: float = 0.5
) -> np.ndarray:
    """Inverse-frequency group reweighting helper for bias mitigation experiments (Section 9)."""
    if group_col not in df.columns:
        return np.ones(len(df), dtype=np.float32)
    cats = df[group_col].fillna("unknown").astype(str)
    counts = cats.value_counts()
    inv = (len(df) / (len(counts) * cats.map(counts).to_numpy(dtype=np.float64))) ** power
    normalized = inv / np.mean(inv)
    return normalized.astype(np.float32)
