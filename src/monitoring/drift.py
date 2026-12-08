"""Feature & Performance Drift Monitoring (Section 10.3).

Implements:
- Feature distribution drift via Population Stability Index (PSI) and two-sample KS test
- Optional Evidently HTML/JSON report export when `evidently` is installed
- Weekly labeled performance drift check (triggers retraining alert if MAE degrades > 15%)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def compute_psi(
    reference: np.ndarray, current: np.ndarray, n_bins: int = 10, eps: float = 1e-6
) -> float:
    """Compute Population Stability Index (PSI) using reference quantile bin edges."""
    ref = np.asarray(reference, dtype=np.float64)
    cur = np.asarray(current, dtype=np.float64)
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]
    if len(ref) < 2 or len(cur) < 2:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    ref_pct = np.clip(ref_counts / max(len(ref), 1), eps, None)
    cur_pct = np.clip(cur_counts / max(len(cur), 1), eps, None)

    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def detect_feature_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    numeric_cols: list[str] | None = None,
    psi_threshold: float = 0.20,
    ks_alpha: float = 0.05,
) -> dict[str, Any]:
    """Evaluate per-feature PSI and KS-test p-values between training reference and live batch."""
    cols = numeric_cols or [
        c
        for c in reference_df.columns
        if c in current_df.columns and pd.api.types.is_numeric_dtype(reference_df[c])
    ]

    details: list[dict[str, Any]] = []
    drifted_features: list[str] = []

    for col in cols:
        ref_vals = pd.to_numeric(reference_df[col], errors="coerce").dropna().to_numpy()
        cur_vals = pd.to_numeric(current_df[col], errors="coerce").dropna().to_numpy()
        if len(ref_vals) < 2 or len(cur_vals) < 2:
            continue
        psi_val = compute_psi(ref_vals, cur_vals)
        ks_stat, ks_p = ks_2samp(ref_vals, cur_vals)
        is_drifted = bool(psi_val >= psi_threshold or ks_p < ks_alpha)
        if is_drifted:
            drifted_features.append(col)
        details.append(
            {
                "feature": col,
                "psi": psi_val,
                "ks_statistic": float(ks_stat),
                "ks_p_value": float(ks_p),
                "drifted": is_drifted,
            }
        )

    drift_share = len(drifted_features) / max(len(details), 1)
    return {
        "n_features_checked": len(details),
        "n_drifted_features": len(drifted_features),
        "drifted_features": drifted_features,
        "drift_share": float(drift_share),
        "dataset_drift_alert": bool(drift_share >= 0.25 or len(drifted_features) >= 3),
        "features": details,
    }


def evaluate_performance_drift(
    baseline_mae: float,
    y_true_recent: np.ndarray,
    y_pred_recent: np.ndarray,
    degradation_threshold_pct: float = 0.15,
) -> dict[str, Any]:
    """Check weekly labeled MAE degradation vs baseline (alerts if MAE increases > 15%)."""
    yt = np.asarray(y_true_recent, dtype=np.float64)
    yp = np.asarray(y_pred_recent, dtype=np.float64)
    recent_mae = float(np.mean(np.abs(yp - yt)))
    rel_increase = (recent_mae - baseline_mae) / max(baseline_mae, 1e-8)
    alert = bool(rel_increase > degradation_threshold_pct)
    return {
        "baseline_mae": float(baseline_mae),
        "recent_mae": recent_mae,
        "relative_mae_change": float(rel_increase),
        "threshold_pct": float(degradation_threshold_pct),
        "retrain_alert": alert,
        "recommended_action": (
            "Trigger manual retraining -> validate in MLflow Staging -> promote to Production"
            if alert
            else "No action required; model within SLA"
        ),
    }


def export_evidently_drift_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    output_html_path: str | Path = "outputs/evidently_drift_report.html",
) -> Path | None:
    """Generate an interactive Evidently DataDriftPreset HTML report when `evidently` is installed."""
    try:
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report

        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=reference_df, current_data=current_df)
        out = Path(output_html_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        report.save_html(str(out))
        return out
    except ImportError:
        return None
