"""End-to-end tests for Multimodal, Temporal, Conformal, Explainability, Drift, and Pipeline CLI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import PipelineConfig
from src.evaluation.stats_tests import compare_models_wilcoxon
from src.explain.shap_utils import aggregate_block_level_shap, compute_feature_attributions
from src.explain.whatif import SimilarTrackRecommender, WhatIfSimulator
from src.features import ALL_BLOCK_IDS, build_feature_pipeline
from src.ingestion.spotify import generate_synthetic_spotify_dataset
from src.models.multimodal import MultimodalPopularityPredictor
from src.models.quantile import ConformalIntervalPredictor
from src.models.temporal import TemporalPopularityForecaster, build_temporal_lag_dataset
from src.monitoring.drift import detect_feature_drift, evaluate_performance_drift
from src.pipeline.runner import SpotifyPopularityPipeline


def test_multimodal_gated_fusion_handles_missing_modality() -> None:
    df = generate_synthetic_spotify_dataset(n_tracks=90, n_artists=18, seed=12)
    fp = build_feature_pipeline(enabled_blocks=list(ALL_BLOCK_IDS))
    feats = fp.fit_transform(df, df["popularity"])
    mods = fp.split_modalities(feats)
    y = df["popularity"].to_numpy(dtype=np.float32)

    mm = MultimodalPopularityPredictor(
        tabular_hidden_dims=[32, 16],
        projection_dim=16,
        fusion_type="gated_attention",
        modality_dropout_prob=0.25,
        epochs=6,
        batch_size=32,
        seed=12,
    )
    mm.fit(mods, y)

    # Zero-out entire lyrics modality at inference to verify missing-modality resilience
    missing_lyrics_mods = {
        "tabular": mods["tabular"][:10],
        "lyrics": np.zeros_like(mods["lyrics"][:10]),
        "audio": mods["audio"][:10],
    }
    preds, gates = mm.predict_with_gates(missing_lyrics_mods)
    assert preds.shape == (10,)
    assert np.all((preds >= 0.0) & (preds <= 100.0))
    # Gate weight on missing lyrics branch (index 1) should be masked to ~0
    assert np.all(gates[:, 1] < 1e-4)


def test_conformal_intervals_and_temporal_trajectory_forecaster() -> None:
    rng = np.random.default_rng(5)
    x = rng.normal(size=(160, 6)).astype(np.float32)
    y = np.clip(50.0 + 10.0 * x[:, 0] + rng.normal(0.0, 5.0, size=160), 0.0, 100.0).astype(
        np.float32
    )

    cqr = ConformalIntervalPredictor(alpha=0.20, seed=5)
    cqr.fit_and_calibrate(x[:90], y[:90], x[90:125], y[90:125])
    med, lo, hi = cqr.predict_interval(x[125:])
    assert np.all(lo <= hi)
    stats = cqr.evaluate_intervals(y[125:], lo, hi)
    assert 0.55 <= stats["coverage"] <= 1.0

    # Temporal trajectory (weeks 0..3 -> week 7 i.e. t+4)
    snap_rows = []
    for tid_i in range(35):
        base_p = float(rng.uniform(20, 70))
        for wk in [0, 1, 2, 3, 7]:
            snap_rows.append(
                {
                    "track_id": f"trk_{tid_i}",
                    "weeks_since_release": wk,
                    "popularity": float(np.clip(base_p + 1.2 * wk + rng.normal(0, 2), 0, 100)),
                }
            )
    snaps_df = pd.DataFrame(snap_rows)
    seq_x, flat_x, target_y, _ = build_temporal_lag_dataset(snaps_df, history_weeks=4, horizon_k=4)
    forecaster = TemporalPopularityForecaster(mode="sequence_rnn", rnn_type="gru", epochs=8, seed=5)
    forecaster.fit(seq_x[:25], flat_x[:25], target_y[:25])
    t_preds = forecaster.predict(seq_x[25:], flat_x[25:])
    assert t_preds.shape == (10,)
    assert np.all((t_preds >= 0.0) & (t_preds <= 100.0))


def test_explainability_whatif_recommender_and_drift() -> None:
    df = generate_synthetic_spotify_dataset(n_tracks=70, n_artists=14, seed=33)
    cfg = PipelineConfig.from_files()
    pipeline = SpotifyPopularityPipeline(cfg)
    bundle = pipeline.train_and_export_serving_bundle(
        df, artifact_path=Path("outputs/test_bundle.pkl")
    )

    fp = bundle["feature_pipeline"]
    x_sample = bundle["catalog_features"][:4]
    shap_vals = compute_feature_attributions(
        bundle["point_model"], x_sample, bundle["background_features"], fp.feature_names
    )
    block_summary = aggregate_block_level_shap(shap_vals, fp.feature_names, fp.block_feature_map)
    assert set(block_summary["global_mean_abs_by_block"].keys()) == {"A", "B", "C", "D"}

    sim = WhatIfSimulator(fp, bundle["point_model"])
    w_res = sim.simulate(df.iloc[0].to_dict(), {"energy": 0.95, "tempo": 128.0})
    assert (
        "delta" in w_res
        and "not causal" in w_res["disclaimer"].lower()
        or "not a causal" in w_res["disclaimer"].lower()
    )

    rec = SimilarTrackRecommender(bundle["catalog_df"], bundle["catalog_features"])
    recs = rec.find_similar_higher_popularity(str(df.iloc[0]["track_id"]), k=3)
    assert len(recs) == 3

    # Drift checks
    shifted = df.copy()
    shifted["tempo"] = shifted["tempo"] + 55.0
    shifted["energy"] = np.clip(shifted["energy"] + 0.45, 0.0, 1.0)
    drift_rep = detect_feature_drift(df, shifted, numeric_cols=["tempo", "energy", "valence"])
    assert "tempo" in drift_rep["drifted_features"]

    perf_rep = evaluate_performance_drift(
        baseline_mae=10.0,
        y_true_recent=np.array([50.0, 60.0, 70.0]),
        y_pred_recent=np.array([35.0, 45.0, 55.0]),
        degradation_threshold_pct=0.15,
    )
    assert perf_rep["retrain_alert"] is True

    # Wilcoxon + Holm-Bonferroni
    w_stats = compare_models_wilcoxon(
        [15.0, 14.8, 15.2, 14.9, 15.1],
        {"better": [12.1, 11.9, 12.0, 12.2, 11.8], "same": [15.0, 14.8, 15.2, 14.9, 15.1]},
    )
    assert len(w_stats) == 2


def test_pipeline_e3_split_leakage_experiment_end_to_end() -> None:
    df = generate_synthetic_spotify_dataset(n_tracks=110, n_artists=22, seed=77)
    pipeline = SpotifyPopularityPipeline(PipelineConfig.from_files())
    e3 = pipeline.run_experiment_suite(df, experiment_code="E3", fast_mode=True)
    assert "S1_random" in e3["runs"]
    assert "S2_group_artist" in e3["runs"]
    assert "S3_temporal" in e3["runs"]
    assert "S4_group_genre" in e3["runs"]
