"""Critical anti-leakage unit tests for Feature Blocks (A-F) and Splits (S1-S4)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.splits import generate_cv_splits, isolate_holdout_test
from src.features import ALL_BLOCK_IDS, ArtistFeatureBlock, build_feature_pipeline
from src.ingestion.spotify import generate_synthetic_spotify_dataset


def test_artist_feature_block_strictly_prevents_future_and_sameday_leakage() -> None:
    """Changing a future or same-day track's popularity MUST NOT alter earlier track features."""
    df_a = pd.DataFrame(
        [
            {
                "track_id": "t1",
                "artist_id": "a1",
                "artist_followers": 1000,
                "release_date": "2020-01-10",
                "release_year": 2020,
                "popularity": 20.0,
            },
            {
                "track_id": "t2",
                "artist_id": "a1",
                "artist_followers": 1000,
                "release_date": "2021-05-15",
                "release_year": 2021,
                "popularity": 40.0,
            },
            {
                "track_id": "t3_same_day",
                "artist_id": "a1",
                "artist_followers": 1000,
                "release_date": "2021-05-15",
                "release_year": 2021,
                "popularity": 95.0,
            },
            {
                "track_id": "t4_future",
                "artist_id": "a1",
                "artist_followers": 1000,
                "release_date": "2023-08-01",
                "release_year": 2023,
                "popularity": 99.0,
            },
            {
                "track_id": "t5_other",
                "artist_id": "a2",
                "artist_followers": 500,
                "release_date": "2019-03-01",
                "release_year": 2019,
                "popularity": 30.0,
            },
        ]
    )

    # Perturb future t4_future and same-day t3_same_day drastically (keep global prior fixed)
    df_b = df_a.copy()
    df_b.loc[df_b["track_id"] == "t4_future", "popularity"] = 1.0
    df_b.loc[df_b["track_id"] == "t5_other", "popularity"] = 30.0 + (
        99.0 - 1.0
    )  # keep global mean identical

    block_a = ArtistFeatureBlock(hit_threshold=75.0, prior_smoothing=0.0).fit(df_a)
    block_b = ArtistFeatureBlock(hit_threshold=75.0, prior_smoothing=0.0).fit(df_b)

    feat_a = block_a.transform(df_a)
    feat_b = block_b.transform(df_b)

    # Track t1 (first release): must be cold-start with 0 prior tracks and 0 prior hits
    assert feat_a.loc[0, "art_prior_track_count"] == 0.0
    assert feat_a.loc[0, "art_has_prior_hit"] == 0.0

    # Track t2 (2021-05-15): must ONLY see t1 (pop=20), NOT t3_same_day (95) or t4_future (99)
    assert feat_a.loc[1, "art_prior_track_count"] == 1.0
    assert feat_a.loc[1, "art_prior_mean_popularity"] == 20.0
    assert feat_a.loc[1, "art_has_prior_hit"] == 0.0
    assert np.allclose(feat_a.iloc[1].to_numpy(), feat_b.iloc[1].to_numpy())


def test_group_artist_temporal_and_genre_splits_have_zero_leakage() -> None:
    df = generate_synthetic_spotify_dataset(n_tracks=180, n_artists=30, seed=99)

    train_val, holdout = isolate_holdout_test(df, test_size=0.2, strategy="group_artist", seed=99)
    assert set(train_val["artist_id"]).isdisjoint(set(holdout["artist_id"]))

    # S2: Group-Artist KFold -> strictly disjoint artist_id sets
    s2_folds = generate_cv_splits(train_val, strategy="S2_group_artist", n_splits=5, seed=99)
    assert len(s2_folds) == 5
    for tr_idx, va_idx in s2_folds:
        tr_artists = set(train_val.iloc[tr_idx]["artist_id"])
        va_artists = set(train_val.iloc[va_idx]["artist_id"])
        assert tr_artists.isdisjoint(va_artists)

    # S3: Temporal split -> max(train.release_year) < min(val.release_year) in every window
    s3_folds = generate_cv_splits(
        train_val, strategy="S3_temporal", n_splits=3, seed=99, cutoff_year=2022
    )
    assert len(s3_folds) >= 1
    for tr_idx, va_idx in s3_folds:
        max_tr_year = train_val.iloc[tr_idx]["release_year"].max()
        min_va_year = train_val.iloc[va_idx]["release_year"].min()
        assert max_tr_year < min_va_year

    # S4: Leave-Genre-Out -> strictly disjoint genres
    s4_folds = generate_cv_splits(train_val, strategy="S4_group_genre", n_splits=4, seed=99)
    for tr_idx, va_idx in s4_folds:
        tr_genres = set(train_val.iloc[tr_idx]["genre"])
        va_genres = set(train_val.iloc[va_idx]["genre"])
        assert tr_genres.isdisjoint(va_genres)


def test_modular_feature_blocks_ablation_toggles() -> None:
    df = generate_synthetic_spotify_dataset(n_tracks=80, n_artists=15, seed=21)
    tr_df = df.iloc[:60].reset_index(drop=True)
    va_df = df.iloc[60:].reset_index(drop=True)

    fp_audio_only = build_feature_pipeline(enabled_blocks=["A"])
    x_a = fp_audio_only.fit_transform(tr_df, tr_df["popularity"])
    assert fp_audio_only.enabled_block_ids == ["A"]
    assert all(c.startswith("aud_") for c in x_a.columns)

    fp_all = build_feature_pipeline(enabled_blocks=list(ALL_BLOCK_IDS))
    x_tr_all = fp_all.fit_transform(tr_df, tr_df["popularity"])
    x_va_all = fp_all.transform(va_df)
    assert fp_all.enabled_block_ids == list(ALL_BLOCK_IDS)
    assert x_tr_all.shape[1] == x_va_all.shape[1]
    assert not np.isnan(x_va_all.to_numpy()).any()

    mods = fp_all.split_modalities(x_va_all)
    assert mods["tabular"].shape[1] > 0
    assert mods["lyrics"].shape[1] > 0
    assert mods["audio"].shape[1] > 0
