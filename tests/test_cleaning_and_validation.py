"""Tests for ISRC deduplication, zero-popularity flagging, and Pandera/domain validation."""

from __future__ import annotations

import pandas as pd
import pytest

from src.ingestion.lyrics import LyricsFeatureExtractor
from src.ingestion.spotify import generate_synthetic_spotify_dataset
from src.pipeline.cleaning import clean_and_deduplicate_tracks
from src.validation.schemas import DataValidationError, validate_cleaned_tracks


def test_isrc_deduplication_keeps_highest_popularity() -> None:
    base = generate_synthetic_spotify_dataset(n_tracks=10, n_artists=4, seed=7)
    dup_low = base.iloc[0].copy()
    dup_low["track_id"] = "trk_dup_low"
    dup_low["popularity"] = 12

    dup_high = base.iloc[0].copy()
    dup_high["track_id"] = "trk_dup_high"
    dup_high["popularity"] = 94

    dirty = pd.concat([base, pd.DataFrame([dup_low, dup_high])], ignore_index=True)
    cleaned, report = clean_and_deduplicate_tracks(dirty)

    target_isrc = base.iloc[0]["isrc"]
    kept = cleaned.loc[cleaned["isrc"] == target_isrc]
    assert len(kept) == 1
    assert float(kept["popularity"].iloc[0]) == 94.0
    assert report.deduplicated_isrc_rows >= 2
    assert "is_zero_popularity" in cleaned.columns


def test_validation_rejects_out_of_range_audio_and_raw_lyrics() -> None:
    df = generate_synthetic_spotify_dataset(n_tracks=8, n_artists=3, seed=11)
    cleaned, _ = clean_and_deduplicate_tracks(df)

    bad_audio = cleaned.copy()
    bad_audio.loc[0, "danceability"] = 1.45
    with pytest.raises(DataValidationError):
        validate_cleaned_tracks(bad_audio)

    forbidden_lyrics = cleaned.copy()
    forbidden_lyrics["lyrics_text"] = "Never store copyrighted song lyrics"
    with pytest.raises(DataValidationError, match="Forbidden raw copyrighted columns"):
        validate_cleaned_tracks(forbidden_lyrics)


def test_lyrics_extractor_disallows_raw_text_storage() -> None:
    with pytest.raises(ValueError, match="store_raw_text=True is disallowed"):
        LyricsFeatureExtractor(store_raw_text=True)

    extractor = LyricsFeatureExtractor(use_pretrained_encoder=False)
    feats = extractor.process_transient_batch(
        [{"track_id": "t1", "lyrics_text": "love happy dance shine bright"}],
        fallback_dim=8,
    )
    assert "lyrics_text" not in feats.columns
    assert feats.loc[0, "lyrics_word_count"] == 5.0
    assert feats.loc[0, "lyrics_sentiment"] > 0.0
