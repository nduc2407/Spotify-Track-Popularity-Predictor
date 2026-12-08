"""Data merging, key normalization, ISRC deduplication, and zero-popularity handling (Section 3.2)."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.validation.schemas import validate_cleaned_tracks

_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")
_MULTI_SPACE_RE = re.compile(r"\s+")


def normalize_text_key(value: Any) -> str:
    """Lowercase and strip special characters for canonical track/artist matching."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    lowered = str(value).lower().strip()
    cleaned = _NON_ALNUM_RE.sub(" ", lowered)
    return _MULTI_SPACE_RE.sub(" ", cleaned).strip()


@dataclass
class CleaningReport:
    """Audit record of deduplication and cleaning decisions for Data Card reproducibility."""

    initial_rows: int
    final_rows: int
    dropped_invalid_rows: int
    deduplicated_isrc_rows: int
    deduplicated_title_artist_rows: int
    zero_popularity_count: int
    excluded_zero_popularity: bool
    dedup_rule: str = "group_by_isrc_keep_max_popularity"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def merge_multimodal_sources(
    base_tracks: pd.DataFrame,
    spotify_meta: pd.DataFrame | None = None,
    musicbrainz_meta: pd.DataFrame | None = None,
    lyrics_features: pd.DataFrame | None = None,
    audio_embeddings: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Merge Kaggle base tracks with optional Spotify API, MusicBrainz, Lyrics, and Audio vectors."""
    merged = base_tracks.copy()
    if spotify_meta is not None and not spotify_meta.empty:
        merged = merged.merge(spotify_meta, on="track_id", how="left", suffixes=("", "_sp"))
    if musicbrainz_meta is not None and not musicbrainz_meta.empty and "isrc" in merged.columns:
        merged = merged.merge(musicbrainz_meta, on="isrc", how="left", suffixes=("", "_mb"))
    if lyrics_features is not None and not lyrics_features.empty:
        merged = merged.merge(lyrics_features, on="track_id", how="left", suffixes=("", "_lyr"))
    if audio_embeddings is not None and not audio_embeddings.empty:
        merged = merged.merge(audio_embeddings, on="track_id", how="left", suffixes=("", "_aud"))
    return merged


def clean_and_deduplicate_tracks(
    df: pd.DataFrame,
    exclude_zero_popularity: bool = False,
    valid_year_range: tuple[int, int] = (1920, 2027),
) -> tuple[pd.DataFrame, CleaningReport]:
    """Execute Section 3.2 cleaning pipeline and validate via Pandera schema."""
    work = df.copy()
    initial_rows = len(work)

    # 1. Key normalization
    work["track_id"] = work["track_id"].astype(str).str.strip()
    if "isrc" in work.columns:
        work["isrc"] = (
            work["isrc"]
            .fillna("")
            .astype(str)
            .str.upper()
            .str.replace(r"[^A-Z0-9]", "", regex=True)
        )
        work.loc[work["isrc"] == "", "isrc"] = np.nan
    else:
        work["isrc"] = np.nan

    work["normalized_title"] = work.get("track_name", pd.Series("", index=work.index)).map(
        normalize_text_key
    )
    work["normalized_artist"] = work.get("artist_name", pd.Series("", index=work.index)).map(
        normalize_text_key
    )

    # Parse release_date / release_year safely
    if "release_date" in work.columns:
        parsed_dates = pd.to_datetime(work["release_date"], errors="coerce")
        if "release_year" not in work.columns:
            work["release_year"] = parsed_dates.dt.year
        else:
            work["release_year"] = work["release_year"].fillna(parsed_dates.dt.year)
        # Standardize release_date string for strict chronological ordering
        fallback_dates = pd.to_datetime(
            work["release_year"].fillna(2000).astype(int).astype(str) + "-07-01",
            errors="coerce",
        )
        work["release_date"] = parsed_dates.fillna(fallback_dates).dt.strftime("%Y-%m-%d")

    min_yr, max_yr = valid_year_range
    valid_mask = (
        work["track_id"].ne("")
        & work["popularity"].between(0, 100)
        & work["release_year"].between(min_yr, max_yr)
        & (work["tempo"] > 0)
        & (work["duration_ms"] > 0)
    )
    dropped_invalid = int((~valid_mask).sum())
    work = work.loc[valid_mask].copy()
    work["release_year"] = work["release_year"].astype(int)

    # 2. Deduplication: sort by popularity descending (tie-break by track_id for determinism)
    work = work.sort_values(
        by=["popularity", "track_id"], ascending=[False, True], kind="mergesort"
    )

    # First deduplicate exact track_id
    work = work.drop_duplicates(subset=["track_id"], keep="first")

    # Deduplicate by ISRC (keep highest popularity)
    before_isrc = len(work)
    has_isrc = work["isrc"].notna()
    with_isrc = work.loc[has_isrc].drop_duplicates(subset=["isrc"], keep="first")
    without_isrc = work.loc[~has_isrc]
    work = pd.concat([with_isrc, without_isrc], ignore_index=True)
    dedup_isrc = before_isrc - len(work)

    # Fallback deduplication on (normalized_title, normalized_artist) when both non-empty
    before_ta = len(work)
    work = work.sort_values(
        by=["popularity", "track_id"], ascending=[False, True], kind="mergesort"
    )
    has_ta = (work["normalized_title"] != "") & (work["normalized_artist"] != "")
    deduped_ta = work.loc[has_ta].drop_duplicates(
        subset=["normalized_title", "normalized_artist"], keep="first"
    )
    work = pd.concat([deduped_ta, work.loc[~has_ta]], ignore_index=True)
    dedup_ta = before_ta - len(work)

    # 3. Flag popularity == 0
    work["is_zero_popularity"] = (work["popularity"] == 0).astype(int)
    zero_count = int(work["is_zero_popularity"].sum())
    if exclude_zero_popularity:
        work = work.loc[work["popularity"] > 0].copy()

    work = work.sort_values("track_id", kind="mergesort").reset_index(drop=True)

    # 4. Validate quality via Pandera schema
    work = validate_cleaned_tracks(
        work, min_year=min_yr, max_year=max_yr, check_unique_isrc=True
    )

    report = CleaningReport(
        initial_rows=initial_rows,
        final_rows=len(work),
        dropped_invalid_rows=dropped_invalid,
        deduplicated_isrc_rows=dedup_isrc,
        deduplicated_title_artist_rows=dedup_ta,
        zero_popularity_count=zero_count,
        excluded_zero_popularity=exclude_zero_popularity,
    )
    return work, report
