"""Data quality schemas for raw, cleaned, and temporal snapshot datasets (Pandera)."""

from __future__ import annotations

from typing import Any

import pandas as pd


class DataValidationError(ValueError):
    """Raised when dataset fails domain, missingness, or uniqueness checks."""


UNIT_INTERVAL_COLS = [
    "danceability",
    "energy",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
]


def build_pandera_track_schema(min_year: int = 1920, max_year: int = 2027) -> Any:
    """Build formal Pandera DataFrameSchema when `pandera` is installed."""
    try:
        import pandera.pandas as pa
    except ImportError:
        import pandera as pa

    columns: dict[str, Any] = {
        "track_id": pa.Column(str, nullable=False, unique=True),
        "artist_id": pa.Column(str, nullable=False),
        "popularity": pa.Column(float, pa.Check.in_range(0, 100), nullable=False, coerce=True),
        "release_year": pa.Column(
            int, pa.Check.in_range(min_year, max_year), nullable=False, coerce=True
        ),
        "tempo": pa.Column(float, pa.Check.gt(0.0), nullable=False, coerce=True),
        "duration_ms": pa.Column(int, pa.Check.gt(0), nullable=False, coerce=True),
    }
    for col in UNIT_INTERVAL_COLS:
        columns[col] = pa.Column(float, pa.Check.in_range(0.0, 1.0), nullable=False, coerce=True)

    return pa.DataFrameSchema(columns=columns, strict=False, coerce=True)


def validate_cleaned_tracks(
    df: pd.DataFrame,
    min_year: int = 1920,
    max_year: int = 2027,
    check_unique_isrc: bool = True,
) -> pd.DataFrame:
    """Validate cleaned tracks dataset via Pandera (with deterministic fallback rules)."""
    if df.empty:
        raise DataValidationError("Cleaned tracks DataFrame cannot be empty.")

    # Never allow raw lyrics text column in validated datasets (Ethical/Legal Section 14)
    forbidden_cols = {"lyrics_text", "raw_lyrics", "raw_audio_bytes"}
    present_forbidden = forbidden_cols.intersection(df.columns)
    if present_forbidden:
        raise DataValidationError(
            f"Forbidden raw copyrighted columns detected: {sorted(present_forbidden)}"
        )

    required = ["track_id", "artist_id", "popularity", "release_year", "tempo", "duration_ms"]
    required.extend(UNIT_INTERVAL_COLS)
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise DataValidationError(f"Missing required schema columns: {missing}")

    try:
        schema = build_pandera_track_schema(min_year=min_year, max_year=max_year)
        validated = schema.validate(df, lazy=True)
    except ImportError:
        validated = _fallback_validate_tracks(df, min_year=min_year, max_year=max_year)
    except Exception as exc:
        raise DataValidationError(f"Pandera validation failed: {exc}") from exc

    if check_unique_isrc and "isrc" in validated.columns:
        non_null_isrc = validated["isrc"].dropna()
        non_null_isrc = non_null_isrc[non_null_isrc.astype(str).str.strip() != ""]
        if non_null_isrc.duplicated().any():
            dup_count = int(non_null_isrc.duplicated().sum())
            raise DataValidationError(f"Found {dup_count} duplicate non-null ISRC values.")

    return validated


def _fallback_validate_tracks(
    df: pd.DataFrame, min_year: int = 1920, max_year: int = 2027
) -> pd.DataFrame:
    """Strict domain & integrity checks matching the Pandera schema."""
    errors: list[str] = []

    if df["track_id"].isna().any() or df["track_id"].duplicated().any():
        errors.append("track_id must be non-null and unique.")
    if df["artist_id"].isna().any():
        errors.append("artist_id must be non-null.")
    if df["popularity"].isna().any() or not df["popularity"].between(0, 100).all():
        errors.append("popularity must be in [0, 100] with no nulls.")
    if df["release_year"].isna().any() or not df["release_year"].between(min_year, max_year).all():
        errors.append(f"release_year must be in [{min_year}, {max_year}].")
    if df["tempo"].isna().any() or not (df["tempo"] > 0).all():
        errors.append("tempo must be strictly positive.")
    if df["duration_ms"].isna().any() or not (df["duration_ms"] > 0).all():
        errors.append("duration_ms must be strictly positive.")

    for col in UNIT_INTERVAL_COLS:
        if df[col].isna().any() or not df[col].between(0.0, 1.0).all():
            errors.append(f"{col} must be in [0.0, 1.0] with no nulls.")

    if errors:
        raise DataValidationError("; ".join(errors))
    return df


def validate_temporal_snapshots(df: pd.DataFrame) -> pd.DataFrame:
    """Validate weekly popularity trajectory snapshots."""
    required = {"track_id", "weeks_since_release", "popularity"}
    missing = required - set(df.columns)
    if missing:
        raise DataValidationError(f"Snapshot dataset missing columns: {sorted(missing)}")
    if not df["popularity"].between(0, 100).all():
        raise DataValidationError("Snapshot popularity must be within [0, 100].")
    if (df["weeks_since_release"] < 0).any():
        raise DataValidationError("weeks_since_release must be >= 0.")
    return df
