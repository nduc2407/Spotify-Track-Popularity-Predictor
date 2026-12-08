"""Pydantic request/response schemas for FastAPI serving (Section 10.1)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, model_validator


class TrackFeaturesPayload(BaseModel):
    """Validated track attributes for real-time popularity inference."""

    track_id: str = Field(default="adhoc_track")
    track_name: str = Field(default="Untitled Track", max_length=300)
    artist_id: str = Field(default="unknown_artist")
    artist_name: str = Field(default="Unknown Artist", max_length=200)
    artist_followers: float = Field(default=5_000.0, ge=0.0)
    genre: str = Field(default="pop")
    language: str = Field(default="en")
    explicit: int = Field(default=0, ge=0, le=1)
    release_date: str = Field(default="2025-06-01")
    release_year: int = Field(default=2025, ge=1920, le=2030)
    num_artists: int = Field(default=1, ge=1, le=30)
    album_type: str = Field(default="single")
    track_number: int = Field(default=1, ge=1)
    total_tracks: int = Field(default=1, ge=1)
    record_label: str = Field(default="Independent")
    label_country: str = Field(default="US")
    danceability: float = Field(default=0.65, ge=0.0, le=1.0)
    energy: float = Field(default=0.70, ge=0.0, le=1.0)
    loudness: float = Field(default=-6.5, ge=-60.0, le=5.0)
    speechiness: float = Field(default=0.08, ge=0.0, le=1.0)
    acousticness: float = Field(default=0.20, ge=0.0, le=1.0)
    instrumentalness: float = Field(default=0.01, ge=0.0, le=1.0)
    liveness: float = Field(default=0.15, ge=0.0, le=1.0)
    valence: float = Field(default=0.55, ge=0.0, le=1.0)
    tempo: float = Field(default=120.0, gt=0.0, le=260.0)
    key: int = Field(default=5, ge=0, le=11)
    mode: int = Field(default=1, ge=0, le=1)
    duration_ms: int = Field(default=200_000, gt=1_000, le=3_600_000)
    time_signature: int = Field(default=4, ge=1, le=7)


class PredictRequest(BaseModel):
    """Accepts either an indexed `track_id` or explicit `features`."""

    track_id: str | None = None
    features: TrackFeaturesPayload | None = None

    @model_validator(mode="after")
    def check_at_least_one(self) -> PredictRequest:
        if not self.track_id and self.features is None:
            raise ValueError("Provide either `track_id` or `features`.")
        return self


class FeatureContribution(BaseModel):
    feature: str
    contribution: float
    direction: str


class PredictResponse(BaseModel):
    track_id: str
    popularity: float
    interval_80: tuple[float, float]
    top_contributors: list[FeatureContribution]


class WhatIfRequest(BaseModel):
    track_id: str | None = None
    base_features: TrackFeaturesPayload | None = None
    changes: dict[str, float]

    @model_validator(mode="after")
    def check_source_and_changes(self) -> WhatIfRequest:
        if not self.track_id and self.base_features is None:
            raise ValueError("Provide either `track_id` or `base_features`.")
        if not self.changes:
            raise ValueError("`changes` dictionary cannot be empty.")
        return self


class WhatIfResponse(BaseModel):
    original_popularity: float
    new_popularity: float
    delta: float
    applied_changes: dict[str, dict[str, float]]
    disclaimer: str


class SimilarTrackItem(BaseModel):
    track_id: str
    track_name: str
    artist_name: str
    genre: str
    popularity: float
    similarity: float


class ModelInfoResponse(BaseModel):
    model_version: str
    trained_at: str
    enabled_blocks: list[str]
    metrics: dict[str, Any]
