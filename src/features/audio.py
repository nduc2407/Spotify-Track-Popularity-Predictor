"""Block A: Audio Content Features (danceability, energy, loudness, tempo, pitch key, etc.).

Anti-leakage guarantee: Mean and standard deviation for standardization are fit strictly on train.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.base import BaseFeatureBlock

DEFAULT_NUMERIC_AUDIO_COLS = [
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "duration_ms",
]


class AudioFeatureBlock(BaseFeatureBlock):
    """Block A: Standardized Spotify audio descriptors and harmonic encodings."""

    block_id = "A"
    block_name = "audio"

    def __init__(
        self,
        numeric_cols: list[str] | None = None,
        scale_numeric: bool = True,
    ) -> None:
        super().__init__()
        self.numeric_cols = numeric_cols or list(DEFAULT_NUMERIC_AUDIO_COLS)
        self.scale_numeric = scale_numeric
        self._means: dict[str, float] = {}
        self._stds: dict[str, float] = {}

    def _build_raw_features(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        for col in self.numeric_cols:
            out[f"aud_{col}"] = pd.to_numeric(df[col], errors="coerce")

        # Interaction & domain terms
        if "danceability" in df.columns and "energy" in df.columns:
            out["aud_energy_x_danceability"] = (
                pd.to_numeric(df["energy"], errors="coerce")
                * pd.to_numeric(df["danceability"], errors="coerce")
            )

        # Cyclical pitch class encoding for musical key (0..11)
        key_vals = pd.to_numeric(df.get("key", 0), errors="coerce").fillna(0.0)
        out["aud_key_sin"] = np.sin(2.0 * np.pi * key_vals / 12.0)
        out["aud_key_cos"] = np.cos(2.0 * np.pi * key_vals / 12.0)

        out["aud_mode"] = pd.to_numeric(df.get("mode", 1), errors="coerce").fillna(1.0)
        out["aud_time_signature"] = pd.to_numeric(
            df.get("time_signature", 4), errors="coerce"
        ).fillna(4.0)
        return out

    def fit(self, df: pd.DataFrame, y: pd.Series | None = None) -> AudioFeatureBlock:
        raw = self._build_raw_features(df)
        self._means = {}
        self._stds = {}
        for col in raw.columns:
            mean_val = float(raw[col].mean())
            if np.isnan(mean_val):
                mean_val = 0.0
            std_val = float(raw[col].std(ddof=0))
            if np.isnan(std_val) or std_val < 1e-8:
                std_val = 1.0
            self._means[col] = mean_val
            self._stds[col] = std_val

        self._feature_names = list(raw.columns)
        self._is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        self._check_is_fitted()
        raw = self._build_raw_features(df)
        out = pd.DataFrame(index=df.index)
        for col in self._feature_names:
            filled = raw[col].fillna(self._means[col])
            if self.scale_numeric and col not in {"aud_mode"}:
                out[col] = ((filled - self._means[col]) / self._stds[col]).astype(np.float32)
            else:
                out[col] = filled.astype(np.float32)
        return out
