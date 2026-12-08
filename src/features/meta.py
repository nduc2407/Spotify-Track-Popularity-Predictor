"""Block B: Track Metadata Features (explicit, genre, release year/season, artist count, language).

Anti-leakage guarantee: Categorical target encoding uses strict Out-of-Fold (OOF) smoothing on train
and full-train smoothed priors on validation/test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.base import BaseFeatureBlock


def _month_to_season(month: int) -> int:
    if month in (3, 4, 5):
        return 1  # Spring
    if month in (6, 7, 8):
        return 2  # Summer
    if month in (9, 10, 11):
        return 3  # Autumn
    return 0  # Winter


class MetadataFeatureBlock(BaseFeatureBlock):
    """Block B: Track metadata with Out-of-Fold smoothed target encoding."""

    block_id = "B"
    block_name = "metadata"

    def __init__(
        self,
        target_encode_cols: list[str] | None = None,
        oof_folds: int = 5,
        smoothing: float = 10.0,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.target_encode_cols = target_encode_cols or ["genre", "language"]
        self.oof_folds = max(2, oof_folds)
        self.smoothing = smoothing
        self.seed = seed
        self._global_target_mean: float = 50.0
        self._te_maps: dict[str, dict[str, float]] = {}
        self._freq_maps: dict[str, dict[str, float]] = {}
        self._year_mean: float = 2020.0
        self._year_std: float = 5.0

    def _compute_smoothed_map(
        self, series: pd.Series, target: pd.Series, prior: float
    ) -> dict[str, float]:
        stats = (
            pd.DataFrame({"cat": series.fillna("unknown").astype(str), "y": target.to_numpy()})
            .groupby("cat")["y"]
            .agg(["count", "mean"])
        )
        smoothed = (stats["count"] * stats["mean"] + self.smoothing * prior) / (
            stats["count"] + self.smoothing
        )
        return {str(k): float(v) for k, v in smoothed.items()}

    def _extract_static_meta(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        out["meta_explicit"] = (
            pd.to_numeric(df.get("explicit", 0), errors="coerce").fillna(0.0).astype(np.float32)
        )
        years = pd.to_numeric(df.get("release_year", self._year_mean), errors="coerce").fillna(
            self._year_mean
        )
        out["meta_release_year_norm"] = (
            (years - self._year_mean) / max(self._year_std, 1.0)
        ).astype(np.float32)

        if "release_date" in df.columns:
            months = pd.to_datetime(df["release_date"], errors="coerce").dt.month.fillna(6).astype(int)
        else:
            months = pd.Series(6, index=df.index)
        seasons = months.map(_month_to_season)
        out["meta_season_sin"] = np.sin(2.0 * np.pi * seasons / 4.0).astype(np.float32)
        out["meta_season_cos"] = np.cos(2.0 * np.pi * seasons / 4.0).astype(np.float32)

        out["meta_num_artists"] = (
            pd.to_numeric(df.get("num_artists", 1), errors="coerce").fillna(1.0).astype(np.float32)
        )
        titles = df.get("track_name", pd.Series("", index=df.index)).fillna("").astype(str)
        out["meta_title_length"] = titles.str.len().astype(np.float32)
        out["meta_has_feat"] = (
            titles.str.lower().str.contains(r"\b(?:feat|ft|with)\b", regex=True).astype(np.float32)
        )
        return out

    def fit(self, df: pd.DataFrame, y: pd.Series | None = None) -> MetadataFeatureBlock:
        years = pd.to_numeric(df.get("release_year", 2020), errors="coerce").dropna()
        self._year_mean = float(years.mean()) if not years.empty else 2020.0
        self._year_std = max(float(years.std(ddof=0)) if len(years) > 1 else 5.0, 1.0)

        target = (
            pd.Series(y).reset_index(drop=True)
            if y is not None
            else pd.to_numeric(df["popularity"], errors="coerce").reset_index(drop=True)
        )
        self._global_target_mean = float(target.mean())

        self._te_maps = {}
        self._freq_maps = {}
        for col in self.target_encode_cols:
            cats = (
                df.get(col, pd.Series("unknown", index=df.index))
                .fillna("unknown")
                .astype(str)
                .reset_index(drop=True)
            )
            self._te_maps[col] = self._compute_smoothed_map(
                cats, target, self._global_target_mean
            )
            freqs = cats.value_counts(normalize=True)
            self._freq_maps[col] = {str(k): float(v) for k, v in freqs.items()}

        sample_static = self._extract_static_meta(df.iloc[:1])
        names = list(sample_static.columns)
        for col in self.target_encode_cols:
            names.append(f"meta_{col}_te")
            names.append(f"meta_{col}_freq")
        self._feature_names = names
        self._is_fitted = True
        return self

    def fit_transform(self, df: pd.DataFrame, y: pd.Series | None = None) -> pd.DataFrame:
        """Fit metadata statistics and compute leak-free Out-of-Fold target encodings on train."""
        self.fit(df, y)
        target = (
            pd.Series(y).reset_index(drop=True)
            if y is not None
            else pd.to_numeric(df["popularity"], errors="coerce").reset_index(drop=True)
        )
        out = self._extract_static_meta(df).reset_index(drop=True)

        n = len(df)
        rng = np.random.default_rng(self.seed)
        perm = rng.permutation(n)
        k_folds = min(self.oof_folds, max(2, n))
        fold_ids = np.zeros(n, dtype=int)
        for idx, row_pos in enumerate(perm):
            fold_ids[row_pos] = idx % k_folds

        for col in self.target_encode_cols:
            cats = (
                df.get(col, pd.Series("unknown", index=df.index))
                .fillna("unknown")
                .astype(str)
                .reset_index(drop=True)
            )
            oof_vals = np.full(n, self._global_target_mean, dtype=np.float32)
            if n >= 2:
                for f in range(k_folds):
                    tr_mask = fold_ids != f
                    va_mask = fold_ids == f
                    fold_prior = float(target[tr_mask].mean())
                    fold_map = self._compute_smoothed_map(cats[tr_mask], target[tr_mask], fold_prior)
                    oof_vals[va_mask] = (
                        cats[va_mask].map(fold_map).fillna(fold_prior).to_numpy(dtype=np.float32)
                    )
            out[f"meta_{col}_te"] = oof_vals
            out[f"meta_{col}_freq"] = (
                cats.map(self._freq_maps[col]).fillna(0.0).to_numpy(dtype=np.float32)
            )

        out.index = df.index
        return out[self._feature_names]

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        self._check_is_fitted()
        out = self._extract_static_meta(df)
        for col in self.target_encode_cols:
            cats = df.get(col, pd.Series("unknown", index=df.index)).fillna("unknown").astype(str)
            out[f"meta_{col}_te"] = (
                cats.map(self._te_maps[col])
                .fillna(self._global_target_mean)
                .astype(np.float32)
            )
            out[f"meta_{col}_freq"] = (
                cats.map(self._freq_maps[col]).fillna(0.0).astype(np.float32)
            )
        return out[self._feature_names]
