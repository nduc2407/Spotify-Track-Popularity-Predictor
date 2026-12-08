"""Block C: Artist Historical Reputation Features.

CRITICAL ANTI-LEAKAGE GUARANTEE (Section 5C & 10.4):
For any track released at date `t`, artist aggregations (`prior_track_count`,
`career_age_years`, `prior_mean_popularity`, `has_prior_hit`) are computed
STRICTLY from training-set tracks by that artist with `release_date < t`
(strict inequality via binary search `bisect_left`). Future releases and same-day
releases NEVER leak into historical artist features.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.features.base import BaseFeatureBlock


@dataclass
class _ArtistHistoryTimeline:
    """Precomputed cumulative timeline sorted strictly by ordinal release date."""

    dates_ord: list[int]
    cum_counts: list[int]
    cum_pop_sums: list[float]
    cum_hits: list[int]
    first_release_ord: int


def _to_ordinal_days(df: pd.DataFrame) -> np.ndarray:
    if "release_date" in df.columns:
        dt = pd.to_datetime(df["release_date"], errors="coerce")
    else:
        dt = pd.Series(pd.NaT, index=df.index)
    if "release_year" in df.columns:
        fallback = pd.to_datetime(
            df["release_year"].fillna(2000).astype(int).astype(str) + "-07-01",
            errors="coerce",
        )
        dt = dt.fillna(fallback)
    dt = dt.fillna(pd.Timestamp("2000-07-01"))
    return (dt - pd.Timestamp("1970-01-01")).dt.days.to_numpy(dtype=np.int64)


class ArtistFeatureBlock(BaseFeatureBlock):
    """Block C: Point-in-time historical artist metrics preventing temporal leakage."""

    block_id = "C"
    block_name = "artist"

    def __init__(self, hit_threshold: float = 75.0, prior_smoothing: float = 2.0) -> None:
        super().__init__()
        self.hit_threshold = hit_threshold
        self.prior_smoothing = prior_smoothing
        self._timelines: dict[str, _ArtistHistoryTimeline] = {}
        self._global_prior_pop: float = 40.0
        self._median_log_followers: float = 8.0

    def fit(self, df: pd.DataFrame, y: pd.Series | None = None) -> ArtistFeatureBlock:
        target = (
            pd.Series(y).to_numpy(dtype=np.float64)
            if y is not None
            else pd.to_numeric(df["popularity"], errors="coerce").to_numpy(dtype=np.float64)
        )
        self._global_prior_pop = float(np.nanmean(target)) if len(target) > 0 else 40.0

        followers = pd.to_numeric(
            df.get("artist_followers", pd.Series(0.0, index=df.index)), errors="coerce"
        ).fillna(0.0)
        log_f = np.log1p(np.clip(followers.to_numpy(dtype=np.float64), 0.0, None))
        self._median_log_followers = float(np.median(log_f)) if len(log_f) > 0 else 8.0

        ord_days = _to_ordinal_days(df)
        artists = df["artist_id"].fillna("unknown_artist").astype(str).to_numpy()

        # Group by artist and aggregate same-day releases so bisect_left(dates_ord, t)
        # strictly excludes all releases with release_date >= t.
        grouped: dict[str, dict[int, list[float]]] = {}
        for aid, day, pop in zip(artists, ord_days, target, strict=False):
            if np.isnan(pop):
                continue
            grouped.setdefault(aid, {}).setdefault(int(day), []).append(float(pop))

        self._timelines = {}
        for aid, date_map in grouped.items():
            sorted_days = sorted(date_map.keys())
            cum_counts: list[int] = []
            cum_sums: list[float] = []
            cum_hits: list[int] = []
            c_cnt = 0
            c_sum = 0.0
            c_hit = 0
            for d in sorted_days:
                vals = date_map[d]
                c_cnt += len(vals)
                c_sum += sum(vals)
                c_hit += sum(1 for v in vals if v >= self.hit_threshold)
                cum_counts.append(c_cnt)
                cum_sums.append(c_sum)
                cum_hits.append(c_hit)

            self._timelines[aid] = _ArtistHistoryTimeline(
                dates_ord=sorted_days,
                cum_counts=cum_counts,
                cum_pop_sums=cum_sums,
                cum_hits=cum_hits,
                first_release_ord=sorted_days[0],
            )

        self._feature_names = [
            "art_log_followers",
            "art_prior_track_count",
            "art_log_prior_tracks",
            "art_career_age_years",
            "art_prior_mean_popularity",
            "art_has_prior_hit",
            "art_is_cold_start",
        ]
        self._is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        self._check_is_fitted()
        n = len(df)
        ord_days = _to_ordinal_days(df)
        artists = df["artist_id"].fillna("unknown_artist").astype(str).to_numpy()

        if "artist_followers" in df.columns:
            raw_f = pd.to_numeric(df["artist_followers"], errors="coerce")
            log_followers = np.where(
                raw_f.isna(),
                self._median_log_followers,
                np.log1p(np.clip(raw_f.fillna(0.0).to_numpy(dtype=np.float64), 0.0, None)),
            )
        else:
            log_followers = np.full(n, self._median_log_followers, dtype=np.float64)

        prior_counts = np.zeros(n, dtype=np.float32)
        career_ages = np.zeros(n, dtype=np.float32)
        prior_means = np.full(n, self._global_prior_pop, dtype=np.float32)
        prior_hits = np.zeros(n, dtype=np.float32)
        cold_start = np.ones(n, dtype=np.float32)

        for i, (aid, cur_day) in enumerate(zip(artists, ord_days, strict=False)):
            tl = self._timelines.get(aid)
            if tl is None:
                continue
            # bisect_left finds first index >= cur_day; pos - 1 is strictly < cur_day!
            pos = bisect_left(tl.dates_ord, int(cur_day))
            if pos == 0:
                continue
            last_idx = pos - 1
            cnt = tl.cum_counts[last_idx]
            psum = tl.cum_pop_sums[last_idx]
            hits = tl.cum_hits[last_idx]

            prior_counts[i] = float(cnt)
            career_ages[i] = float(max(0, int(cur_day) - tl.first_release_ord) / 365.25)
            # Empirical Bayes smoothing toward global training prior for small-n history
            prior_means[i] = float(
                (psum + self.prior_smoothing * self._global_prior_pop)
                / (cnt + self.prior_smoothing)
            )
            prior_hits[i] = 1.0 if hits > 0 else 0.0
            cold_start[i] = 0.0

        out = pd.DataFrame(
            {
                "art_log_followers": log_followers.astype(np.float32),
                "art_prior_track_count": prior_counts,
                "art_log_prior_tracks": np.log1p(prior_counts).astype(np.float32),
                "art_career_age_years": career_ages,
                "art_prior_mean_popularity": prior_means,
                "art_has_prior_hit": prior_hits,
                "art_is_cold_start": cold_start,
            },
            index=df.index,
        )
        return out[self._feature_names]
