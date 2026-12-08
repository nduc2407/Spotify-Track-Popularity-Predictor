"""Block D: Album & Record Label Features (album_type, track position, major/indie, label country).

Anti-leakage guarantee: Label/country historical statistics are aggregated strictly point-in-time
(release_date < current_track_release_date) on training data.
"""

from __future__ import annotations

from bisect import bisect_left

import numpy as np
import pandas as pd

from src.features.artist import _to_ordinal_days
from src.features.base import BaseFeatureBlock

DEFAULT_MAJOR_KEYWORDS = [
    "universal",
    "sony",
    "warner",
    "columbia",
    "atlantic",
    "interscope",
    "republic",
    "capitol",
    "rca",
    "def jam",
]


class AlbumFeatureBlock(BaseFeatureBlock):
    """Block D: Album structure and point-in-time record label features."""

    block_id = "D"
    block_name = "album"

    def __init__(self, major_label_keywords: list[str] | None = None) -> None:
        super().__init__()
        self.major_keywords = [
            kw.lower() for kw in (major_label_keywords or DEFAULT_MAJOR_KEYWORDS)
        ]
        self._country_freq: dict[str, float] = {}
        self._label_timelines: dict[str, tuple[list[int], list[int], list[float]]] = {}
        self._global_prior: float = 40.0

    def _is_major(self, labels: pd.Series) -> pd.Series:
        lowered = labels.fillna("").astype(str).str.lower()
        mask = pd.Series(False, index=labels.index)
        for kw in self.major_keywords:
            mask = mask | lowered.str.contains(kw, regex=False)
        return mask.astype(np.float32)

    def fit(self, df: pd.DataFrame, y: pd.Series | None = None) -> AlbumFeatureBlock:
        target = (
            pd.Series(y).to_numpy(dtype=np.float64)
            if y is not None
            else pd.to_numeric(df["popularity"], errors="coerce").to_numpy(dtype=np.float64)
        )
        self._global_prior = float(np.nanmean(target)) if len(target) > 0 else 40.0

        countries = (
            df.get("label_country", pd.Series("UNK", index=df.index))
            .fillna("UNK")
            .astype(str)
        )
        freqs = countries.value_counts(normalize=True)
        self._country_freq = {str(k): float(v) for k, v in freqs.items()}

        # Build point-in-time timelines per record_label
        ord_days = _to_ordinal_days(df)
        labels = (
            df.get("record_label", pd.Series("unknown_label", index=df.index))
            .fillna("unknown_label")
            .astype(str)
            .str.lower()
            .to_numpy()
        )
        grouped: dict[str, dict[int, list[float]]] = {}
        for lbl, day, pop in zip(labels, ord_days, target, strict=False):
            if np.isnan(pop):
                continue
            grouped.setdefault(lbl, {}).setdefault(int(day), []).append(float(pop))

        self._label_timelines = {}
        for lbl, dmap in grouped.items():
            sdays = sorted(dmap.keys())
            ccnt: list[int] = []
            csum: list[float] = []
            rc = 0
            rs = 0.0
            for d in sdays:
                vals = dmap[d]
                rc += len(vals)
                rs += sum(vals)
                ccnt.append(rc)
                csum.append(rs)
            self._label_timelines[lbl] = (sdays, ccnt, csum)

        self._feature_names = [
            "alb_is_single",
            "alb_is_album",
            "alb_is_compilation",
            "alb_track_number",
            "alb_total_tracks",
            "alb_relative_pos",
            "alb_is_major_label",
            "alb_country_freq",
            "alb_country_is_anglo",
            "alb_label_prior_mean_pop",
        ]
        self._is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        self._check_is_fitted()
        album_type = (
            df.get("album_type", pd.Series("single", index=df.index))
            .fillna("single")
            .astype(str)
            .str.lower()
        )
        track_num = (
            pd.to_numeric(df.get("track_number", 1), errors="coerce").fillna(1.0).clip(lower=1.0)
        )
        total_tracks = (
            pd.to_numeric(df.get("total_tracks", 1), errors="coerce").fillna(1.0).clip(lower=1.0)
        )
        total_tracks = np.maximum(total_tracks, track_num)

        countries = (
            df.get("label_country", pd.Series("UNK", index=df.index))
            .fillna("UNK")
            .astype(str)
            .str.upper()
        )
        labels_series = df.get("record_label", pd.Series("unknown_label", index=df.index))

        ord_days = _to_ordinal_days(df)
        label_keys = labels_series.fillna("unknown_label").astype(str).str.lower().to_numpy()
        prior_label_pop = np.full(len(df), self._global_prior, dtype=np.float32)
        for i, (lbl, day) in enumerate(zip(label_keys, ord_days, strict=False)):
            tl = self._label_timelines.get(lbl)
            if tl is None:
                continue
            sdays, ccnt, csum = tl
            pos = bisect_left(sdays, int(day))
            if pos > 0:
                cnt = ccnt[pos - 1]
                psum = csum[pos - 1]
                prior_label_pop[i] = float((psum + 5.0 * self._global_prior) / (cnt + 5.0))

        out = pd.DataFrame(
            {
                "alb_is_single": (album_type == "single").astype(np.float32),
                "alb_is_album": (album_type == "album").astype(np.float32),
                "alb_is_compilation": (album_type == "compilation").astype(np.float32),
                "alb_track_number": track_num.astype(np.float32),
                "alb_total_tracks": total_tracks.astype(np.float32),
                "alb_relative_pos": (track_num / total_tracks).astype(np.float32),
                "alb_is_major_label": self._is_major(labels_series),
                "alb_country_freq": countries.map(self._country_freq)
                .fillna(0.0)
                .astype(np.float32),
                "alb_country_is_anglo": countries.isin({"US", "GB", "CA", "AU"}).astype(
                    np.float32
                ),
                "alb_label_prior_mean_pop": prior_label_pop,
            },
            index=df.index,
        )
        return out[self._feature_names]
