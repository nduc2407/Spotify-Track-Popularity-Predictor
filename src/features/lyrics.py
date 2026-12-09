"""Block E: Lyrics Statistical & Multilingual Embedding Features.

Anti-leakage & ethical guarantee:
- Consumes ONLY pre-extracted numeric statistics and embedding vectors (`lyrics_emb_*`),
  NEVER storing or reading raw lyrics text.
- PCA dimensionality reduction (32-64 dims) is fit strictly on training fold embeddings.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.base import BaseFeatureBlock, LinearPCAReducer


class LyricsFeatureBlock(BaseFeatureBlock):
    """Block E: Lexical statistics, sentiment, topic encoding, and train-fitted PCA embeddings."""

    block_id = "E"
    block_name = "lyrics"

    def __init__(self, pca_components: int = 32) -> None:
        super().__init__()
        self.pca_components = pca_components
        self._emb_cols: list[str] = []
        self._pca = LinearPCAReducer(n_components=pca_components)
        self._stat_means: dict[str, float] = {}
        self._stat_stds: dict[str, float] = {}

    def _detect_emb_cols(self, df: pd.DataFrame) -> list[str]:
        return sorted(
            [c for c in df.columns if c.startswith("lyrics_emb_")],
            key=lambda name: int(name.split("_")[-1]) if name.split("_")[-1].isdigit() else 0,
        )

    def _extract_stats(self, df: pd.DataFrame) -> pd.DataFrame:
        n = len(df)
        wc = pd.to_numeric(
            df.get("lyrics_word_count", pd.Series(np.nan, index=df.index)), errors="coerce"
        )
        ttr = pd.to_numeric(
            df.get("lyrics_ttr", pd.Series(np.nan, index=df.index)), errors="coerce"
        )
        sent = pd.to_numeric(
            df.get("lyrics_sentiment", pd.Series(np.nan, index=df.index)), errors="coerce"
        )
        topic = pd.to_numeric(
            df.get("lyrics_topic_id", pd.Series(0, index=df.index)), errors="coerce"
        ).fillna(0.0)
        has_lyrics = (~wc.isna() & (wc.fillna(0) > 0)).astype(np.float32)

        return pd.DataFrame(
            {
                "lyr_has_lyrics": has_lyrics
                if len(has_lyrics) == n
                else np.zeros(n, dtype=np.float32),
                "lyr_log_word_count": np.log1p(wc.clip(lower=0.0)),
                "lyr_ttr": ttr,
                "lyr_sentiment": sent,
                "lyr_topic_id": topic,
            },
            index=df.index,
        )

    def fit(self, df: pd.DataFrame, y: pd.Series | None = None) -> LyricsFeatureBlock:
        stats_df = self._extract_stats(df)
        self._stat_means = {}
        self._stat_stds = {}
        for col in ("lyr_log_word_count", "lyr_ttr", "lyr_sentiment"):
            m = float(stats_df[col].mean())
            s = float(stats_df[col].std(ddof=0))
            self._stat_means[col] = 0.0 if np.isnan(m) else m
            self._stat_stds[col] = 1.0 if (np.isnan(s) or s < 1e-8) else s

        self._emb_cols = self._detect_emb_cols(df)
        if self._emb_cols:
            emb_mat = df[self._emb_cols].fillna(0.0).to_numpy(dtype=np.float64)
            self._pca.fit(emb_mat)
            pca_names = [f"lyr_pca_{i}" for i in range(self._pca.effective_dim_)]
        else:
            pca_names = []

        self._feature_names = list(stats_df.columns) + pca_names
        self._is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        self._check_is_fitted()
        stats_df = self._extract_stats(df)
        for col in ("lyr_log_word_count", "lyr_ttr", "lyr_sentiment"):
            filled = stats_df[col].fillna(self._stat_means[col])
            stats_df[col] = ((filled - self._stat_means[col]) / self._stat_stds[col]).astype(
                np.float32
            )
        stats_df["lyr_topic_id"] = stats_df["lyr_topic_id"].astype(np.float32)

        if self._emb_cols:
            emb_mat = np.zeros((len(df), len(self._emb_cols)), dtype=np.float64)
            for idx, col in enumerate(self._emb_cols):
                if col in df.columns:
                    emb_mat[:, idx] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy()
            projected = self._pca.transform(emb_mat)
            pca_df = pd.DataFrame(
                projected,
                columns=[f"lyr_pca_{i}" for i in range(self._pca.effective_dim_)],
                index=df.index,
            )
            out = pd.concat([stats_df, pca_df], axis=1)
        else:
            out = stats_df

        return out[self._feature_names]
