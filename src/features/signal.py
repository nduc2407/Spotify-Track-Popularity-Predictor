"""Block F: Raw Audio Signal Features (30s Log-Mel Spectrogram & Pretrained Audio Embeddings).

Anti-leakage & ToS compliance guarantee:
- Consumes cached embeddings (MERT/CLAP/PANNs) or transient waveforms without storing raw audio.
- PCA projection is fit strictly on training data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.base import BaseFeatureBlock, LinearPCAReducer


def compute_log_mel_summary(
    waveform: np.ndarray,
    sample_rate: int = 22050,
    n_mels: int = 64,
) -> dict[str, float]:
    """Extract compact log-mel spectrogram summary statistics from a 30s audio preview in memory."""
    y = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if y.size == 0:
        return {f"audio_emb_{i}": 0.0 for i in range(n_mels)}

    try:
        import librosa

        mel = librosa.feature.melspectrogram(y=y, sr=sample_rate, n_mels=n_mels)
        log_mel = librosa.power_to_db(mel, ref=np.max)
        means = log_mel.mean(axis=1)
    except ImportError:
        # Lightweight FFT power-band fallback when librosa is not installed
        frame_len = min(2048, y.size)
        spec = np.abs(
            np.fft.rfft(y[: frame_len * max(1, y.size // frame_len)].reshape(-1, frame_len), axis=1)
        )
        log_spec = np.log1p(spec)
        splits = np.array_split(log_spec.mean(axis=0), n_mels)
        means = np.array([float(s.mean()) if s.size > 0 else 0.0 for s in splits], dtype=np.float32)

    return {f"audio_emb_{i}": float(val) for i, val in enumerate(means)}


class SignalFeatureBlock(BaseFeatureBlock):
    """Block F: Pretrained audio backbone embeddings (MERT/CLAP/PANNs) with train-fitted PCA."""

    block_id = "F"
    block_name = "signal"

    def __init__(self, pca_components: int = 64) -> None:
        super().__init__()
        self.pca_components = pca_components
        self._emb_cols: list[str] = []
        self._pca = LinearPCAReducer(n_components=pca_components)

    def _detect_emb_cols(self, df: pd.DataFrame) -> list[str]:
        return sorted(
            [c for c in df.columns if c.startswith("audio_emb_")],
            key=lambda name: int(name.split("_")[-1]) if name.split("_")[-1].isdigit() else 0,
        )

    def fit(self, df: pd.DataFrame, y: pd.Series | None = None) -> SignalFeatureBlock:
        self._emb_cols = self._detect_emb_cols(df)
        if self._emb_cols:
            emb_mat = df[self._emb_cols].fillna(0.0).to_numpy(dtype=np.float64)
            self._pca.fit(emb_mat)
            pca_names = [f"sig_pca_{i}" for i in range(self._pca.effective_dim_)]
        else:
            pca_names = []

        self._feature_names = ["sig_has_preview"] + pca_names
        self._is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        self._check_is_fitted()
        if self._emb_cols:
            emb_mat = np.zeros((len(df), len(self._emb_cols)), dtype=np.float64)
            present_any = np.zeros(len(df), dtype=bool)
            for idx, col in enumerate(self._emb_cols):
                if col in df.columns:
                    vals = pd.to_numeric(df[col], errors="coerce")
                    present_any |= ~vals.isna().to_numpy()
                    emb_mat[:, idx] = vals.fillna(0.0).to_numpy()
            has_preview = (present_any & (np.linalg.norm(emb_mat, axis=1) > 1e-8)).astype(
                np.float32
            )
            projected = self._pca.transform(emb_mat)
            out = pd.DataFrame(
                projected,
                columns=[f"sig_pca_{i}" for i in range(self._pca.effective_dim_)],
                index=df.index,
            )
            out.insert(0, "sig_has_preview", has_preview)
        else:
            out = pd.DataFrame(
                {"sig_has_preview": np.zeros(len(df), dtype=np.float32)}, index=df.index
            )

        return out[self._feature_names]
