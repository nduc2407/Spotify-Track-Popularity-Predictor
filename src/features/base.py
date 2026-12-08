"""Base abstractions and composable orchestrator for modular anti-leakage feature blocks."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class BaseFeatureBlock(ABC):
    """Abstract feature block supporting strict fit-on-train / transform-on-eval semantics."""

    block_id: str = ""
    block_name: str = ""

    def __init__(self) -> None:
        self._is_fitted: bool = False
        self._feature_names: list[str] = []

    @property
    def feature_names(self) -> list[str]:
        return list(self._feature_names)

    def _check_is_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError(
                f"Feature block '{self.block_id}:{self.block_name}' must be fitted on train first."
            )

    @abstractmethod
    def fit(self, df: pd.DataFrame, y: pd.Series | None = None) -> BaseFeatureBlock:
        """Fit block statistics exclusively on training fold data."""

    @abstractmethod
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform arbitrary fold data using previously fitted training statistics."""

    def fit_transform(self, df: pd.DataFrame, y: pd.Series | None = None) -> pd.DataFrame:
        """Fit on train and return transformed training features (override for OOF encodings)."""
        return self.fit(df, y).transform(df)


class LinearPCAReducer:
    """Deterministic SVD-based PCA fitted strictly on training embeddings (no sklearn dependency required)."""

    def __init__(self, n_components: int = 32) -> None:
        self.n_components = n_components
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.effective_dim_: int = 0

    def fit(self, x: np.ndarray) -> LinearPCAReducer:
        arr = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0)
        self.mean_ = arr.mean(axis=0, keepdims=True)
        centered = arr - self.mean_
        k = min(self.n_components, centered.shape[0], centered.shape[1])
        if k == 0:
            self.effective_dim_ = 0
            self.components_ = np.zeros((0, arr.shape[1]), dtype=np.float64)
            return self
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        # Enforce deterministic sign convention on singular vectors
        max_abs_cols = np.argmax(np.abs(vt), axis=1)
        signs = np.sign(vt[np.arange(vt.shape[0]), max_abs_cols])
        signs[signs == 0] = 1.0
        vt = vt * signs[:, None]
        self.components_ = vt[:k]
        self.effective_dim_ = k
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.components_ is None:
            raise RuntimeError("LinearPCAReducer must be fitted before transform.")
        arr = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0)
        if self.effective_dim_ == 0:
            return np.zeros((arr.shape[0], 0), dtype=np.float32)
        projected = (arr - self.mean_) @ self.components_.T
        return projected.astype(np.float32)


class FeaturePipeline:
    """Composable multi-block feature pipeline supporting ablation toggles and block mapping."""

    def __init__(self, blocks: list[BaseFeatureBlock]) -> None:
        if not blocks:
            raise ValueError("FeaturePipeline requires at least one enabled feature block.")
        self.blocks = blocks
        self.block_feature_map: dict[str, list[str]] = {}
        self._is_fitted = False

    @property
    def enabled_block_ids(self) -> list[str]:
        return [b.block_id for b in self.blocks]

    @property
    def feature_names(self) -> list[str]:
        cols: list[str] = []
        for b in self.blocks:
            cols.extend(b.feature_names)
        return cols

    def fit(self, df: pd.DataFrame, y: pd.Series | None = None) -> FeaturePipeline:
        self.block_feature_map = {}
        for block in self.blocks:
            block.fit(df, y)
            self.block_feature_map[block.block_id] = block.feature_names
        self._is_fitted = True
        return self

    def fit_transform(self, df: pd.DataFrame, y: pd.Series | None = None) -> pd.DataFrame:
        frames: list[pd.DataFrame] = []
        self.block_feature_map = {}
        for block in self.blocks:
            part = block.fit_transform(df, y).reset_index(drop=True)
            self.block_feature_map[block.block_id] = list(part.columns)
            frames.append(part)
        self._is_fitted = True
        return pd.concat(frames, axis=1)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError("FeaturePipeline must be fitted before transform.")
        frames = [block.transform(df).reset_index(drop=True) for block in self.blocks]
        return pd.concat(frames, axis=1)

    def split_modalities(
        self, features_df: pd.DataFrame
    ) -> dict[str, np.ndarray]:
        """Partition transformed features into tabular (A-D), lyrics (E), and audio (F) arrays."""
        tab_cols: list[str] = []
        for bid in ("A", "B", "C", "D"):
            tab_cols.extend(self.block_feature_map.get(bid, []))
        lyr_cols = self.block_feature_map.get("E", [])
        aud_cols = self.block_feature_map.get("F", [])

        n = len(features_df)
        return {
            "tabular": (
                features_df[tab_cols].to_numpy(dtype=np.float32)
                if tab_cols
                else np.zeros((n, 0), dtype=np.float32)
            ),
            "lyrics": (
                features_df[lyr_cols].to_numpy(dtype=np.float32)
                if lyr_cols
                else np.zeros((n, 0), dtype=np.float32)
            ),
            "audio": (
                features_df[aud_cols].to_numpy(dtype=np.float32)
                if aud_cols
                else np.zeros((n, 0), dtype=np.float32)
            ),
        }
