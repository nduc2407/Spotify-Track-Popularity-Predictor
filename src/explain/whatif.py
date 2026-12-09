"""What-If Counterfactual Simulator & Higher-Popularity Track Recommender (Section 9 & 10.1)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.features.base import FeaturePipeline

WHATIF_DISCLAIMER = (
    "Note: What-if predictions reflect observational correlations learned by the model, "
    "NOT causal effects of editing audio production parameters."
)

EDITABLE_BOUNDS: dict[str, tuple[float, float]] = {
    "danceability": (0.0, 1.0),
    "energy": (0.0, 1.0),
    "valence": (0.0, 1.0),
    "acousticness": (0.0, 1.0),
    "instrumentalness": (0.0, 1.0),
    "liveness": (0.0, 1.0),
    "speechiness": (0.0, 1.0),
    "loudness": (-60.0, 5.0),
    "tempo": (40.0, 240.0),
    "duration_ms": (30_000.0, 900_000.0),
}


class WhatIfSimulator:
    """Simulate prediction changes when modifying track attributes within physical domain bounds."""

    def __init__(self, feature_pipeline: FeaturePipeline, predictor: Any) -> None:
        self.feature_pipeline = feature_pipeline
        self.predictor = predictor

    def _predict_df(self, df: pd.DataFrame) -> np.ndarray:
        feat_df = self.feature_pipeline.transform(df)
        if hasattr(self.predictor, "net_"):
            mods = self.feature_pipeline.split_modalities(feat_df)
            return np.asarray(self.predictor.predict(mods), dtype=np.float32)
        return np.asarray(
            self.predictor.predict(feat_df.to_numpy(dtype=np.float32)), dtype=np.float32
        )

    def simulate(
        self, base_track_row: dict[str, Any] | pd.DataFrame, changes: dict[str, float]
    ) -> dict[str, Any]:
        """Apply bounded parameter overrides and return original vs counterfactual prediction."""
        if isinstance(base_track_row, dict):
            orig_df = pd.DataFrame([base_track_row])
        else:
            orig_df = base_track_row.iloc[:1].copy().reset_index(drop=True)

        mod_df = orig_df.copy()
        applied_changes: dict[str, dict[str, float]] = {}

        for col, new_val in changes.items():
            if col not in EDITABLE_BOUNDS:
                allowed = sorted(EDITABLE_BOUNDS)
                raise ValueError(
                    f"Column '{col}' is not editable in What-If mode. Allowed: {allowed}"
                )
            lo, hi = EDITABLE_BOUNDS[col]
            clamped = float(np.clip(new_val, lo, hi))
            old_val = float(orig_df[col].iloc[0]) if col in orig_df.columns else 0.0
            mod_df[col] = clamped
            applied_changes[col] = {"from": old_val, "to": clamped}

        orig_score = float(self._predict_df(orig_df)[0])
        new_score = float(self._predict_df(mod_df)[0])

        return {
            "original_popularity": orig_score,
            "new_popularity": new_score,
            "delta": new_score - orig_score,
            "applied_changes": applied_changes,
            "disclaimer": WHATIF_DISCLAIMER,
        }


class SimilarTrackRecommender:
    """Recommend k nearest neighbor tracks in feature/embedding space with higher popularity."""

    def __init__(self, catalog_df: pd.DataFrame, feature_matrix: np.ndarray) -> None:
        self.catalog = catalog_df.reset_index(drop=True).copy()
        mat = np.nan_to_num(np.asarray(feature_matrix, dtype=np.float32), nan=0.0)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms < 1e-8] = 1.0
        self.normalized_vectors = mat / norms
        self._id_to_idx = {
            str(tid): idx for idx, tid in enumerate(self.catalog["track_id"].astype(str))
        }

    def find_similar_higher_popularity(self, track_id: str, k: int = 5) -> list[dict[str, Any]]:
        """Return up to k nearest tracks whose popularity exceeds the query track's popularity."""
        if track_id not in self._id_to_idx:
            raise KeyError(f"track_id '{track_id}' not found in recommender catalog.")

        q_idx = self._id_to_idx[track_id]
        q_vec = self.normalized_vectors[q_idx]
        q_pop = float(self.catalog.loc[q_idx, "popularity"])

        sims = self.normalized_vectors @ q_vec
        higher_mask = self.catalog["popularity"].to_numpy(dtype=np.float32) > q_pop
        higher_mask[q_idx] = False

        candidate_indices = np.where(higher_mask)[0]
        if len(candidate_indices) == 0:
            # Fallback to most similar tracks overall if query track already has max popularity
            candidate_indices = np.array([i for i in range(len(self.catalog)) if i != q_idx])

        ordered = candidate_indices[np.argsort(-sims[candidate_indices])][:k]
        results: list[dict[str, Any]] = []
        for idx in ordered:
            row = self.catalog.iloc[idx]
            results.append(
                {
                    "track_id": str(row["track_id"]),
                    "track_name": str(row.get("track_name", "")),
                    "artist_name": str(row.get("artist_name", "")),
                    "genre": str(row.get("genre", "")),
                    "popularity": float(row["popularity"]),
                    "similarity": float(sims[idx]),
                }
            )
        return results
