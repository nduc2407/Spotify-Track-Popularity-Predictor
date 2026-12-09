"""Splitting Strategies S1-S4 and Holdout Isolation (Section 7.1).

Strategies:
- S1_random: Standard shuffled K-Fold (optimistic leakage benchmark)
- S2_group_artist: GroupKFold by `artist_id` (zero artist overlap -> cold-start generalization)
- S3_temporal: Chronological split (`train < cutoff_year`, `val >= cutoff_year`, rolling windows)
- S4_group_genre: Leave-genre-out / GroupKFold by `genre` (cross-genre transfer)
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def isolate_holdout_test(
    df: pd.DataFrame,
    test_size: float = 0.15,
    strategy: str = "group_artist",
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carve out a locked final test set once at the start of the project."""
    rng = np.random.default_rng(seed)
    n = len(df)
    if n < 5:
        raise ValueError("Dataset too small to isolate holdout test set.")

    if strategy == "group_artist" and "artist_id" in df.columns:
        unique_artists = np.array(sorted(df["artist_id"].astype(str).unique()))
        rng.shuffle(unique_artists)
        n_test_groups = max(1, int(round(len(unique_artists) * test_size)))
        test_artists = set(unique_artists[:n_test_groups])
        is_test = df["artist_id"].astype(str).isin(test_artists).to_numpy()
    elif strategy == "temporal" and "release_year" in df.columns:
        q_year = float(np.quantile(df["release_year"], 1.0 - test_size))
        is_test = (df["release_year"] >= q_year).to_numpy()
        if is_test.all() or (~is_test).all():
            idx = rng.permutation(n)
            is_test = np.zeros(n, dtype=bool)
            is_test[idx[: max(1, int(n * test_size))]] = True
    else:
        idx = rng.permutation(n)
        is_test = np.zeros(n, dtype=bool)
        is_test[idx[: max(1, int(round(n * test_size)))]] = True

    train_val = df.loc[~is_test].reset_index(drop=True)
    holdout_test = df.loc[is_test].reset_index(drop=True)
    return train_val, holdout_test


def _balanced_group_kfold(
    groups: np.ndarray, n_splits: int, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic greedy balanced GroupKFold guaranteeing zero group overlap across folds."""
    unique_g, counts = np.unique(groups.astype(str), return_counts=True)
    effective_k = min(n_splits, len(unique_g))
    if effective_k < 2:
        raise ValueError(f"Need at least 2 distinct groups for GroupKFold, got {len(unique_g)}.")

    # Sort groups by size descending (with seeded tie-break shuffle) for balanced fold sizes
    rng = np.random.default_rng(seed)
    jitter = rng.random(len(unique_g))
    order = np.lexsort((jitter, -counts))

    fold_totals = np.zeros(effective_k, dtype=np.int64)
    group_to_fold: dict[str, int] = {}
    for idx in order:
        g_name = str(unique_g[idx])
        target_fold = int(np.argmin(fold_totals))
        group_to_fold[g_name] = target_fold
        fold_totals[target_fold] += int(counts[idx])

    sample_folds = np.array([group_to_fold[str(g)] for g in groups], dtype=np.int64)
    all_indices = np.arange(len(groups))
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for f in range(effective_k):
        val_idx = all_indices[sample_folds == f]
        tr_idx = all_indices[sample_folds != f]
        if len(tr_idx) > 0 and len(val_idx) > 0:
            splits.append((tr_idx, val_idx))
    return splits


def generate_cv_splits(
    df: pd.DataFrame,
    strategy: str = "S2_group_artist",
    n_splits: int = 5,
    seed: int = 42,
    cutoff_year: int | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate `(train_indices, val_indices)` pairs for S1, S2, S3, or S4."""
    n = len(df)
    all_idx = np.arange(n)

    if strategy in {"S1_random", "random", "kfold"}:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        folds = np.array_split(perm, min(n_splits, n))
        return [
            (np.setdiff1d(all_idx, f_idx, assume_unique=False), np.sort(f_idx))
            for f_idx in folds
            if len(f_idx) > 0 and len(f_idx) < n
        ]

    if strategy in {"S2_group_artist", "group_artist"}:
        return _balanced_group_kfold(df["artist_id"].to_numpy(), n_splits=n_splits, seed=seed)

    if strategy in {"S3_temporal", "temporal"}:
        years = pd.to_numeric(df["release_year"], errors="coerce").to_numpy()
        unique_years = np.sort(np.unique(years[~np.isnan(years)]))
        if len(unique_years) < 2:
            raise ValueError("Temporal split requires at least 2 distinct release years.")

        if cutoff_year is not None and (years < cutoff_year).any() and (years >= cutoff_year).any():
            # Rolling expanding windows ending around and after cutoff_year
            candidate_cutoffs = [
                y for y in unique_years[1:] if (years < y).sum() >= max(5, n // 10)
            ]
            chosen = candidate_cutoffs[-min(n_splits, len(candidate_cutoffs)) :]
            if cutoff_year not in chosen:
                chosen = [int(cutoff_year)] + [int(c) for c in chosen if c != cutoff_year]
                chosen = sorted(set(chosen))[:n_splits]
        else:
            candidate_cutoffs = list(unique_years[1:])
            step = max(1, len(candidate_cutoffs) // min(n_splits, len(candidate_cutoffs)))
            chosen = candidate_cutoffs[::step][:n_splits]

        splits: list[tuple[np.ndarray, np.ndarray]] = []
        for idx_c, c_yr in enumerate(chosen):
            tr_idx = all_idx[years < c_yr]
            if idx_c + 1 < len(chosen):
                next_yr = chosen[idx_c + 1]
                va_idx = all_idx[(years >= c_yr) & (years < next_yr)]
            else:
                va_idx = all_idx[years >= c_yr]
            if len(tr_idx) > 0 and len(va_idx) > 0:
                splits.append((tr_idx, va_idx))
        return splits

    if strategy in {"S4_group_genre", "group_genre", "leave_genre_out"}:
        genres = df.get("genre", pd.Series("unknown", index=df.index)).fillna("unknown").to_numpy()
        unique_genres = np.unique(genres.astype(str))
        k = min(n_splits, len(unique_genres))
        return _balanced_group_kfold(genres, n_splits=k, seed=seed)

    raise ValueError(f"Unknown split strategy: {strategy}")
