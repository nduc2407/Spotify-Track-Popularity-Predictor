"""Temporal Popularity Trajectory Forecasting (Section 6.4 & Experiment E9).

Predicts future popularity `y_{t+k}` (e.g. k = 4, 12 weeks post-release) from:
- Early weekly snapshots (`week_0 .. week_{H-1}`) + lag velocity & acceleration features
- Static track content/artist features
Supports both Tabular Lag Forecaster (LightGBM/Ridge) and Sequence RNN (GRU/LSTM).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.tabular import TabularPopularityModel


def build_temporal_lag_dataset(
    snapshots_df: pd.DataFrame,
    static_features_df: pd.DataFrame | None = None,
    history_weeks: int = 4,
    horizon_k: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Construct `(lag_seq, flat_features, target_y, track_ids)` for horizon `t + k`.

    Expects `snapshots_df` with columns: `track_id`, `weeks_since_release`, `popularity`.
    Predicts popularity at `week = (history_weeks - 1) + horizon_k`.
    """
    target_week = (history_weeks - 1) + horizon_k
    pivoted = snapshots_df.pivot_table(
        index="track_id", columns="weeks_since_release", values="popularity", aggfunc="mean"
    )

    needed_weeks = list(range(history_weeks))
    if target_week not in pivoted.columns or not all(w in pivoted.columns for w in needed_weeks):
        raise ValueError(
            f"Snapshots missing required history weeks {needed_weeks} or target week {target_week}."
        )

    valid = pivoted.dropna(subset=needed_weeks + [target_week]).copy()
    track_ids = [str(tid) for tid in valid.index]
    seq = valid[needed_weeks].to_numpy(dtype=np.float32)  # [N, H]
    y_target = valid[target_week].to_numpy(dtype=np.float32)

    # Engineer lag summary & velocity features
    velocity = seq[:, -1] - seq[:, 0]
    last_step = seq[:, -1] - seq[:, -2] if history_weeks >= 2 else np.zeros(len(seq))
    lag_mean = seq.mean(axis=1)
    lag_max = seq.max(axis=1)
    engineered = np.column_stack([seq, velocity, last_step, lag_mean, lag_max]).astype(np.float32)

    if static_features_df is not None and "track_id" in static_features_df.columns:
        indexed_static = static_features_df.set_index("track_id")
        num_cols = [
            c for c in indexed_static.columns if pd.api.types.is_numeric_dtype(indexed_static[c])
        ]
        aligned = indexed_static.reindex(track_ids)[num_cols].fillna(0.0).to_numpy(dtype=np.float32)
        flat_features = np.hstack([engineered, aligned])
    else:
        flat_features = engineered

    return seq, flat_features, y_target, track_ids


class _SequenceTrajectoryNet(nn.Module):
    """GRU/LSTM encoder over early popularity trajectory fused with static track features."""

    def __init__(
        self,
        static_dim: int,
        rnn_type: str = "gru",
        hidden_dim: int = 32,
        num_layers: int = 1,
    ) -> None:
        super().__init__()
        rnn_cls = nn.GRU if rnn_type.lower() == "gru" else nn.LSTM
        self.rnn = rnn_cls(
            input_size=1,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + static_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, seq: torch.Tensor, static_x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(seq.unsqueeze(-1))  # [B, H, hidden]
        last_h = out[:, -1, :]
        fused = torch.cat([last_h, static_x], dim=-1)
        return self.head(fused).squeeze(-1)


class TemporalPopularityForecaster:
    """Forecast popularity trajectory at week t+k using lag boosting or GRU/LSTM."""

    def __init__(
        self,
        mode: str = "lag_tabular",
        rnn_type: str = "gru",
        hidden_dim: int = 32,
        epochs: int = 30,
        lr: float = 1e-3,
        seed: int = 42,
    ) -> None:
        self.mode = mode
        self.rnn_type = rnn_type
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self._tab_model: TabularPopularityModel | None = None
        self._seq_net: _SequenceTrajectoryNet | None = None

    def fit(
        self, seq_x: np.ndarray, flat_x: np.ndarray, y: np.ndarray
    ) -> TemporalPopularityForecaster:
        if self.mode == "lag_tabular":
            self._tab_model = TabularPopularityModel(family="lightgbm", seed=self.seed)
            self._tab_model.fit(flat_x, y)
            return self

        torch.manual_seed(self.seed)
        net = _SequenceTrajectoryNet(
            static_dim=flat_x.shape[1], rnn_type=self.rnn_type, hidden_dim=self.hidden_dim
        )
        ds = TensorDataset(
            torch.as_tensor(seq_x / 100.0, dtype=torch.float32),
            torch.as_tensor(np.nan_to_num(flat_x, nan=0.0), dtype=torch.float32),
            torch.as_tensor(y, dtype=torch.float32),
        )
        loader = DataLoader(ds, batch_size=min(64, max(1, len(y))), shuffle=True)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr)
        loss_fn = nn.HuberLoss(delta=8.0)

        net.train()
        for _ in range(self.epochs):
            for b_seq, b_flat, b_y in loader:
                opt.zero_grad()
                pred = net(b_seq, b_flat)
                loss = loss_fn(pred, b_y)
                loss.backward()
                opt.step()

        net.eval()
        self._seq_net = net
        return self

    def predict(self, seq_x: np.ndarray, flat_x: np.ndarray) -> np.ndarray:
        if self.mode == "lag_tabular":
            if self._tab_model is None:
                raise RuntimeError("Temporal forecaster not fitted.")
            return np.clip(self._tab_model.predict(flat_x), 0.0, 100.0)

        if self._seq_net is None:
            raise RuntimeError("Sequence temporal forecaster not fitted.")
        with torch.no_grad():
            preds = self._seq_net(
                torch.as_tensor(seq_x / 100.0, dtype=torch.float32),
                torch.as_tensor(np.nan_to_num(flat_x, nan=0.0), dtype=torch.float32),
            )
        return np.clip(preds.cpu().numpy(), 0.0, 100.0).astype(np.float32)
