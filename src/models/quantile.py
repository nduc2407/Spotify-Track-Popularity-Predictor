"""Quantile Regression & Conformalized Prediction Intervals (Section 6.3 & Experiment E11).

Supports:
- Multi-quantile prediction (`q = [0.1, 0.5, 0.9]`) via LightGBM quantile objective or
  PyTorch Pinball Loss network.
- Conformalized Quantile Regression (CQR) guaranteeing finite-sample marginal coverage `1 - alpha`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class _PinballQuantileNet(nn.Module):
    """Multi-quantile neural head trained with exact pinball loss."""

    def __init__(self, in_dim: int, n_quantiles: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, n_quantiles),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class QuantilePopularityModel:
    """Predict lower, median, and upper popularity quantiles (e.g. q = 0.1, 0.5, 0.9)."""

    def __init__(
        self,
        quantiles: tuple[float, ...] = (0.1, 0.5, 0.9),
        epochs: int = 35,
        lr: float = 2e-3,
        seed: int = 42,
    ) -> None:
        self.quantiles = tuple(sorted(quantiles))
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self._lgb_models: dict[float, Any] = {}
        self._torch_net: _PinballQuantileNet | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> QuantilePopularityModel:
        x_arr = np.nan_to_num(np.asarray(x, dtype=np.float32), nan=0.0)
        y_arr = np.asarray(y, dtype=np.float32)

        try:
            import lightgbm as lgb

            self._lgb_models = {}
            for q in self.quantiles:
                reg = lgb.LGBMRegressor(
                    objective="quantile",
                    alpha=q,
                    n_estimators=250,
                    learning_rate=0.05,
                    num_leaves=31,
                    random_state=self.seed,
                    verbose=-1,
                )
                reg.fit(x_arr, y_arr)
                self._lgb_models[q] = reg
            return self
        except ImportError:
            pass

        # PyTorch Pinball Loss fallback
        torch.manual_seed(self.seed)
        net = _PinballQuantileNet(x_arr.shape[1], len(self.quantiles))
        q_tensor = torch.tensor(self.quantiles, dtype=torch.float32).unsqueeze(0)
        ds = TensorDataset(torch.as_tensor(x_arr), torch.as_tensor(y_arr).unsqueeze(-1))
        loader = DataLoader(ds, batch_size=min(128, max(1, len(y_arr))), shuffle=True)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr)

        net.train()
        for _ in range(self.epochs):
            for bx, by in loader:
                opt.zero_grad()
                preds = net(bx)  # [B, Q]
                errors = by - preds
                pinball = torch.maximum(q_tensor * errors, (q_tensor - 1.0) * errors).mean()
                pinball.backward()
                opt.step()

        net.eval()
        self._torch_net = net
        return self

    def predict_quantiles(self, x: np.ndarray) -> dict[float, np.ndarray]:
        x_arr = np.nan_to_num(np.asarray(x, dtype=np.float32), nan=0.0)
        if self._lgb_models:
            raw = np.column_stack([self._lgb_models[q].predict(x_arr) for q in self.quantiles])
        elif self._torch_net is not None:
            with torch.no_grad():
                raw = self._torch_net(torch.as_tensor(x_arr)).cpu().numpy()
        else:
            raise RuntimeError("QuantilePopularityModel must be fitted first.")

        # Sort across quantile axis to prevent quantile crossing, then clip to [0, 100]
        monotonic = np.clip(np.sort(raw, axis=1), 0.0, 100.0).astype(np.float32)
        return {q: monotonic[:, idx] for idx, q in enumerate(self.quantiles)}


class ConformalIntervalPredictor:
    """Conformalized Quantile Regression (CQR) producing finite-sample calibrated intervals."""

    def __init__(self, alpha: float = 0.20, seed: int = 42) -> None:
        self.alpha = alpha
        q_low = round(alpha / 2.0, 4)
        q_high = round(1.0 - alpha / 2.0, 4)
        self.q_low = q_low
        self.q_high = q_high
        self.base_quantile_model = QuantilePopularityModel(
            quantiles=(q_low, 0.5, q_high), seed=seed
        )
        self.q_hat_: float = 0.0

    def fit_and_calibrate(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_cal: np.ndarray,
        y_cal: np.ndarray,
    ) -> ConformalIntervalPredictor:
        self.base_quantile_model.fit(x_train, y_train)
        cal_qs = self.base_quantile_model.predict_quantiles(x_cal)
        lo = cal_qs[self.q_low]
        hi = cal_qs[self.q_high]
        y_c = np.asarray(y_cal, dtype=np.float32)

        # CQR nonconformity score: E_i = max(q_low(x_i) - y_i, y_i - q_high(x_i))
        scores = np.maximum(lo - y_c, y_c - hi)
        n = len(scores)
        level = min(1.0, np.ceil((n + 1) * (1.0 - self.alpha)) / max(n, 1))
        self.q_hat_ = float(np.quantile(scores, level, method="higher"))
        return self

    def predict_interval(
        self, x: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(median_pred, lower_bound, upper_bound)` clipped to `[0, 100]`."""
        qs = self.base_quantile_model.predict_quantiles(x)
        med = qs[0.5]
        lo = np.clip(qs[self.q_low] - self.q_hat_, 0.0, 100.0)
        hi = np.clip(qs[self.q_high] + self.q_hat_, 0.0, 100.0)
        return med, lo, hi

    @staticmethod
    def evaluate_intervals(
        y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray
    ) -> dict[str, float]:
        """Compute empirical marginal coverage and average interval width."""
        y_arr = np.asarray(y_true, dtype=np.float32)
        covered = (y_arr >= lower) & (y_arr <= upper)
        return {
            "coverage": float(np.mean(covered)),
            "mean_interval_width": float(np.mean(upper - lower)),
        }
