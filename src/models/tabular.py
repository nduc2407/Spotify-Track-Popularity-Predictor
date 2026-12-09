"""Tabular model zoo, target transformations, task variants, Optuna tuning, and stacking."""

from __future__ import annotations

from typing import Any

import numpy as np


class _NativeDummyRegressor:
    """Zero-dependency mean baseline regressor."""

    def __init__(self) -> None:
        self.mean_: float = 0.0

    def fit(self, x: np.ndarray, y: np.ndarray) -> _NativeDummyRegressor:
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.full(len(x), self.mean_, dtype=np.float32)


class _NativeRidgeRegressor:
    """Closed-form L2 linear regressor (Cholesky/SVD) fallback when sklearn is absent."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0

    def fit(
        self, x: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None
    ) -> _NativeRidgeRegressor:
        x_arr = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0)
        y_arr = np.asarray(y, dtype=np.float64)
        if sample_weight is not None:
            w = np.sqrt(np.clip(np.asarray(sample_weight, dtype=np.float64), 1e-8, None))
            x_aug = np.column_stack([np.ones(len(x_arr)), x_arr]) * w[:, None]
            y_w = y_arr * w
        else:
            x_aug = np.column_stack([np.ones(len(x_arr)), x_arr])
            y_w = y_arr

        reg = np.eye(x_aug.shape[1], dtype=np.float64) * self.alpha
        reg[0, 0] = 0.0  # Do not regularize bias term
        theta = np.linalg.solve(
            x_aug.T @ x_aug + reg + 1e-8 * np.eye(x_aug.shape[1]), x_aug.T @ y_w
        )
        self.intercept_ = float(theta[0])
        self.coef_ = theta[1:]
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("Ridge model is not fitted.")
        x_arr = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0)
        return (self.intercept_ + x_arr @ self.coef_).astype(np.float32)


class _TorchTabularMLP:
    """PyTorch MLP tabular estimator for neural baseline and classification/regression tasks."""

    def __init__(
        self,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.2,
        lr: float = 1e-3,
        epochs: int = 25,
        batch_size: int = 128,
        out_dim: int = 1,
        task: str = "regression",
        seed: int = 42,
    ) -> None:
        self.hidden_dims = hidden_dims or [128, 64]
        self.dropout = dropout
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.out_dim = out_dim
        self.task = task
        self.seed = seed
        self._net: Any = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> _TorchTabularMLP:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset

        torch.manual_seed(self.seed)
        x_arr = np.nan_to_num(np.asarray(x, dtype=np.float32), nan=0.0)
        in_dim = x_arr.shape[1]

        layers: list[nn.Module] = []
        prev = in_dim
        for h in self.hidden_dims:
            layers.extend(
                [nn.Linear(prev, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(self.dropout)]
            )
            prev = h
        layers.append(nn.Linear(prev, self.out_dim))
        net = nn.Sequential(*layers)

        if self.task == "multiclass":
            y_t = torch.as_tensor(y, dtype=torch.long)
            criterion: nn.Module = nn.CrossEntropyLoss()
        elif self.task == "binary":
            y_t = torch.as_tensor(y, dtype=torch.float32).unsqueeze(-1)
            criterion = nn.BCEWithLogitsLoss()
        else:
            y_t = torch.as_tensor(y, dtype=torch.float32).unsqueeze(-1)
            criterion = nn.HuberLoss(delta=10.0)

        ds = TensorDataset(torch.as_tensor(x_arr, dtype=torch.float32), y_t)
        loader = DataLoader(ds, batch_size=min(self.batch_size, max(1, len(x_arr))), shuffle=True)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-4)

        net.train()
        for _ in range(self.epochs):
            for bx, by in loader:
                opt.zero_grad()
                out = net(bx)
                loss = criterion(out, by)
                loss.backward()
                opt.step()

        net.eval()
        self._net = net
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        import torch

        if self._net is None:
            raise RuntimeError("MLP is not fitted.")
        x_arr = np.nan_to_num(np.asarray(x, dtype=np.float32), nan=0.0)
        with torch.no_grad():
            logits = self._net(torch.as_tensor(x_arr, dtype=torch.float32))
            if self.task == "multiclass":
                return torch.argmax(logits, dim=-1).cpu().numpy()
            if self.task == "binary":
                return torch.sigmoid(logits).squeeze(-1).cpu().numpy()
            return logits.squeeze(-1).cpu().numpy()


class TargetTransformer:
    """Invertible target transformations for Experiment E5 (raw, log1p, rank)."""

    def __init__(self, mode: str = "raw") -> None:
        if mode not in {"raw", "log1p", "rank"}:
            raise ValueError(f"Unsupported target transform mode: {mode}")
        self.mode = mode
        self._sorted_y: np.ndarray | None = None
        self._quantiles: np.ndarray | None = None

    def fit_transform(self, y: np.ndarray) -> np.ndarray:
        y_arr = np.asarray(y, dtype=np.float64)
        if self.mode == "raw":
            return y_arr
        if self.mode == "log1p":
            return np.log1p(np.clip(y_arr, 0.0, None))
        # Rank / empirical CDF transform
        self._sorted_y = np.sort(y_arr)
        n = len(self._sorted_y)
        self._quantiles = np.linspace(0.0, 1.0, n) if n > 1 else np.array([0.5])
        ranks = np.searchsorted(self._sorted_y, y_arr, side="right") / max(n, 1)
        return ranks

    def inverse_transform(self, pred: np.ndarray) -> np.ndarray:
        p_arr = np.asarray(pred, dtype=np.float64)
        if self.mode == "raw":
            return np.clip(p_arr, 0.0, 100.0)
        if self.mode == "log1p":
            return np.clip(np.expm1(p_arr), 0.0, 100.0)
        if self._sorted_y is None or self._quantiles is None:
            raise RuntimeError("Rank TargetTransformer must be fitted first.")
        clipped_q = np.clip(p_arr, 0.0, 1.0)
        return np.clip(np.interp(clipped_q, self._quantiles, self._sorted_y), 0.0, 100.0)


def popularity_to_task_labels(
    y: np.ndarray,
    task: str = "regression",
    binary_threshold: float = 70.0,
) -> np.ndarray:
    """Convert raw 0-100 popularity into binary top-tier or 5-level ordinal labels (Section 6.3)."""
    y_arr = np.asarray(y, dtype=np.float64)
    if task in {"regression", "ranking"}:
        return y_arr
    if task == "binary":
        return (y_arr >= binary_threshold).astype(np.int64)
    if task == "multiclass":
        # 5 buckets: [0,20), [20,40), [40,60), [60,80), [80,100]
        bins = np.digitize(y_arr, bins=[20.0, 40.0, 60.0, 80.0], right=False)
        return np.clip(bins, 0, 4).astype(np.int64)
    raise ValueError(f"Unknown task formulation: {task}")


class TabularPopularityModel:
    """Unified tabular estimator across baseline, tree, boosting, and neural families."""

    def __init__(
        self,
        family: str = "lightgbm",
        task: str = "regression",
        target_transform: str = "raw",
        params: dict[str, Any] | None = None,
        seed: int = 42,
    ) -> None:
        self.family = family.lower()
        self.task = task
        self.target_transformer = TargetTransformer(
            target_transform if task == "regression" else "raw"
        )
        self.params = dict(params or {})
        self.seed = seed
        self.estimator_: Any = None

    def _instantiate(self) -> Any:
        p = dict(self.params)
        p.pop("early_stopping_rounds", None)

        if self.family == "dummy":
            return _NativeDummyRegressor()

        if self.family == "mlp":
            out_dim = 5 if self.task == "multiclass" else 1
            return _TorchTabularMLP(
                hidden_dims=p.get("hidden_dims", [128, 64]),
                dropout=float(p.get("dropout", 0.2)),
                lr=float(p.get("lr", 1e-3)),
                epochs=int(p.get("epochs", 25)),
                batch_size=int(p.get("batch_size", 128)),
                out_dim=out_dim,
                task=self.task,
                seed=self.seed,
            )

        if self.family == "ridge":
            try:
                from sklearn.linear_model import Ridge

                return Ridge(alpha=float(p.get("alpha", 1.0)), random_state=self.seed)
            except ImportError:
                return _NativeRidgeRegressor(alpha=float(p.get("alpha", 1.0)))

        if self.family == "lasso":
            from sklearn.linear_model import Lasso

            return Lasso(alpha=float(p.get("alpha", 0.1)), random_state=self.seed)

        if self.family == "random_forest":
            from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

            cls = (
                RandomForestRegressor
                if self.task in {"regression", "ranking"}
                else RandomForestClassifier
            )
            return cls(random_state=self.seed, **p)

        if self.family == "extra_trees":
            from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

            cls = (
                ExtraTreesRegressor
                if self.task in {"regression", "ranking"}
                else ExtraTreesClassifier
            )
            return cls(random_state=self.seed, **p)

        if self.family == "lightgbm":
            try:
                import lightgbm as lgb

                if self.task == "ranking":
                    return lgb.LGBMRanker(random_state=self.seed, verbose=-1, **p)
                if self.task in {"binary", "multiclass"}:
                    return lgb.LGBMClassifier(random_state=self.seed, verbose=-1, **p)
                return lgb.LGBMRegressor(random_state=self.seed, verbose=-1, **p)
            except ImportError:
                # Graceful fallback to Torch MLP when lightgbm wheel is not installed in environment
                out_dim = 5 if self.task == "multiclass" else 1
                return _TorchTabularMLP(out_dim=out_dim, task=self.task, seed=self.seed)

        if self.family == "xgboost":
            import xgboost as xgb

            if self.task in {"binary", "multiclass"}:
                return xgb.XGBClassifier(random_state=self.seed, **p)
            return xgb.XGBRegressor(random_state=self.seed, **p)

        if self.family == "catboost":
            import catboost as cb

            if self.task in {"binary", "multiclass"}:
                return cb.CatBoostClassifier(random_seed=self.seed, **p)
            return cb.CatBoostRegressor(random_seed=self.seed, **p)

        raise ValueError(f"Unsupported tabular model family: {self.family}")

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        group_sizes: list[int] | None = None,
        sample_weight: np.ndarray | None = None,
    ) -> TabularPopularityModel:
        x_arr = np.nan_to_num(np.asarray(x, dtype=np.float32), nan=0.0)
        y_arr = np.asarray(y)
        y_fit = self.target_transformer.fit_transform(y_arr) if self.task == "regression" else y_arr
        self.estimator_ = self._instantiate()

        if self.task == "ranking" and hasattr(self.estimator_, "fit") and group_sizes is not None:
            try:
                self.estimator_.fit(x_arr, np.rint(y_fit).astype(int), group=group_sizes)
                return self
            except TypeError:
                pass

        if sample_weight is not None:
            try:
                self.estimator_.fit(x_arr, y_fit, sample_weight=sample_weight)
                return self
            except TypeError:
                pass

        self.estimator_.fit(x_arr, y_fit)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.estimator_ is None:
            raise RuntimeError("TabularPopularityModel must be fitted before predict.")
        x_arr = np.nan_to_num(np.asarray(x, dtype=np.float32), nan=0.0)

        if self.task == "binary" and hasattr(self.estimator_, "predict_proba"):
            probs = self.estimator_.predict_proba(x_arr)
            return np.asarray(probs[:, 1], dtype=np.float32)

        raw_pred = np.asarray(self.estimator_.predict(x_arr))
        if self.task == "regression":
            return self.target_transformer.inverse_transform(raw_pred).astype(np.float32)
        return raw_pred


class StackingRidgeEnsemble:
    """Section 6.5 Ensemble: Ridge meta-learner blending over base model predictions."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.meta = _NativeRidgeRegressor(alpha=alpha)

    def fit(self, base_oof_preds: np.ndarray, y_true: np.ndarray) -> StackingRidgeEnsemble:
        self.meta.fit(base_oof_preds, y_true)
        return self

    def predict(self, base_test_preds: np.ndarray) -> np.ndarray:
        return np.clip(self.meta.predict(base_test_preds), 0.0, 100.0)


def tune_tabular_with_optuna(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    family: str = "lightgbm",
    n_trials: int = 30,
    seed: int = 42,
) -> dict[str, Any]:
    """Hyperparameter search via Optuna TPE sampler (Section 6.5)."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=seed)

    def objective(trial: Any) -> float:
        if family == "lightgbm":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 150, 700),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 15, 127),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            }
        elif family == "ridge":
            params = {"alpha": trial.suggest_float("alpha", 1e-3, 1e3, log=True)}
        else:
            params = {}

        model = TabularPopularityModel(family=family, params=params, seed=seed)
        model.fit(x_train, y_train)
        preds = model.predict(x_val)
        return float(np.sqrt(np.mean((preds - y_val) ** 2)))

    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)
    return dict(study.best_params)
