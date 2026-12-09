"""End-to-End Reproducible Pipeline & Experiment Runner (E1 - E11) with MLflow Tracking."""

from __future__ import annotations

import json
import logging
import pickle
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import PipelineConfig, seed_everything
from src.evaluation.fairness import audit_subgroup_fairness
from src.evaluation.metrics import (
    compute_binary_classification_metrics,
    compute_multiclass_metrics,
    compute_ndcg_at_k,
    compute_regression_metrics,
)
from src.evaluation.splits import generate_cv_splits, isolate_holdout_test
from src.evaluation.stats_tests import (
    bootstrap_confidence_interval,
    compare_models_wilcoxon,
    summarize_repeated_cv,
)
from src.features import ALL_BLOCK_IDS, build_feature_pipeline
from src.ingestion.spotify import generate_synthetic_spotify_dataset
from src.models.multimodal import MultimodalPopularityPredictor
from src.models.quantile import ConformalIntervalPredictor
from src.models.tabular import TabularPopularityModel, popularity_to_task_labels
from src.pipeline.cleaning import clean_and_deduplicate_tracks
from src.utils.io import compute_dataframe_hash, load_dataframe, save_dataframe

logger = logging.getLogger(__name__)


class MLflowTrackerAdapter:
    """Logs runs, params, dataset SHA-256 hashes, and metrics to MLflow (or local JSON)."""

    def __init__(
        self,
        tracking_uri: str = "sqlite:///mlruns/mlflow.db",
        experiment_name: str = "spotify_popularity",
    ) -> None:
        self.tracking_uri = tracking_uri
        self.experiment_name = experiment_name
        self._local_log: list[dict[str, Any]] = []
        if tracking_uri.startswith("sqlite:///"):
            db_rel = tracking_uri.removeprefix("sqlite:///")
            Path(db_rel).parent.mkdir(parents=True, exist_ok=True)

    def log_experiment_run(
        self,
        run_name: str,
        params: dict[str, Any],
        metrics: dict[str, float],
    ) -> None:
        record = {
            "run_name": run_name,
            "timestamp": datetime.now(UTC).isoformat(),
            "params": params,
            "metrics": metrics,
        }
        self._local_log.append(record)
        try:
            import mlflow

            mlflow.set_tracking_uri(self.tracking_uri)
            mlflow.set_experiment(self.experiment_name)
            with mlflow.start_run(run_name=run_name):
                mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
                mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
        except ImportError:
            pass

    def save_local_summary(self, path: str | Path = "outputs/mlflow_runs_fallback.json") -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "w", encoding="utf-8") as fh:
            json.dump(self._local_log, fh, indent=2, ensure_ascii=False)


class SpotifyPopularityPipeline:
    """Master pipeline orchestrating Cleaning, Anti-Leakage CV, E1-E11, and Serving Export."""

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or PipelineConfig.from_files()
        tracking_cfg = self.config.exp.get("tracking", {})
        self.tracker = MLflowTrackerAdapter(
            tracking_uri=tracking_cfg.get("mlflow_uri", "sqlite:///mlruns/mlflow.db"),
            experiment_name=tracking_cfg.get("experiment_name", "spotify_popularity_predictor"),
        )

    def prepare_data(
        self, raw_df: pd.DataFrame | None = None, use_synthetic_if_missing: bool = True
    ) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
        """Load raw data (or synthetic), clean/validate, and isolate locked holdout test."""
        paths_cfg = self.config.data.get("paths", {})
        clean_cfg = self.config.data.get("cleaning", {})
        holdout_cfg = self.config.data.get("holdout", {})

        if raw_df is None:
            raw_path = Path(
                paths_cfg.get("kaggle_tracks", "data/raw/kaggle_spotify_tracks.parquet")
            )
            if (
                raw_path.exists()
                or raw_path.with_suffix(".pkl").exists()
                or raw_path.with_suffix(".csv").exists()
            ):
                raw_df = load_dataframe(raw_path)
            elif use_synthetic_if_missing:
                logger.info("Raw dataset not found at %s; generating synthetic dataset.", raw_path)
                raw_df = generate_synthetic_spotify_dataset(n_tracks=450, n_artists=65, seed=42)
            else:
                raise FileNotFoundError(f"Raw dataset missing at {raw_path}")

        yr_range = tuple(clean_cfg.get("valid_year_range", [1920, 2027]))
        cleaned_df, report = clean_and_deduplicate_tracks(
            raw_df,
            exclude_zero_popularity=bool(clean_cfg.get("exclude_zero_popularity", False)),
            valid_year_range=(int(yr_range[0]), int(yr_range[1])),
        )
        save_dataframe(
            cleaned_df, paths_cfg.get("cleaned_tracks", "data/interim/tracks_cleaned.parquet")
        )

        train_val_df, holdout_test_df = isolate_holdout_test(
            cleaned_df,
            test_size=float(holdout_cfg.get("test_size", 0.15)),
            strategy=str(holdout_cfg.get("strategy", "group_artist")),
            seed=int(holdout_cfg.get("random_state", 42)),
        )
        save_dataframe(
            train_val_df, paths_cfg.get("holdout_train_val", "data/processed/train_val.parquet")
        )
        save_dataframe(
            holdout_test_df, paths_cfg.get("holdout_test", "data/processed/holdout_test.parquet")
        )

        meta = {
            "cleaning_report": report.to_dict(),
            "train_val_rows": len(train_val_df),
            "holdout_test_rows": len(holdout_test_df),
            "data_hash": compute_dataframe_hash(train_val_df),
            "config_hash": self.config.config_hash(),
        }
        return train_val_df, holdout_test_df, meta

    def evaluate_cv(
        self,
        df: pd.DataFrame,
        blocks: list[str] | None = None,
        split_strategy: str = "S2_group_artist",
        model_family: str = "ridge",
        use_multimodal: bool = False,
        target_transform: str = "raw",
        task: str = "regression",
        n_splits: int | None = None,
        seeds: list[int] | None = None,
        noise_std: float = 0.0,
        drop_modality_eval: str | None = None,
    ) -> dict[str, Any]:
        """Run leak-free repeated CV: FeaturePipeline is fit strictly inside each training fold."""
        proto = self.config.exp.get("protocol", {})
        k_splits = n_splits or int(proto.get("n_splits", 5))
        run_seeds = seeds or list(proto.get("seeds", [42, 123, 2026]))
        cutoff_yr = int(proto.get("temporal_cutoff_year", 2022))
        data_hash = compute_dataframe_hash(df)

        fold_primary_scores: list[float] = []
        fold_r2_scores: list[float] = []
        all_oof_true: list[np.ndarray] = []
        all_oof_pred: list[np.ndarray] = []
        all_oof_frames: list[pd.DataFrame] = []

        t0 = time.perf_counter()
        for seed in run_seeds:
            seed_everything(seed)
            splits = generate_cv_splits(
                df, strategy=split_strategy, n_splits=k_splits, seed=seed, cutoff_year=cutoff_yr
            )
            for tr_idx, va_idx in splits:
                tr_df = df.iloc[tr_idx].reset_index(drop=True)
                va_df = df.iloc[va_idx].reset_index(drop=True)
                y_tr_raw = tr_df["popularity"].to_numpy(dtype=np.float32)
                y_va_raw = va_df["popularity"].to_numpy(dtype=np.float32)

                # Fit feature blocks STRICTLY on tr_df
                fp = build_feature_pipeline(self.config.model, enabled_blocks=blocks, seed=seed)
                x_tr_df = fp.fit_transform(tr_df, pd.Series(y_tr_raw))
                x_va_df = fp.transform(va_df)

                if noise_std > 0.0:
                    rng = np.random.default_rng(seed)
                    x_va_df = x_va_df + rng.normal(0.0, noise_std, size=x_va_df.shape).astype(
                        np.float32
                    )

                if use_multimodal:
                    mm_cfg = self.config.model.get("models", {}).get("multimodal", {})
                    tr_mods = fp.split_modalities(x_tr_df)
                    va_mods = fp.split_modalities(x_va_df)
                    if drop_modality_eval in va_mods:
                        va_mods[drop_modality_eval] = np.zeros_like(va_mods[drop_modality_eval])
                    mm_model = MultimodalPopularityPredictor(
                        tabular_hidden_dims=mm_cfg.get("tabular_hidden_dims", [64, 32]),
                        projection_dim=int(mm_cfg.get("projection_dim", 32)),
                        fusion_type=str(mm_cfg.get("fusion_type", "gated_attention")),
                        modality_dropout_prob=float(mm_cfg.get("modality_dropout_prob", 0.2)),
                        epochs=int(mm_cfg.get("epochs", 20)),
                        patience=int(mm_cfg.get("patience", 5)),
                        seed=seed,
                    )
                    mm_model.fit(tr_mods, y_tr_raw, va_mods, y_va_raw)
                    preds = mm_model.predict(va_mods)
                    y_eval = y_va_raw
                else:
                    top_q = float(proto.get("binary_top_quantile", 0.85))
                    bin_thresh = float(np.quantile(y_tr_raw, top_q))
                    y_tr_task = popularity_to_task_labels(
                        y_tr_raw, task=task, binary_threshold=bin_thresh
                    )
                    y_eval = popularity_to_task_labels(
                        y_va_raw, task=task, binary_threshold=bin_thresh
                    )

                    tab_params = (
                        self.config.model.get("models", {}).get("tabular", {}).get(model_family, {})
                    )
                    model = TabularPopularityModel(
                        family=model_family,
                        task=task if task != "ranking" else "regression",
                        target_transform=target_transform,
                        params=tab_params,
                        seed=seed,
                    )
                    model.fit(x_tr_df.to_numpy(dtype=np.float32), y_tr_task)
                    preds = model.predict(x_va_df.to_numpy(dtype=np.float32))

                if task == "regression":
                    m = compute_regression_metrics(y_eval, preds)
                    fold_primary_scores.append(m["rmse"])
                    fold_r2_scores.append(m["r2"])
                elif task == "binary":
                    m = compute_binary_classification_metrics(y_eval, preds)
                    fold_primary_scores.append(m["roc_auc"])
                elif task == "multiclass":
                    m = compute_multiclass_metrics(y_eval, preds)
                    fold_primary_scores.append(m["qwk"])
                elif task == "ranking":
                    grp = (
                        va_df.get("genre", pd.Series("g", index=va_df.index)).astype(str)
                        + "_"
                        + va_df["release_year"].astype(str)
                    ).to_numpy()
                    ndcg = compute_ndcg_at_k(y_eval, preds, groups=grp, k=10)
                    fold_primary_scores.append(ndcg)

                if seed == run_seeds[0]:
                    all_oof_true.append(np.asarray(y_eval))
                    all_oof_pred.append(np.asarray(preds))
                    all_oof_frames.append(va_df)

        elapsed = time.perf_counter() - t0
        summary = summarize_repeated_cv(fold_primary_scores)
        oof_y = np.concatenate(all_oof_true)
        oof_p = np.concatenate(all_oof_pred)
        oof_df = pd.concat(all_oof_frames, ignore_index=True)

        result: dict[str, Any] = {
            "blocks": blocks or self._default_enabled_blocks(),
            "split_strategy": split_strategy,
            "model": "multimodal_gated" if use_multimodal else model_family,
            "task": task,
            "target_transform": target_transform,
            "primary_summary": summary,
            "fold_scores": fold_primary_scores,
            "train_time_sec": elapsed,
            "data_hash": data_hash,
        }

        if task == "regression":
            full_reg = compute_regression_metrics(oof_y, oof_p)
            ci = bootstrap_confidence_interval(
                oof_y,
                oof_p,
                metric_fn=lambda yt, yp: float(np.sqrt(np.mean((yp - yt) ** 2))),
                n_iterations=min(300, int(proto.get("bootstrap_iterations", 1000))),
            )
            result["metrics"] = full_reg
            result["r2_summary"] = summarize_repeated_cv(fold_r2_scores)
            result["rmse_bootstrap_95ci"] = ci
            result["fairness"] = audit_subgroup_fairness(oof_df, oof_y, oof_p)

        self.tracker.log_experiment_run(
            run_name=f"{result['model']}_{split_strategy}_{''.join(result['blocks'])}",
            params={
                "blocks": ",".join(result["blocks"]),
                "split": split_strategy,
                "model": result["model"],
                "task": task,
                "target_transform": target_transform,
                "data_hash": data_hash,
                "config_hash": self.config.config_hash(),
            },
            metrics={
                "primary_mean": summary["mean"],
                "primary_std": summary["std"],
                "train_time_sec": elapsed,
            },
        )
        return result

    def _default_enabled_blocks(self) -> list[str]:
        fp = build_feature_pipeline(self.config.model)
        return fp.enabled_block_ids

    def run_experiment_suite(
        self,
        df: pd.DataFrame,
        experiment_code: str = "E1",
        fast_mode: bool = True,
    ) -> dict[str, Any]:
        """Execute structured research experiments E1..E11 (Section 7.2)."""
        seeds = (
            [42]
            if fast_mode
            else list(self.config.exp.get("protocol", {}).get("seeds", [42, 123, 2026]))
        )
        n_splits = 3 if fast_mode else int(self.config.exp.get("protocol", {}).get("n_splits", 5))
        default_family = str(
            self.config.model.get("models", {}).get("tabular", {}).get("default_family", "lightgbm")
        )

        code = experiment_code.upper()
        if code == "E1":
            # Cumulative feature block ablation: A -> A+B -> ... -> A..F
            cumulative_sets = [list(ALL_BLOCK_IDS[: i + 1]) for i in range(len(ALL_BLOCK_IDS))]
            runs = {
                "+".join(bset): self.evaluate_cv(
                    df, blocks=bset, model_family=default_family, n_splits=n_splits, seeds=seeds
                )
                for bset in cumulative_sets
            }
            base_scores = runs["A"]["fold_scores"]
            cands = {k: v["fold_scores"] for k, v in runs.items() if k != "A"}
            stats = compare_models_wilcoxon(base_scores, cands)
            return {"experiment": "E1_cumulative_ablation", "runs": runs, "wilcoxon_holm": stats}

        if code == "E2":
            full_blocks = list(ALL_BLOCK_IDS)
            full_run = self.evaluate_cv(
                df, blocks=full_blocks, model_family=default_family, n_splits=n_splits, seeds=seeds
            )
            ablated = {}
            for drop_b in full_blocks:
                rem = [b for b in full_blocks if b != drop_b]
                ablated[f"minus_{drop_b}"] = self.evaluate_cv(
                    df, blocks=rem, model_family=default_family, n_splits=n_splits, seeds=seeds
                )
            return {"experiment": "E2_leave_one_out", "full": full_run, "leave_one_out": ablated}

        if code == "E3":
            # Quantify random split leakage inflation vs artist, temporal, and genre splits (RQ4)
            strategies = ["S1_random", "S2_group_artist", "S3_temporal", "S4_group_genre"]
            runs = {
                s: self.evaluate_cv(
                    df,
                    blocks=["A", "B", "C", "D"],
                    split_strategy=s,
                    model_family=default_family,
                    n_splits=n_splits,
                    seeds=seeds,
                )
                for s in strategies
            }
            inflation_r2 = (
                runs["S1_random"]["r2_summary"]["mean"]
                - runs["S2_group_artist"]["r2_summary"]["mean"]
            )
            return {
                "experiment": "E3_split_leakage_comparison",
                "random_vs_artist_r2_inflation": inflation_r2,
                "runs": runs,
            }

        if code == "E4":
            tab_dummy = self.evaluate_cv(
                df,
                blocks=["A", "B", "C", "D"],
                model_family="dummy",
                n_splits=n_splits,
                seeds=seeds,
            )
            tab_ridge = self.evaluate_cv(
                df,
                blocks=["A", "B", "C", "D"],
                model_family="ridge",
                n_splits=n_splits,
                seeds=seeds,
            )
            tab_boost = self.evaluate_cv(
                df,
                blocks=list(ALL_BLOCK_IDS),
                model_family=default_family,
                n_splits=n_splits,
                seeds=seeds,
            )
            mm_gated = self.evaluate_cv(
                df, blocks=list(ALL_BLOCK_IDS), use_multimodal=True, n_splits=n_splits, seeds=seeds
            )
            return {
                "experiment": "E4_model_comparison",
                "runs": {
                    "dummy": tab_dummy,
                    "ridge": tab_ridge,
                    default_family: tab_boost,
                    "multimodal_gated": mm_gated,
                },
            }

        if code == "E5":
            runs = {}
            for tf in ("raw", "log1p", "rank"):
                runs[tf] = self.evaluate_cv(
                    df,
                    blocks=["A", "B", "C", "D"],
                    model_family=default_family,
                    target_transform=tf,
                    n_splits=n_splits,
                    seeds=seeds,
                )
            non_zero_df = df.loc[df["popularity"] > 0].reset_index(drop=True)
            runs["exclude_zero"] = self.evaluate_cv(
                non_zero_df,
                blocks=["A", "B", "C", "D"],
                model_family=default_family,
                n_splits=n_splits,
                seeds=seeds,
            )
            return {"experiment": "E5_target_transformations", "runs": runs}

        if code == "E6":
            runs = {
                tsk: self.evaluate_cv(
                    df,
                    blocks=["A", "B", "C", "D"],
                    model_family=default_family,
                    task=tsk,
                    n_splits=n_splits,
                    seeds=seeds,
                )
                for tsk in ("regression", "binary", "multiclass", "ranking")
            }
            return {"experiment": "E6_task_formulations", "runs": runs}

        if code in {"E7", "E8"}:
            res = self.evaluate_cv(
                df,
                blocks=["A", "B", "C", "D"],
                split_strategy="S2_group_artist",
                model_family=default_family,
                n_splits=n_splits,
                seeds=seeds,
            )
            return {"experiment": f"{code}_cold_start_and_fairness", "result": res}

        if code == "E10":
            clean_mm = self.evaluate_cv(
                df, blocks=list(ALL_BLOCK_IDS), use_multimodal=True, n_splits=n_splits, seeds=seeds
            )
            noisy_mm = self.evaluate_cv(
                df,
                blocks=list(ALL_BLOCK_IDS),
                use_multimodal=True,
                noise_std=0.15,
                n_splits=n_splits,
                seeds=seeds,
            )
            missing_lyrics_mm = self.evaluate_cv(
                df,
                blocks=list(ALL_BLOCK_IDS),
                use_multimodal=True,
                drop_modality_eval="lyrics",
                n_splits=n_splits,
                seeds=seeds,
            )
            return {
                "experiment": "E10_robustness",
                "clean": clean_mm,
                "noisy_0.15": noisy_mm,
                "missing_lyrics": missing_lyrics_mm,
            }

        if code == "E11":
            # Split Conformal Quantile Regression evaluation
            splits = generate_cv_splits(df, strategy="S2_group_artist", n_splits=4, seed=42)
            tr_idx, te_idx = splits[0]
            cut = int(len(tr_idx) * 0.8)
            fit_df = df.iloc[tr_idx[:cut]].reset_index(drop=True)
            cal_df = df.iloc[tr_idx[cut:]].reset_index(drop=True)
            eval_df = df.iloc[te_idx].reset_index(drop=True)

            fp = build_feature_pipeline(self.config.model, enabled_blocks=["A", "B", "C", "D"])
            x_fit = fp.fit_transform(fit_df, fit_df["popularity"]).to_numpy(dtype=np.float32)
            x_cal = fp.transform(cal_df).to_numpy(dtype=np.float32)
            x_eval = fp.transform(eval_df).to_numpy(dtype=np.float32)

            alpha = float(
                self.config.model.get("models", {}).get("quantile", {}).get("conformal_alpha", 0.2)
            )
            cqr = ConformalIntervalPredictor(alpha=alpha, seed=42)
            cqr.fit_and_calibrate(
                x_fit,
                fit_df["popularity"].to_numpy(dtype=np.float32),
                x_cal,
                cal_df["popularity"].to_numpy(dtype=np.float32),
            )
            _, lo, hi = cqr.predict_interval(x_eval)
            stats = cqr.evaluate_intervals(eval_df["popularity"].to_numpy(dtype=np.float32), lo, hi)
            return {
                "experiment": "E11_conformal_intervals",
                "target_coverage": 1.0 - alpha,
                **stats,
            }

        raise ValueError(f"Unsupported experiment code: {experiment_code}")

    def train_and_export_serving_bundle(
        self,
        train_df: pd.DataFrame,
        artifact_path: str | Path = "outputs/serving_bundle.pkl",
        blocks: list[str] | None = None,
    ) -> dict[str, Any]:
        """Train full pipeline + conformal calibrator and export serving bundle for API/UI."""
        seed_everything(42)
        n = len(train_df)
        perm = np.random.default_rng(42).permutation(n)
        cal_size = max(10, int(n * 0.15))
        fit_df = train_df.iloc[perm[cal_size:]].reset_index(drop=True)
        cal_df = train_df.iloc[perm[:cal_size]].reset_index(drop=True)

        active_blocks = blocks or ["A", "B", "C", "D"]
        fp = build_feature_pipeline(self.config.model, enabled_blocks=active_blocks, seed=42)
        x_fit_df = fp.fit_transform(fit_df, fit_df["popularity"])
        x_cal_df = fp.transform(cal_df)
        x_all_df = fp.transform(train_df)

        default_family = str(
            self.config.model.get("models", {}).get("tabular", {}).get("default_family", "lightgbm")
        )
        point_model = TabularPopularityModel(family=default_family, seed=42)
        point_model.fit(
            x_fit_df.to_numpy(dtype=np.float32),
            fit_df["popularity"].to_numpy(dtype=np.float32),
        )

        cal_preds = point_model.predict(x_cal_df.to_numpy(dtype=np.float32))
        cal_metrics = compute_regression_metrics(
            cal_df["popularity"].to_numpy(dtype=np.float32), cal_preds
        )

        cqr = ConformalIntervalPredictor(alpha=0.20, seed=42)
        cqr.fit_and_calibrate(
            x_fit_df.to_numpy(dtype=np.float32),
            fit_df["popularity"].to_numpy(dtype=np.float32),
            x_cal_df.to_numpy(dtype=np.float32),
            cal_df["popularity"].to_numpy(dtype=np.float32),
        )

        bundle = {
            "model_version": self.config.data.get("project", {}).get("version", "0.1.0"),
            "trained_at": datetime.now(UTC).isoformat(),
            "enabled_blocks": active_blocks,
            "feature_pipeline": fp,
            "point_model": point_model,
            "conformal_model": cqr,
            "background_features": x_fit_df.to_numpy(dtype=np.float32)[:128],
            "catalog_df": train_df.reset_index(drop=True),
            "catalog_features": x_all_df.to_numpy(dtype=np.float32),
            "validation_metrics": cal_metrics,
        }

        target = Path(artifact_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "wb") as fh:
            pickle.dump(bundle, fh)

        return bundle
