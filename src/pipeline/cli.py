"""CLI entrypoint for data cleaning, training, experiment execution, and reproduction."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from src.config import PipelineConfig
from src.pipeline.runner import SpotifyPopularityPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spotify-pipeline",
        description="Spotify Track Popularity Predictor Pipeline CLI",
    )
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--model-config", default="configs/model.yaml")
    parser.add_argument("--exp-config", default="configs/exp.yaml")

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser(
        "clean", help="Clean, deduplicate ISRCs, validate with Pandera, and split holdout"
    )

    tr_p = sub.add_parser("train", help="Run baseline CV evaluation and export serving bundle")
    tr_p.add_argument("--output", default="outputs/baseline_metrics.json")
    tr_p.add_argument("--bundle", default="outputs/serving_bundle.pkl")

    exp_p = sub.add_parser("experiment", help="Run research experiment E1..E11")
    exp_p.add_argument("--code", default="E1", help="Experiment ID (E1..E8, E10, E11, or core)")
    exp_p.add_argument(
        "--full", action="store_true", help="Run full 5x3 CV instead of fast dry-run"
    )
    exp_p.add_argument("--output", default="outputs/experiment_results.json")

    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = build_parser().parse_args(argv)
    cfg = PipelineConfig.from_files(args.data_config, args.model_config, args.exp_config)
    pipeline = SpotifyPopularityPipeline(cfg)

    if args.command == "clean":
        _, _, meta = pipeline.prepare_data(use_synthetic_if_missing=True)
        print(json.dumps(meta, indent=2))
        return 0

    if args.command == "train":
        train_val_df, _, meta = pipeline.prepare_data(use_synthetic_if_missing=True)
        cv_res = pipeline.evaluate_cv(
            train_val_df, blocks=["A", "B", "C", "D"], split_strategy="S2_group_artist"
        )
        bundle = pipeline.train_and_export_serving_bundle(train_val_df, artifact_path=args.bundle)
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "data_meta": meta,
            "cv_evaluation": cv_res,
            "serving_validation_metrics": bundle["validation_metrics"],
        }
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, default=str)
        pipeline.tracker.save_local_summary()
        print(f"Saved training metrics to {out_path} and serving bundle to {args.bundle}")
        return 0

    if args.command == "experiment":
        train_val_df, _, _ = pipeline.prepare_data(use_synthetic_if_missing=True)
        codes = ["E1", "E3", "E4", "E11"] if args.code.lower() == "core" else [args.code.upper()]
        results = {
            c: pipeline.run_experiment_suite(
                train_val_df, experiment_code=c, fast_mode=not args.full
            )
            for c in codes
        }
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2, default=str)
        pipeline.tracker.save_local_summary()
        print(f"Completed experiments {codes} -> {out_path}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
