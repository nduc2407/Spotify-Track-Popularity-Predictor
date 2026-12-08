"""Evaluation module exports."""

from src.evaluation.fairness import audit_subgroup_fairness, compute_fairness_sample_weights
from src.evaluation.metrics import (
    compute_binary_classification_metrics,
    compute_multiclass_metrics,
    compute_ndcg_at_k,
    compute_regression_metrics,
    measure_inference_latency,
)
from src.evaluation.splits import generate_cv_splits, isolate_holdout_test
from src.evaluation.stats_tests import (
    bootstrap_confidence_interval,
    compare_models_wilcoxon,
    holm_bonferroni_correction,
    summarize_repeated_cv,
)

__all__ = [
    "audit_subgroup_fairness",
    "bootstrap_confidence_interval",
    "compare_models_wilcoxon",
    "compute_binary_classification_metrics",
    "compute_fairness_sample_weights",
    "compute_multiclass_metrics",
    "compute_ndcg_at_k",
    "compute_regression_metrics",
    "generate_cv_splits",
    "holm_bonferroni_correction",
    "isolate_holdout_test",
    "measure_inference_latency",
    "summarize_repeated_cv",
]
