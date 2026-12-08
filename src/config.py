"""Configuration loader and reproducibility helpers."""

from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file safely."""
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


@dataclass
class PipelineConfig:
    """Aggregated configuration across data, model, and experiment YAML files."""

    data: dict[str, Any] = field(default_factory=dict)
    model: dict[str, Any] = field(default_factory=dict)
    exp: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_files(
        cls,
        data_path: str | Path = "configs/data.yaml",
        model_path: str | Path = "configs/model.yaml",
        exp_path: str | Path = "configs/exp.yaml",
    ) -> PipelineConfig:
        return cls(
            data=load_yaml(data_path),
            model=load_yaml(model_path),
            exp=load_yaml(exp_path),
        )

    def config_hash(self) -> str:
        """Compute deterministic SHA-256 hash of the entire pipeline configuration."""
        payload = json.dumps(
            {"data": self.data, "model": self.model, "exp": self.exp},
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def seed_everything(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch (if installed) for full reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
