"""Small helpers every entry point uses: seeding, configs, run folders."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent


def set_seed(seed: int) -> None:
    """Seeds Python, NumPy and PyTorch (if installed) for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_dir(config: dict) -> Path:
    """Creates the run's output folder and saves the config next to its results."""
    out = ROOT / config["out"]
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    return out
