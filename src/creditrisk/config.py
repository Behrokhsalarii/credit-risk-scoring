"""Configuration loading and global seeding.

Every module imports ``CFG`` and ``RANDOM_STATE`` from here so the whole project
shares one seed and one set of declared assumptions (costs, anchor, fairness).
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

import numpy as np
import yaml

# Resolve the repo root as two levels up from this file (src/creditrisk/config.py).
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_CONFIG_PATH = os.path.join(REPO_ROOT, "config", "config.yaml")


@lru_cache(maxsize=1)
def load_config(path: str | None = None) -> dict[str, Any]:
    """Load the YAML config. Cached so it is read once per process."""
    path = path or os.environ.get("CRS_CONFIG", DEFAULT_CONFIG_PATH)
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def get_config(path: str | None = None) -> dict[str, Any]:
    return load_config(path)


def seed_everything(seed: int | None = None) -> int:
    """Seed numpy, Python's RNG and set the global sklearn/xgboost seeds.

    Returns the seed actually used so callers can record it in metadata.
    """
    import random

    seed = int(seed if seed is not None else load_config()["random_state"])
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    # XGBoost honour random_state per-estimator; we also set the global hint.
    os.environ["XGBOOST_RANDOM_SEED"] = str(seed)
    try:
        import torch  # pragma: no cover - optional dependency

        torch.manual_seed(seed)
    except Exception:
        pass
    return seed


def random_state() -> int:
    return int(load_config()["random_state"])
