"""Pipeline construction and cross-validation OOF integrity."""
from __future__ import annotations

import numpy as np
import pytest

from creditrisk.cv import repeated_cv
from creditrisk.pipelines import build_pipelines
from creditrisk.schema import TARGET


def test_build_pipelines_contains_required_families(config):
    pipes = build_pipelines(config)
    for name in ["lr_woe", "lr_oh", "rf", "hgb", "lr_woe_bal"]:
        assert name in pipes


def test_pipelines_are_cloneable(config):
    from sklearn.base import clone
    pipes = build_pipelines(config)
    for name, pipe in pipes.items():
        clone(pipe)  # must not raise


def test_repeated_cv_produces_complete_oof(small_synthetic, config):
    # shrink CV to keep the test fast
    cfg = dict(config)
    cfg = dict(config)
    cfg["cv"] = dict(config["cv"]); cfg["cv"]["n_splits"] = 3; cfg["cv"]["n_repeats"] = 1
    pipes = {"lr_woe": build_pipelines(config)["lr_woe"]}
    res = repeated_cv(pipes, small_synthetic, cfg)
    oof = res["lr_woe"]["oof_proba"]
    assert len(oof) == len(small_synthetic)
    assert not np.isnan(oof).any()
    y = small_synthetic[TARGET].to_numpy()
    assert res["lr_woe"]["mean"] > 0.5  # model has signal on synthetic


def test_oof_is_reproducible(small_synthetic, config):
    cfg = dict(config)
    cfg["cv"] = dict(config["cv"]); cfg["cv"]["n_splits"] = 3; cfg["cv"]["n_repeats"] = 1
    pipes = {"lr_woe": build_pipelines(config)["lr_woe"]}
    r1 = repeated_cv(pipes, small_synthetic, cfg)
    r2 = repeated_cv(pipes, small_synthetic, cfg)
    assert np.allclose(r1["lr_woe"]["oof_proba"], r2["lr_woe"]["oof_proba"])
