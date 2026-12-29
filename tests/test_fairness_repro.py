"""Fairness audit and end-to-end reproducibility tests."""
from __future__ import annotations

import numpy as np
import pytest

from creditrisk.fairness import adverse_impact_ratio, fairness_audit, group_stats
from creditrisk.pipelines import build_pipelines
from creditrisk.schema import PROTECTED, TARGET


def _y_p(n=400, seed=3):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.3).astype(int)
    p = np.clip(y * 0.5 + rng.normal(0, 0.2, n), 0.01, 0.99)
    return y, p


def test_group_stats_counts_and_rates():
    y, p = _y_p()
    groups = np.array(["a", "a", "b", "b", "b"])
    stats = group_stats(p[:5], y[:5], groups, 0.3)
    assert set(stats.keys()) == {"a", "b"}
    for s in stats.values():
        for k in ["n", "approval_rate", "tpr", "fpr", "base_rate"]:
            assert k in s


def test_adverse_impact_ratio_bounds():
    y, p = _y_p()
    n = len(y)
    stats = group_stats(p, y, np.repeat(["a", "b"], n // 2), 0.3)
    air = adverse_impact_ratio(stats)
    assert air >= 0.0


def test_fairness_audit_flags_four_fifths(small_synthetic, config):
    y, p = _y_p(len(small_synthetic))
    # force an approval-rate disparity that violates the 0.80 rule
    groups = small_synthetic["personal_status_sex"].to_numpy()
    # approve nearly all of group A, few of group B
    p = np.where(groups == "A91", 0.01, 0.9)
    table, triggered = fairness_audit(
        small_synthetic, p, small_synthetic[TARGET].to_numpy(), 0.3,
        PROTECTED, age_bands=config["fairness"]["age_bands"],
        four_fifths=0.80)
    assert triggered is True
    assert "AIR(min/max)" in set(table["group"])


def test_reproducibility_same_seed_same_result(small_synthetic, config):
    from creditrisk.cv import repeated_cv
    cfg = dict(config)
    cfg["cv"] = dict(config["cv"]); cfg["cv"]["n_splits"] = 3; cfg["cv"]["n_repeats"] = 1
    pipe = build_pipelines(config)["lr_woe"]
    r1 = repeated_cv({"m": pipe}, small_synthetic, cfg)
    r2 = repeated_cv({"m": pipe}, small_synthetic, cfg)
    assert np.allclose(r1["m"]["oof_proba"], r2["m"]["oof_proba"])
    assert r1["m"]["mean"] == pytest.approx(r2["m"]["mean"])
