"""Cost-based policy: cutoff, bands, sensitivity, decisions."""
from __future__ import annotations

import numpy as np
import pytest

from creditrisk.threshold import (choose_cutoff, cost_sensitivity,
                                  decision_from_pd, expected_cost,
                                  policy_metrics, three_way_bands)


def _y_p(n=500, seed=11):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.3).astype(int)
    p = np.clip(y * 0.5 + rng.normal(0, 0.2, n), 0.01, 0.99)
    return y, p


def test_expected_cost_is_lower_for_better_cutoff():
    y, p = _y_p()
    cfg = {"lgd": 0.6, "ead": 5000, "margin_forgone": 1000, "max_approval_rate": 0.95}
    bad, _ = choose_cutoff(p, y, cfg)
    # approving everything is dominated by the optimal cost cutoff
    cost_all = expected_cost(p, y, 1.0, cfg["lgd"], cfg["ead"], cfg["margin_forgone"])
    cost_opt = expected_cost(p, y, bad, cfg["lgd"], cfg["ead"], cfg["margin_forgone"])
    assert cost_opt <= cost_all


def test_cutoff_respects_approval_capacity():
    y, p = _y_p()
    cfg = {"lgd": 0.6, "ead": 5000, "margin_forgone": 1000, "max_approval_rate": 0.5}
    bad, _ = choose_cutoff(p, y, cfg)
    assert float((p <= bad).mean()) <= 0.5 + 1e-9


def test_three_way_bands_ordering():
    bands = three_way_bands(0.2)
    assert bands["approve_le"] < bands["review_high"]


def test_decision_from_pd_uses_approve_low_pd():
    p = np.array([0.05, 0.2, 0.25, 0.4, 0.6])
    bands = three_way_bands(0.2)
    dec = decision_from_pd(p, bands)
    assert dec[0] == "approve"          # lowest PD -> approve
    assert dec[-1] == "decline"         # highest PD -> decline


def test_cost_sensitivity_varies_with_ratio():
    y, p = _y_p()
    cfg = {"lgd": 0.6, "ead": 5000, "margin_forgone": 1000, "max_approval_rate": 0.95}
    sens = cost_sensitivity(p, y, cfg, ratios=(3, 5, 10))
    cut3 = sens[3]["cutoff"]; cut10 = sens[10]["cutoff"]
    # higher bad:good cost ratio -> stricter (lower) cutoff -> fewer approvals
    assert cut10 < cut3
    assert sens[10]["approval_rate"] <= sens[3]["approval_rate"]


def test_policy_metrics_fields():
    y, p = _y_p()
    m = policy_metrics(p, y, 0.25, 0.6, 5000, 1000)
    for k in ["cutoff", "approval_rate", "n_approved", "bad_rate_among_approved",
              "n_bad_approved", "expected_cost_per_applicant"]:
        assert k in m
