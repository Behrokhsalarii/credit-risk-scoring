"""Metrics, calibration and uncertainty tests."""
from __future__ import annotations

import numpy as np
import pytest

from creditrisk import evaluate as ev
from creditrisk.calibrate import CalibratedModel, choose_calibrator
from creditrisk.pipelines import build_pipelines


def _y_p(n=400, seed=7):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.3).astype(int)
    p = np.clip(y * 0.6 + rng.normal(0, 0.15, n), 0.01, 0.99)
    return y, p


def test_gini_is_twice_auc_minus_one():
    y, p = _y_p()
    auc = ev.roc_auc_score_safe(y, p)
    assert ev.gini(auc) == pytest.approx(2 * auc - 1)


def test_ks_between_zero_and_one():
    y, p = _y_p()
    ks = ev.ks_statistic(y, p)
    assert 0.0 <= ks <= 1.0


def test_brier_and_logloss_finite():
    y, p = _y_p()
    assert ev.brier_score(y, p) >= 0
    assert ev.logloss(y, p) >= 0


def test_ece_and_calibration_in_the_large():
    y, p = _y_p()
    ece = ev.ece(y, p, n_bins=5)
    cal = ev.calibration_in_the_large(y, p)
    assert ece >= 0
    assert "calibration_slope" in cal and "calibration_intercept" in cal


def test_reliability_table_structure():
    y, p = _y_p()
    tbl = ev.reliability_table(y, p, n_bins=5)
    assert {"mean_predicted", "fraction_positive"}.issubset(tbl.keys())
    assert len(tbl["mean_predicted"]) == len(tbl["fraction_positive"]) >= 2
    assert all(0 <= v <= 1 for v in tbl["fraction_positive"])


def test_bootstrap_ci_brackets_point():
    y, p = _y_p()
    pt, lo, hi = ev.bootstrap_ci(y, p, ev.roc_auc_score_safe, 200, 42)
    assert lo <= pt <= hi


def test_band_calibration_has_wilson_intervals():
    y, p = _y_p()
    scores = np.linspace(200, 800, len(y))
    tbl = ev.band_calibration_table(y, p, scores, n_bands=5)
    assert tbl, "expected at least one band"
    assert "observed_ci_low" in tbl[0] and "observed_ci_high" in tbl[0]
    for r in tbl:
        assert r["observed_ci_low"] <= r["observed_bad_rate"] <= r["observed_ci_high"]


def test_choose_calibrator_returns_valid_method():
    y, p = _y_p()
    method, calibrator = choose_calibrator(p, y)
    assert method in {"platt", "isotonic"}
    assert calibrator is not None


def test_calibrated_model_proba_in_unit_interval(small_synthetic, config):
    y = small_synthetic["default"].to_numpy()
    X = small_synthetic.drop(columns=["default"])
    pipe = build_pipelines(config)["lr_woe"]
    pipe.fit(X, y)
    method, cal = choose_calibrator(pipe.predict_proba(X)[:, 1], y)
    cm = CalibratedModel(pipe, cal, method)
    proba = cm.predict_proba(X)
    assert np.all(proba >= 0) and np.all(proba <= 1)
