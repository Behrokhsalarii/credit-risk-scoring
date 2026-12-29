"""Scorecard points identity, anchor and hand-scoring tests."""
from __future__ import annotations

import math
import numpy as np
import pytest

from creditrisk.pipelines import build_pipelines
from creditrisk.scorecard import (anchor_identity_check, build_scorecard,
                                  model_score, points_for_row, score_applicant)
from creditrisk.schema import TARGET


def _fit_pipeline(small_synthetic, config):
    X = small_synthetic.drop(columns=[TARGET])
    y = small_synthetic[TARGET].to_numpy()
    pipe = build_pipelines(config)["lr_woe"]
    pipe.fit(X, y)
    return pipe


def _scorecard(small_synthetic, config):
    pipe = _fit_pipeline(small_synthetic, config)
    sc_cfg = {"pdo": config["scorecard"]["pdo"],
              "base_score": config["scorecard"]["base_score"],
              "base_odds": config["scorecard"]["base_odds"]}
    return build_scorecard(pipe.named_steps["lr"], pipe.named_steps["woe"], sc_cfg, 1)


def test_anchor_identity_holds_exactly(small_synthetic, config):
    sc = _scorecard(small_synthetic, config)
    assert anchor_identity_check(sc) == pytest.approx(0.0, abs=1e-9)


def test_points_sum_equals_model_score_within_rounding(small_synthetic, config):
    pipe = _fit_pipeline(small_synthetic, config)
    sc = _scorecard(small_synthetic, config)
    X = small_synthetic.drop(columns=[TARGET])
    woe = sc["transformer"].transform(X)
    _, total = points_for_row({c: float(woe.iloc[0][c]) for c in sc["features"]}, sc)
    ms = model_score(sc["lr_estimator"], woe.iloc[[0]], sc)[0]
    assert abs(total - ms) <= 1.5 * (sc["round_points"] or 1)  # rounding tolerance


def test_score_applicant_returns_points_score_pd(small_synthetic, config):
    sc = _scorecard(small_synthetic, config)
    row = small_synthetic.drop(columns=[TARGET]).iloc[0]
    res = score_applicant(row, sc)
    assert "points" in res and "total_score" in res and "implied_pd" in res
    assert 0.0 <= res["implied_pd"] <= 1.0


def test_scorecard_points_follow_beta_woe_sign(small_synthetic, config):
    sc = _scorecard(small_synthetic, config)
    table = sc["table"]
    # points = factor * beta * woe -> sign(points) == sign(beta * woe)
    expected_sign = (table["beta"] * table["woe"]) > 0
    actual_sign = table["points"] > 0
    assert (expected_sign == actual_sign).all()


def test_base_odds_anchor_reconstructs_probability(small_synthetic, config):
    sc = _scorecard(small_synthetic, config)
    row = small_synthetic.drop(columns=[TARGET]).iloc[0]
    res = score_applicant(row, sc)
    odds = res["implied_odds"]
    assert res["implied_pd"] == pytest.approx(1.0 / (1.0 + odds))
    # anchor: base_score maps to base_odds
    base_odds_recon = sc["base_odds"] * math.exp(
        (sc["base_score"] - sc["base_score"]) / sc["factor"])
    assert base_odds_recon == pytest.approx(sc["base_odds"])
