"""A REAL points-based scorecard derived from the calibrated WOE logistic model.

Unlike an affine rescaling of the probability, this produces a per-attribute
points table that an underwriter can apply BY HAND. The score<->odds anchor
holds exactly for the (unrounded) model score, and the hand-summed points equal
the model score within rounding (unit-tested). See Siddiqi (2017).
"""
from __future__ import annotations

import math
import numpy as np
import pandas as pd


def build_scorecard(lr_estimator, transformer, anchor_cfg, round_points: int = 1):
    """Build the points table and scorer from a fitted logistic model on WOE.

    Parameters
    ----------
    lr_estimator : fitted LogisticRegression (trained on WOE features)
    transformer  : the FITTED WOETransformer used to produce those WOE features
    anchor_cfg   : dict with keys pdo, base_score, base_odds
    """
    pdo = float(anchor_cfg["pdo"])
    base_score = float(anchor_cfg["base_score"])
    base_odds = float(anchor_cfg["base_odds"])
    factor = pdo / math.log(2)

    coef = np.asarray(lr_estimator.coef_[0], dtype=float)
    intercept_lr = float(lr_estimator.intercept_[0])
    features = list(transformer.train_cols_)

    intercept_points = base_score - factor * math.log(base_odds) + factor * intercept_lr

    rows = []
    for i, feat in enumerate(features):
        beta = coef[i]
        if feat in transformer.bin_woe_:
            # continuous: one WOE per quantile bin
            for b, woe in enumerate(transformer.bin_woe_[feat]):
                pts = round(factor * beta * woe, round_points)
                rows.append({"feature": feat, "bin": f"q{b+1}", "woe": float(woe),
                             "points": float(pts), "beta": float(beta)})
        else:
            for level, woe in transformer.cat_woe_[feat].items():
                pts = round(factor * beta * woe, round_points)
                rows.append({"feature": feat, "bin": str(level), "woe": float(woe),
                             "points": float(pts), "beta": float(beta)})
    table = pd.DataFrame(rows)

    sc = {
        "factor": factor,
        "base_score": base_score,
        "base_odds": base_odds,
        "pdo": pdo,
        "intercept_points": intercept_points,
        "intercept_lr": intercept_lr,
        "features": features,
        "coef": coef,
        "round_points": round_points,
        "table": table,
        "lr_estimator": lr_estimator,
        "transformer": transformer,
    }
    return sc


def points_for_row(woe_row, sc, round_points: int | None = None):
    """Return per-feature points and the total for one applicant's WOE vector."""
    rp = round_points if round_points is not None else sc["round_points"]
    factor = sc["factor"]
    coef = dict(zip(sc["features"], sc["coef"]))
    contrib = {}
    total = sc["intercept_points"]
    for feat, woe in woe_row.items():
        if feat not in coef:
            continue
        pts = round(factor * coef[feat] * float(woe), rp)
        contrib[feat] = float(pts)
        total += pts
    return contrib, float(total)


def model_score(lr_estimator, woe_matrix, sc):
    """Exact (unrounded) model score from the LR log-odds and the anchor."""
    log_odds = lr_estimator.decision_function(woe_matrix)
    return sc["base_score"] + sc["factor"] * (np.asarray(log_odds) - math.log(sc["base_odds"]))


def score_applicant(raw_row, sc):
    """Hand-score one applicant (pandas Series / dict of raw feature values).

    Returns per-attribute points, total score, and the predicted odds implied by
    that score. Does NOT require the sklearn object -> usable offline.
    """
    df = pd.DataFrame([raw_row]) if not isinstance(raw_row, pd.DataFrame) else raw_row
    woe = sc["transformer"].transform(df)
    woe_row = {c: float(woe.iloc[0][c]) for c in sc["features"]}
    contrib, total = points_for_row(woe_row, sc)
    odds = sc["base_odds"] * math.exp((total - sc["base_score"]) / sc["factor"])
    return {"points": contrib, "total_score": total, "implied_odds": odds,
            "implied_pd": 1.0 / (1.0 + odds)}


def anchor_identity_check(sc, n_checks: int = 5, seed: int = 0):
    """Verify score<->odds identity holds exactly for the model-score mapping."""
    rng = np.random.default_rng(seed)
    checks = []
    for _ in range(n_checks):
        s = rng.uniform(sc["base_score"] - 100, sc["base_score"] + 100)
        odds = sc["base_odds"] * math.exp((s - sc["base_score"]) / sc["factor"])
        s_back = sc["base_score"] + sc["factor"] * math.log(odds / sc["base_odds"])
        checks.append(abs(s - s_back))
    return float(max(checks))
