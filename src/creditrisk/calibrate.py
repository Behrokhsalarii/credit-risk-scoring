"""Probability calibration for PD (non-negotiable for any PD use).

The raw model probability is NOT a PD until recalibrated. We choose between
sigmoid (Platt) and isotonic recalibration by out-of-fold Brier + ECE, then
ship a wrapper that exposes a calibrated ``predict_proba``. Balanced class
weights / resampling distortion is repaired here, never shipped raw.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


class PlattCalibrator:
    """Logistic recalibration on log-odds (Platt scaling)."""

    def __init__(self):
        self.lr = LogisticRegression(C=1e6, max_iter=1000)

    def fit(self, p_raw, y):
        p = np.clip(np.asarray(p_raw, dtype=float), 1e-6, 1 - 1e-6)
        z = np.log(p / (1 - p)).reshape(-1, 1)
        self.lr.fit(z, np.asarray(y))
        return self

    def predict_proba(self, p_raw):
        p = np.clip(np.asarray(p_raw, dtype=float), 1e-6, 1 - 1e-6)
        z = np.log(p / (1 - p)).reshape(-1, 1)
        return self.lr.predict_proba(z)[:, 1]


class IsotonicCalibrator:
    def fit(self, p_raw, y):
        self.iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        self.iso.fit(np.asarray(p_raw, dtype=float), np.asarray(y))
        return self

    def predict_proba(self, p_raw):
        return self.iso.predict(np.asarray(p_raw, dtype=float))


def choose_calibrator(p_raw, y):
    """Fit both, pick the one with lower OOF Brier (+ secondary ECE tie-break)."""
    from .evaluate import brier_score, ece
    results = {}
    for name, cls in [("sigmoid", PlattCalibrator), ("isotonic", IsotonicCalibrator)]:
        cal = cls().fit(p_raw, y)
        pred = cal.predict_proba(p_raw)
        results[name] = (brier_score(y, pred), ece(y, pred), cal)
    # primary: Brier; tie-break: ECE
    best = min(results.items(), key=lambda kv: (kv[1][0], kv[1][1]))
    return best[0], best[1][2]


class CalibratedModel:
    """Wraps a fitted (possibly pipelined) estimator with a probability calibrator.

    The calibrator is fit on OUT-OF-FOLD raw probabilities so it cannot leak.
    ``raw_proba`` returns the uncalibrated probability; ``predict_proba`` the
    calibrated PD. ``decision_function`` (log-odds) is available for scorecards.
    """

    def __init__(self, estimator, calibrator, calibrator_name):
        self.estimator = estimator
        self.calibrator = calibrator
        self.calibrator_name = calibrator_name

    def raw_proba(self, X):
        return self.estimator.predict_proba(X)[:, 1]

    def predict_proba(self, X):
        return self.calibrator.predict_proba(self.raw_proba(X))

    def decision_function(self, X):
        p = np.clip(self.raw_proba(X), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)

    @property
    def calibrator_type(self):
        return self.calibrator_name
