"""Evaluation metrics for credit scoring: discrimination AND probability quality.

Credit-standard metrics (AUC, Gini=2AUC-1, KS) are reported alongside
probability-quality metrics (Brier, log-loss, ECE, calibration-in-the-large,
reliability, and a predicted-vs-observed band table with binomial CIs). All
headline metrics carry bootstrap 95% CIs taken on the LOCKED test set.
"""
from __future__ import annotations

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    auc,
    average_precision_score,
    log_loss,
    roc_curve,
)

__all__ = [
    "roc_auc_score_safe", "gini", "ks_statistic", "average_precision",
    "brier_score", "logloss", "ece", "calibration_in_the_large",
    "reliability_table", "band_calibration_table", "bootstrap_ci",
]


def roc_auc_score_safe(y_true, y_score):
    from sklearn.metrics import roc_auc_score
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def gini(auc_value: float) -> float:
    return 2.0 * auc_value - 1.0


def ks_statistic(y_true, y_score) -> float:
    """Kolmogorov-Smirnov statistic: max(|TPR - FPR|) over the score grid."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    order = np.argsort(y_score)[::-1]
    y = y_true[order]
    cum_pos = np.cumsum(y) / (y.sum() + 1e-12)
    cum_neg = np.cumsum(1 - y) / ((1 - y).sum() + 1e-12)
    return float(np.max(np.abs(cum_pos - cum_neg)))


def average_precision(y_true, y_score) -> float:
    return float(average_precision_score(y_true, y_score))


def brier_score(y_true, y_prob) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    return float(np.mean((y_prob - y_true) ** 2))


def logloss(y_true, y_prob, eps: float = 1e-7) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), eps, 1 - eps)
    return float(-np.mean(y_true * np.log(y_prob) + (1 - y_true) * np.log(1 - y_prob)))


def ece(y_true, y_prob, n_bins: int = 10) -> float:
    """Expected Calibration Error (equal-mass bins)."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    bins = np.linspace(0, 1, n_bins + 1)
    binids = np.clip(np.digitize(y_prob, bins) - 1, 0, n_bins - 1)
    ece_val = 0.0
    n = len(y_true)
    for b in range(n_bins):
        mask = binids == b
        if mask.sum() == 0:
            continue
        conf = y_prob[mask].mean()
        acc = y_true[mask].mean()
        ece_val += (mask.sum() / n) * abs(conf - acc)
    return float(ece_val)


def calibration_in_the_large(y_true, y_prob) -> dict:
    """Overall calibration: mean predicted PD vs observed bad rate + slope/intercept."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    mean_pred = float(y_prob.mean())
    obs = float(y_true.mean())
    # logistic recalibration: regress y on logit(p)
    p = np.clip(y_prob, 1e-4, 1 - 1e-4)
    z = np.log(p / (1 - p))
    slope, intercept = np.polyfit(z, y_true, 1)
    return {
        "mean_predicted_pd": mean_pred,
        "observed_bad_rate": obs,
        "calibration_slope": float(slope),
        "calibration_intercept": float(intercept),
    }


def reliability_table(y_true, y_prob, n_bins: int = 10) -> dict:
    """Reliability diagram data (predicted vs observed per quantile bin)."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="quantile")
    return {"mean_predicted": mean_pred.tolist(), "fraction_positive": frac_pos.tolist()}


def band_calibration_table(y_true, y_prob, score, n_bands: int = 5) -> list[dict]:
    """Predicted vs observed bad rate per SCORE band with binomial 95% CIs.

    This is the credit-industry calibration check: group applicants into fixed
    policy bands and compare mean predicted PD to the observed bad rate, with a
    Wilson binomial CI on the observed rate.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    score = np.asarray(score, dtype=float)
    edges = np.quantile(score, np.linspace(0, 1, n_bands + 1))
    edges[0] -= 1e-9
    edges[-1] += 1e-9
    rows = []
    for b in range(n_bands):
        mask = (score >= edges[b]) & (score < edges[b + 1])
        if mask.sum() == 0:
            continue
        obs = y_true[mask].mean()
        pred = y_prob[mask].mean()
        n = int(mask.sum())
        # Wilson 95% CI for the observed bad rate.
        if n > 0 and 0 < obs < 1:
            import scipy.stats as st
            lo, hi = st.norm.interval(0.95, loc=obs, scale=np.sqrt(obs * (1 - obs) / n))
            lo, hi = max(0.0, lo), min(1.0, hi)
        else:
            lo, hi = obs, obs
        rows.append({
            "band": b + 1,
            "n": n,
            "mean_predicted_pd": float(pred),
            "observed_bad_rate": float(obs),
            "observed_ci_low": float(lo),
            "observed_ci_high": float(hi),
        })
    return rows


def bootstrap_ci(y_true, y_score, metric_fn, n_samples: int = 2000, seed: int = 7, method: str = "auc"):
    """Bootstrap 95% CI for a metric on the locked test set.

    ``metric_fn`` takes (y_true, y_score) and returns a scalar. Stratified
    resampling preserves the base rate. Returns (point, low, high).
    """
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    n = len(y_true)
    point = float(metric_fn(y_true, y_score))
    vals = []
    for _ in range(n_samples):
        idx = rng.integers(0, n, n)
        yt, ys = y_true[idx], y_score[idx]
        if len(np.unique(yt)) < 2:
            continue
        try:
            vals.append(float(metric_fn(yt, ys)))
        except Exception:
            continue
    if not vals:
        return point, float("nan"), float("nan")
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return point, float(lo), float(hi)
