"""Repeated stratified CV on trainval: honest selection + out-of-fold (OOF) probs.

OOF predictions drive calibration, threshold selection and fairness on trainval,
so the locked test is never touched until the final stage. Because each pipeline
refits its transformer inside every fold, there is no leakage by construction.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold

from .config import load_config
from .schema import TARGET


def repeated_cv(pipelines, df, cfg=None, n_splits=None, n_repeats=None):
    """Run repeated stratified CV for every family.

    Returns dict: family -> {
        "fold_aucs": list[float], "mean": float, "std": float,
        "oof_proba": np.ndarray (len trainval), "oof_pred": np.ndarray,
    }.
    """
    cfg = cfg or load_config()
    n_splits = n_splits or cfg["cv"]["n_splits"]
    n_repeats = n_repeats or cfg["cv"]["n_repeats"]
    X = df.drop(columns=[TARGET])
    y = df[TARGET].to_numpy()
    results = {}
    for name, pipe in pipelines.items():
        rskf = RepeatedStratifiedKFold(
            n_splits=n_splits, n_repeats=n_repeats, random_state=int(cfg["random_state"]))
        oof = np.full(len(y), np.nan)
        aucs = []
        for tr, va in rskf.split(X, y):
            clone = __import__("sklearn").clone(pipe)
            clone.fit(X.iloc[tr], y[tr])
            p = clone.predict_proba(X.iloc[va])[:, 1]
            oof[va] = p
            aucs.append(roc_auc_score(y[va], p))
        results[name] = {
            "fold_aucs": aucs,
            "mean": float(np.mean(aucs)),
            "std": float(np.std(aucs)),
            "oof_proba": oof,
            "oof_pred": (oof >= 0.5).astype(int),
        }
    return results

