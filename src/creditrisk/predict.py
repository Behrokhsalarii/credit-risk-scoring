"""Production scoring CLI: applicant-level PD, scorecard points, band and decision.

Loads the calibrated model bundle and reconstructs the scorecard from the saved
pipeline (WOE transformer + logistic coefficients) using the frozen anchor. It
refuses mismatched columns by name so upstream schema drift fails loudly.
"""
from __future__ import annotations

import argparse
import json
import math
import os

import joblib
import numpy as np
import pandas as pd

from . import scorecard as sc
from .config import REPO_ROOT, load_config
from .schema import RAW_COLUMNS
from .threshold import decision_from_pd

MODELS_DIR = os.path.join(REPO_ROOT, "models")


def load_scorer():
    """Return (calibrated_model, scorecard_dict, bands, feature_names)."""
    cfg = load_config()
    cal = joblib.load(os.path.join(MODELS_DIR, "credit_model.joblib"))
    meta = json.load(open(os.path.join(MODELS_DIR, "model_metadata.json")))

    pipe = cal.estimator
    transformer = pipe.named_steps["woe"]
    lr = pipe.named_steps["lr"]
    anchor = meta["scorecard_anchor"]
    pdo = float(anchor["pdo"]); base_score = float(anchor["base_score"]); base_odds = float(anchor["base_odds"])
    rp = int(anchor.get("round_points", 1))
    factor = pdo / math.log(2)
    intercept_lr = float(lr.intercept_[0])
    intercept_points = base_score - factor * math.log(base_odds) + factor * intercept_lr

    sc_dict = {
        "factor": factor, "base_score": base_score, "base_odds": base_odds, "pdo": pdo,
        "intercept_points": intercept_points, "intercept_lr": intercept_lr,
        "features": list(transformer.train_cols_), "coef": np.asarray(lr.coef_[0], dtype=float),
        "round_points": rp, "transformer": transformer, "lr_estimator": lr,
    }
    bands = meta["frozen_cutoffs"]["bands"]
    return cal, sc_dict, bands, meta["feature_order"]


def score_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Score a raw applicant frame: PD, points, score, band, decision."""
    cal, sc_dict, bands, feat_order = load_scorer()
    missing = [c for c in feat_order if c not in df.columns]
    if missing:
        raise ValueError(f"missing required feature columns: {missing}")
    extra = [c for c in df.columns if c not in RAW_COLUMNS and c not in ("default",)]
    if extra:
        raise ValueError(f"unexpected columns not in dataset schema: {extra}")
    pd_arr = cal.predict_proba(df[feat_order])
    out = df.copy()
    out["pd"] = pd_arr
    scores, decisions = [], []
    for _, row in df.iterrows():
        res = sc.score_applicant(row, sc_dict)
        scores.append(res["total_score"])
        decisions.append(decision_from_pd([pd_arr[_]], bands)[0])
    out["score"] = scores
    out["decision"] = decisions
    return out


def main():
    ap = argparse.ArgumentParser(description="Score applicants with the credit model.")
    ap.add_argument("input_csv", help="CSV of applicants with raw feature columns")
    ap.add_argument("--out", default="reports/applicant_scores.csv")
    args = ap.parse_args()
    df = pd.read_csv(args.input_csv)
    scored = score_frame(df)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    scored.to_csv(args.out, index=False)
    print(f"Scored {len(scored)} applicants -> {args.out}")


if __name__ == "__main__":
    main()
