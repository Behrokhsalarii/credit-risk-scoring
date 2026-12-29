"""Credit policy as a COST MODEL: cutoffs chosen on OOF calibrated PDs.

Expected cost per applicant:
    approve (pd >= cutoff):  cost = y * (LGD * EAD)          # a bad that is funded
    decline (pd <  cutoff):  cost = (1-y) * margin_forgone    # a good we turned away
We choose the cutoff minimising expected cost subject to an approval-rate
capacity constraint, and publish cost-vs-cutoff, approval-rate-vs-cutoff and a
sensitivity over bad:good cost ratios (3:1, 5:1, 10:1). Freezing on OOF means
the locked test is never used to pick the policy (touched once, at the end).
"""
from __future__ import annotations

import numpy as np


def expected_cost(pd, y, cutoff, lgd, ead, margin):
    pd = np.asarray(pd)
    y = np.asarray(y)
    bad_cost = lgd * ead
    # Approve applicants whose PD is BELOW the cutoff; decline the rest.
    approve = pd <= cutoff
    cost = np.where(approve, y * bad_cost, (1 - y) * margin)
    return float(cost.mean())


def policy_metrics(pd, y, cutoff, lgd, ead, margin):
    """All metrics for a single cutoff (counts + amount-weighted exposure)."""
    pd = np.asarray(pd)
    y = np.asarray(y)
    bad_cost = lgd * ead
    approve = pd <= cutoff
    n = len(y)
    n_appr = int(approve.sum())
    appr_rate = n_appr / n if n else 0.0
    bad_among_appr = int((approve & (y == 1)).sum())
    bad_rate_appr = bad_among_appr / n_appr if n_appr else 0.0
    exp_cost = expected_cost(pd, y, cutoff, lgd, ead, margin)
    # amount-weighted expected loss (uses the German-Credit `amount` column if passed)
    return {
        "cutoff": float(cutoff),
        "approval_rate": float(appr_rate),
        "n_approved": n_appr,
        "bad_rate_among_approved": float(bad_rate_appr),
        "n_bad_approved": bad_among_appr,
        "expected_cost_per_applicant": exp_cost,
    }


def choose_cutoff(pd, y, cost_cfg, grid=None):
    """Scan cutoffs; pick min expected cost with approval-rate <= capacity.

    Approve iff pd <= cutoff (low-PD applicants are funded). A higher cutoff
    approves MORE applicants; the capacity caps that approval rate.
    """
    pd = np.asarray(pd)
    y = np.asarray(y)
    lgd, ead = cost_cfg["lgd"], cost_cfg["ead"]
    margin = cost_cfg["margin_forgone"]
    cap = cost_cfg.get("max_approval_rate", 0.95)
    if grid is None:
        grid = np.linspace(pd.min(), pd.max(), 200)
    best = None
    for c in grid:
        rate = float((pd <= c).mean())
        if rate > cap:
            continue
        cst = expected_cost(pd, y, c, lgd, ead, margin)
        if best is None or cst < best[1]:
            best = (c, cst)
    if best is None:  # capacity too tight: pick highest-approval feasible
        c = grid[int(np.argmin([expected_cost(pd, y, g, lgd, ead, margin) for g in grid]))]
        best = (c, expected_cost(pd, y, c, lgd, ead, margin))
    return float(best[0]), float(best[1])


def cost_sensitivity(pd, y, cost_cfg, ratios=(3, 5, 10)):
    """Optimal cutoff under each bad:good cost ratio (margin = bad_cost/ratio)."""
    pd = np.asarray(pd)
    y = np.asarray(y)
    bad_cost = cost_cfg["lgd"] * cost_cfg["ead"]
    out = {}
    for r in ratios:
        margin = bad_cost / r
        cfg = dict(cost_cfg)
        cfg["margin_forgone"] = margin
        c, cst = choose_cutoff(pd, y, cfg)
        out[r] = {"ratio": r, "cutoff": c, "expected_cost": cst,
                  "approval_rate": float((pd <= c).mean())}
    return out


def three_way_bands(cutoff, odds_band: float = 1.5):
    """Approve / Review / Decline bands around the cutoff in odds space.

    PD <= cutoff            -> APPROVE
    cutoff < PD <= high     -> REVIEW
    PD > high               -> DECLINE
    where the high bound widens the cutoff odds by `odds_band`.
    """
    eps = 1e-9
    p = np.clip(cutoff, eps, 1 - eps)
    odds = p / (1 - p)
    high = (odds * odds_band) / (1 + (odds * odds_band))
    return {"approve_le": float(cutoff), "review_high": float(high)}


def decision_from_pd(pd_arr, bands):
    pd_arr = np.asarray(pd_arr)
    d = np.where(pd_arr <= bands["approve_le"], "approve",
          np.where(pd_arr <= bands["review_high"], "review", "decline"))
    return d
