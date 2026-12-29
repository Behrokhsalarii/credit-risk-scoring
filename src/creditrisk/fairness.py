"""Fairness / adverse-impact audit for protected and sensitive attributes.

Default policy (super-prompt RULE 10): personal_status_sex and foreign_worker
are EXCLUDED from model features. This module audits whether the deployed policy
still produces disparate approval rates across those groups and across age
bands, reporting the EEOC four-fifths (0.80) adverse-impact ratio (AIR) and
TPR/FPR gaps with group sizes and the small-sample caveat.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def group_stats(pd_arr, y, groups, cutoff):
    """Approval rate, TPR, FPR and bad rate per group at a given cutoff."""
    pd_arr = np.asarray(pd_arr)
    y = np.asarray(y)
    approve = pd_arr >= cutoff
    out = {}
    for g in np.unique(groups):
        m = groups == g
        n = int(m.sum())
        if n == 0:
            continue
        appr = int((approve & m).sum())
        ar = appr / n
        tpr = (approve & m & (y == 1)).sum() / max(1, (m & (y == 1)).sum())
        fpr = (approve & m & (y == 0)).sum() / max(1, (m & (y == 0)).sum())
        bad = (m & (y == 1)).sum() / max(1, n)
        out[g] = {"n": n, "approval_rate": float(ar), "tpr": float(tpr),
                  "fpr": float(fpr), "base_rate": float(bad)}
    return out


def adverse_impact_ratio(stats: dict) -> float:
    """min/max approval-rate ratio across groups (EEOC four-fifths rule)."""
    rates = [v["approval_rate"] for v in stats.values() if v["n"] > 0]
    if not rates or max(rates) == 0:
        return float("nan")
    return float(min(rates) / max(rates))


def fairness_audit(df, pd_arr, y, cutoff, protected_cols, age_col="age",
                   age_bands=None, four_fifths: float = 0.80):
    """Build a fairness table across protected attributes and age bands."""
    pd_arr = np.asarray(pd_arr)
    y = np.asarray(y)
    rows = []
    for col in protected_cols:
        if col not in df.columns:
            continue
        stats = group_stats(pd_arr, y, df[col].astype(str).values, cutoff)
        air = adverse_impact_ratio(stats)
        for g, s in stats.items():
            rows.append({
                "attribute": col, "group": g, "n": s["n"],
                "approval_rate": s["approval_rate"], "tpr": s["tpr"], "fpr": s["fpr"],
                "base_rate": s["base_rate"],
            })
        rows.append({"attribute": col, "group": "AIR(min/max)", "n": np.nan,
                     "approval_rate": air, "tpr": np.nan, "fpr": np.nan,
                     "base_rate": np.nan})
    if age_bands is not None and age_col in df.columns:
        ages = df[age_col].to_numpy()
        labels = []
        for lo, hi in age_bands:
            labels.append(f"{lo}-{hi}")
        age_group = pd.cut(pd.Series(ages), [0] + [hi for _, hi in age_bands], labels=labels,
                           include_lowest=True).astype(str)
        stats = group_stats(pd_arr, y, np.asarray(age_group), cutoff)
        for g, s in stats.items():
            rows.append({"attribute": age_col, "group": g, "n": s["n"],
                         "approval_rate": s["approval_rate"], "tpr": s["tpr"],
                         "fpr": s["fpr"], "base_rate": s["base_rate"]})
    table = pd.DataFrame(rows)
    triggered = False
    if "AIR(min/max)" in table["group"].values:
        air_vals = table.loc[table["group"] == "AIR(min/max)", "approval_rate"]
        triggered = bool((air_vals < four_fifths).any())
    return table, bool(triggered)
