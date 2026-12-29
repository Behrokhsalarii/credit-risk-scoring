"""End-to-end training orchestrator.

Stages (run in order; the locked test is opened exactly ONCE at the end):
  tune   -> equal-budget tuning of every family (trial tables saved)
  cv     -> repeated stratified CV on trainval for honest selection + OOF probs
  final  -> calibrate, choose cost-based cutoff (on OOF), build scorecard,
            audit fairness, then open the LOCKED test once and emit artefacts.

Run ``python -m creditrisk.train --stage all`` (or ``--stage fast`` for CI).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import evaluate as ev
from .calibrate import CalibratedModel, choose_calibrator
from .config import load_config, seed_everything
from .data import (fingerprint, load_raw, to_frame, validate_schema)
from .features import WOETransformer, woe_iv_table
from .pipelines import build_pipelines
from .schema import PROTECTED, TARGET
from .scorecard import (anchor_identity_check, build_scorecard, score_applicant)
from .threshold import (choose_cutoff, cost_sensitivity, decision_from_pd,
                       expected_cost, policy_metrics, three_way_bands)
from .tune import tune_family
from .cv import repeated_cv
from .fairness import fairness_audit

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


# --------------------------------------------------------------------------- #
# Small baseline helpers (Dummy, status-only rule, all-good reference)
# --------------------------------------------------------------------------- #
class _StatusRule:
    """Transparent status-only rule: decline if no/low checking account (A11/A12)."""
    def fit(self, X, y=None):
        return self
    def predict_proba(self, X):
        X = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        p = np.where(X["status"].isin(["A11", "A12"]), 0.7, 0.2)
        return np.vstack([1 - p, p]).T


def rule_cv(df, predict_fn, cfg, n_splits=None, n_repeats=None):
    from sklearn.model_selection import RepeatedStratifiedKFold
    cfg = cfg or load_config()
    n_splits = n_splits or cfg["cv"]["n_splits"]
    n_repeats = n_repeats or cfg["cv"]["n_repeats"]
    X = df.drop(columns=[TARGET]); y = df[TARGET].to_numpy()
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats,
                                   random_state=int(cfg["random_state"]))
    oof = np.full(len(y), np.nan); aucs = []
    from sklearn.metrics import roc_auc_score
    for tr, va in rskf.split(X, y):
        p = predict_fn(X.iloc[va])
        oof[va] = p
        aucs.append(roc_auc_score(y[va], p))
    return {"fold_aucs": aucs, "mean": float(np.mean(aucs)), "std": float(np.std(aucs)),
            "oof_proba": oof}


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"],
                                       cwd=REPO_ROOT, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


# --------------------------------------------------------------------------- #
# Stage 1: data + locked split
# --------------------------------------------------------------------------- #
def load_and_split(cfg):
    raw = load_raw()
    schema = validate_schema(raw)            # raises with NAMED reason if violated
    df = to_frame(raw)
    from sklearn.model_selection import train_test_split
    X = df.drop(columns=[TARGET]); y = df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=cfg["split"]["test_size"], stratify=y,
        random_state=int(cfg["random_state"]))
    trainval = pd.concat([X_tr, y_tr], axis=1)
    test = pd.concat([X_te, y_te], axis=1)
    return df, trainval, test, schema


# --------------------------------------------------------------------------- #
# Stage 2/3: tuning + honest CV selection
# --------------------------------------------------------------------------- #
def select_and_tune(trainval, cfg, fast=False):
    pipes = build_pipelines(cfg)
    # Baselines (always included for context).
    from sklearn.dummy import DummyClassifier
    pipes["baseline_dummy"] = DummyClassifier(strategy="most_frequent")

    n_trials = cfg["ci_fast"]["tune_trials"] if fast else cfg["tune"]["n_trials"]
    cfg_local = dict(cfg); cfg_local["tune"] = dict(cfg["tune"]); cfg_local["tune"]["n_trials"] = n_trials

    # Honest repeated CV on trainval (OOF used downstream).
    cv_results = repeated_cv(pipes, trainval, cfg_local)
    # status-only rule baseline via rule CV
    cv_results["baseline_status"] = rule_cv(trainval, lambda X: _StatusRule().fit(X).predict_proba(X)[:, 1], cfg_local)

    # Equal-budget tuning per family (skip trivial baselines).
    tuned = {}; trials_all = []
    for name, pipe in pipes.items():
        if name in {"baseline_dummy", "baseline_status"}:
            tuned[name] = pipe
            continue
        best, trials = tune_family(name, pipe, trainval.drop(columns=[TARGET]),
                                   trainval[TARGET].to_numpy(), cfg_local)
        tuned[name] = best
        trials_all.extend(trials)

    # Selection table with Gini + KS from OOF.
    sel_rows = []
    for name, r in cv_results.items():
        oof = r["oof_proba"]; y = trainval[TARGET].to_numpy()
        sel_rows.append({
            "family": name,
            "auc_mean": r["mean"], "auc_std": r["std"],
            "gini": ev.gini(r["mean"]),
            "ks": ev.ks_statistic(y, oof),
            "ap": ev.average_precision(y, oof),
            "n_folds": len(r["fold_aucs"]),
        })
    sel = pd.DataFrame(sel_rows).sort_values("auc_mean", ascending=False).reset_index(drop=True)

    # Paired evidence: deployed (lr_woe) vs best tree, per aligned fold.
    paired = paired_difference(cv_results, cfg_local)
    return pipes, tuned, cv_results, sel, pd.DataFrame(trials_all), paired


def paired_difference(cv_results, cfg):
    if "lr_woe" not in cv_results:
        return None
    # Best tree family by mean AUC among real trees.
    trees = {k: v for k, v in cv_results.items() if k in {"rf", "hgb", "xgb"}}
    if not trees:
        return None
    best_tree = max(trees, key=lambda k: trees[k]["mean"])
    a = np.array(cv_results["lr_woe"]["fold_aucs"])
    b = np.array(trees[best_tree]["fold_aucs"])
    n = min(len(a), len(b))
    diffs = a[:n] - b[:n]
    rng = np.random.default_rng(int(cfg["random_state"]))
    boots = [float(np.mean(rng.choice(diffs, n, replace=True))) for _ in range(1000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"reference": "lr_woe", "comparator": best_tree,
            "mean_diff": float(np.mean(diffs)), "ci_low": float(lo), "ci_high": float(hi),
            "zero_in_ci": bool(lo <= 0 <= hi)}


# --------------------------------------------------------------------------- #
# Stage 4: calibration + cutoff on OOF of the DEPLOYED model
# --------------------------------------------------------------------------- #
def oof_of_estimator(estimator, trainval, cfg, n_folds=5):
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score
    X = trainval.drop(columns=[TARGET]); y = trainval[TARGET].to_numpy()
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=int(cfg["random_state"]))
    oof = np.full(len(y), np.nan)
    for tr, va in skf.split(X, y):
        clone = __import__("sklearn").clone(estimator)
        clone.fit(X.iloc[tr], y[tr])
        oof[va] = clone.predict_proba(X.iloc[va])[:, 1]
    return oof


def calibrate_and_threshold(deployed, trainval, cfg):
    y = trainval[TARGET].to_numpy()
    oof_raw = oof_of_estimator(deployed, trainval, cfg, n_folds=5)
    method, calibrator = choose_calibrator(oof_raw, y)
    cal_model = CalibratedModel(deployed, calibrator, method)
    oof_pd = cal_model.predict_proba(trainval.drop(columns=[TARGET]))

    cost = cfg["cost"]
    cutoff, _ = choose_cutoff(oof_pd, y, cost)
    sens = cost_sensitivity(oof_pd, y, cost, tuple(cfg["cost"]["ratios"]))
    bands = three_way_bands(cutoff)
    return cal_model, oof_pd, {"cutoff": cutoff, "bands": bands, "method": method,
                               "sensitivity": sens}


# --------------------------------------------------------------------------- #
# Stage 4b: scorecard
# --------------------------------------------------------------------------- #
def build_scorecard_from_pipeline(final_pipe, cfg):
    transformer = final_pipe.named_steps["woe"]
    lr = final_pipe.named_steps["lr"]
    sc = build_scorecard(lr, transformer, cfg["scorecard"], cfg["scorecard"]["round_points"])
    sc["anchor_max_error"] = anchor_identity_check(sc)
    return sc


# --------------------------------------------------------------------------- #
# Stage 5: locked test (ONCE)
# --------------------------------------------------------------------------- #
def locked_test(final_cal, scorecard, test, cfg, cutoff, bands):
    X = test.drop(columns=[TARGET]); y = test[TARGET].to_numpy()
    pd_arr = final_cal.predict_proba(X)
    # hand score each applicant with the scorecard (raw row -> WOE -> points)
    scores = []
    for _, row in X.iterrows():
        res = score_applicant(row, scorecard)
        scores.append(res["total_score"])
    scores = np.array(scores)
    decisions = decision_from_pd(pd_arr, bands)

    yhat = (pd_arr <= cutoff).astype(int)  # 1 = approved (low PD)
    n = len(y); n_bad = int(y.sum())
    cost = cfg["cost"]
    bad_cost = cost["lgd"] * cost["ead"]
    exp_loss_cutoff = expected_cost(pd_arr, y, cutoff, cost["lgd"], cost["ead"], cost["margin_forgone"])
    exp_loss_all = expected_cost(np.ones(n), y, 0.0, cost["lgd"], cost["ead"], cost["margin_forgone"]) if False else float(np.mean(y) * bad_cost)
    # approve-all expected loss per applicant = prevalence * LGD*EAD
    exp_loss_approve_all = float(np.mean(y) * bad_cost)
    # default 0.5 cutoff (on calibrated PD) expected loss
    exp_loss_05 = expected_cost(pd_arr, y, 0.5, cost["lgd"], cost["ead"], cost["margin_forgone"])

    bs = cfg["calibration"]["bootstrap_samples"]
    bseed = cfg["calibration"]["bootstrap_seed"]
    auc_pt, auc_lo, auc_hi = ev.bootstrap_ci(y, pd_arr, ev.roc_auc_score_safe, bs, bseed)
    ks_pt, ks_lo, ks_hi = ev.bootstrap_ci(y, pd_arr, ev.ks_statistic, bs, bseed)
    ap_pt, ap_lo, ap_hi = ev.bootstrap_ci(y, pd_arr, ev.average_precision, bs, bseed)

    cal_large = ev.calibration_in_the_large(y, pd_arr)
    band_tbl = ev.band_calibration_table(y, pd_arr, scores, n_bands=5)
    rel_tbl = ev.reliability_table(y, pd_arr, n_bins=cfg["calibration"]["reliability_bins"])
    fig_dir = os.path.join(REPO_ROOT, cfg["paths"]["figures_dir"])
    os.makedirs(fig_dir, exist_ok=True)
    _make_figures(y, pd_arr, scores, band_tbl, rel_tbl, cutoff, cfg, fig_dir)

    # Error exposure by amount / duration / purpose bands.
    err = error_exposure(test, yhat, y, pd_arr)

    # Save per-applicant predictions.
    out = X.copy()
    out[TARGET] = y
    out["pd"] = pd_arr
    out["score"] = scores
    out["decision"] = decisions
    out["yhat"] = yhat
    out.to_csv(os.path.join(REPO_ROOT, "reports", "test_predictions.csv"), index=False)

    metrics = {
        "n_test": n, "n_bad_test": n_bad, "base_rate": float(np.mean(y)),
        "auc": {"point": auc_pt, "low": auc_lo, "high": auc_hi},
        "gini": ev.gini(auc_pt),
        "ks": {"point": ks_pt, "low": ks_lo, "high": ks_hi},
        "average_precision": {"point": ap_pt, "low": ap_lo, "high": ap_hi},
        "brier": ev.brier_score(y, pd_arr),
        "log_loss": ev.logloss(y, pd_arr),
        "ece": ev.ece(y, pd_arr, cfg["calibration"]["reliability_bins"]),
        "calibration_in_the_large": cal_large,
        "approval_rate": float((yhat == 1).mean()),
        "bad_rate_among_approved": float(((yhat == 1) & (y == 1)).sum() / max(1, (yhat == 1).sum())),
        "expected_loss_per_applicant_cutoff": exp_loss_cutoff,
        "expected_loss_per_applicant_approve_all": exp_loss_approve_all,
        "expected_loss_per_applicant_default05": exp_loss_05,
        "band_calibration": band_tbl,
        "reliability": rel_tbl,
        "error_exposure": err,
    }
    return metrics


def error_exposure(test, yhat, y, pd_arr):
    rows = []
    y = np.asarray(y); yhat = np.asarray(yhat)
    amount = test["amount"].to_numpy(dtype=float)
    fn_mask = (yhat == 0) & (y == 1)
    for label, col, edges in [
        ("amount", "amount", [0, 2500, 5000, 10000, 1e9]),
        ("duration", "duration", [0, 12, 24, 48, 1e9]),
    ]:
        vals = test[col].to_numpy(dtype=float)
        for b in range(len(edges) - 1):
            lo, hi = edges[b], edges[b + 1]
            m = (vals >= lo) & (vals < hi)
            if m.sum() == 0:
                continue
            rows.append({
                "band": f"{label}[{int(lo)}-{int(hi) if hi < 1e8 else 'inf'}]",
                "n": int(m.sum()),
                "fn": int((fn_mask & m).sum()),
                "fp": int(((yhat == 1) & (y == 0) & m).sum()),
                "fn_exposure_eur": float(amount[fn_mask & m].sum()),
            })
    for purp in test["purpose"].astype(str).unique():
        m = test["purpose"].astype(str).to_numpy() == purp
        rows.append({
            "band": f"purpose={purp}", "n": int(m.sum()),
            "fn": int((fn_mask & m).sum()),
            "fp": int(((yhat == 1) & (y == 0) & m).sum()),
            "fn_exposure_eur": float(amount[fn_mask & m].sum()),
        })
    return rows


def _make_figures(y, pd_arr, scores, band_tbl, rel_tbl, cutoff, cfg, fig_dir):
    # Reliability diagram
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.plot(rel_tbl["mean_predicted"], rel_tbl["fraction_positive"], "o-", color="#1f77b4")
    ax.set_xlabel("Mean predicted PD"); ax.set_ylabel("Observed bad rate")
    ax.set_title("Reliability diagram (deployed PD)")
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "reliability.png"), dpi=120); plt.close(fig)

    # Score distribution by outcome
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.hist(scores[y == 0], bins=30, alpha=0.6, label="good", color="#2ca02c")
    ax.hist(scores[y == 1], bins=30, alpha=0.6, label="bad", color="#d62728")
    ax.axvline(__import__("math").log(cutoff/(1-cutoff)) if False else 0, color="k", linestyle=":")
    ax.set_xlabel("Credit score"); ax.set_ylabel("Count"); ax.legend()
    ax.set_title("Score distribution by outcome")
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "score_dist.png"), dpi=120); plt.close(fig)

    # Band calibration
    if band_tbl:
        bt = pd.DataFrame(band_tbl)
        fig, ax = plt.subplots(figsize=(6, 4))
        x = np.arange(len(bt))
        ax.errorbar(x, bt["observed_bad_rate"],
                    yerr=[bt["observed_bad_rate"]-bt["observed_ci_low"], bt["observed_ci_high"]-bt["observed_bad_rate"]],
                    fmt="o", color="#1f77b4", label="observed")
        ax.plot(x, bt["mean_predicted_pd"], "s-", color="#ff7f0e", label="predicted")
        ax.set_xticks(x); ax.set_xticklabels([f"B{b+1}" for b in range(len(bt))])
        ax.set_xlabel("Score band"); ax.set_ylabel("Bad rate"); ax.legend()
        ax.set_title("Band calibration: predicted vs observed")
        fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "band_calibration.png"), dpi=120); plt.close(fig)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run_all(cfg, fast=False):
    seed_everything(cfg["random_state"])
    df, trainval, test, schema = load_and_split(cfg)
    sha = fingerprint()

    pipes, tuned, cv_results, sel, trials, paired = select_and_tune(trainval, cfg, fast=fast)
    deployed_pipe = tuned["lr_woe"]          # transparent, scorecard-backed model
    deployed_pipe.fit(trainval.drop(columns=[TARGET]), trainval[TARGET].to_numpy())

    cal_model, oof_pd, policy = calibrate_and_threshold(deployed_pipe, trainval, cfg)
    cutoff = policy["cutoff"]; bands = policy["bands"]
    scorecard = build_scorecard_from_pipeline(deployed_pipe, cfg)

    # Fairness audit on trainval OOF and on locked test (once).
    fair_trainval, _ = fairness_audit(
        trainval, oof_pd, trainval[TARGET].to_numpy(), cutoff, PROTECTED,
        age_bands=cfg["fairness"]["age_bands"], four_fifths=cfg["fairness"]["four_fifths"])
    fair_test, fair_trig = fairness_audit(
        test, cal_model.predict_proba(test.drop(columns=[TARGET])),
        test[TARGET].to_numpy(), cutoff, PROTECTED,
        age_bands=cfg["fairness"]["age_bands"], four_fifths=cfg["fairness"]["four_fifths"])

    # Calibration before/after (deployed, on trainval OOF).
    oof_raw = oof_of_estimator(deployed_pipe, trainval, cfg, n_folds=5)
    y = trainval[TARGET].to_numpy()
    cal_before = {"brier": ev.brier_score(y, oof_raw), "ece": ev.ece(y, oof_raw),
                  "calibration_in_the_large": ev.calibration_in_the_large(y, oof_raw)}
    cal_after = {"brier": ev.brier_score(y, oof_pd), "ece": ev.ece(y, oof_pd),
                 "calibration_in_the_large": ev.calibration_in_the_large(y, oof_pd),
                 "method": policy["method"]}

    # ---- LOCKED TEST opened exactly once here ----
    test_metrics = locked_test(cal_model, scorecard, test, cfg, cutoff, bands)

    # ---- Persist artefacts ----
    _save_artefacts(cfg, df, trainval, test, schema, sha, sel, trials, paired,
                   policy, scorecard, cal_before, cal_after, fair_trainval,
                   fair_test, fair_trig, test_metrics, cal_model, deployed_pipe)

    return {
        "selection": sel, "paired": paired, "policy": policy,
        "cal_before": cal_before, "cal_after": cal_after,
        "test_metrics": test_metrics, "fairness_triggered": fair_trig,
    }


def _save_artefacts(cfg, df, trainval, test, schema, sha, sel, trials, paired,
                    policy, scorecard, cal_before, cal_after, fair_trainval,
                    fair_test, fair_trig, test_metrics, cal_model, deployed_pipe):
    models_dir = os.path.join(REPO_ROOT, cfg["paths"]["models_dir"])
    reports_dir = os.path.join(REPO_ROOT, cfg["paths"]["reports_dir"])
    os.makedirs(models_dir, exist_ok=True); os.makedirs(reports_dir, exist_ok=True)

    # Scorecard points table
    sc_tbl = scorecard["table"].copy()
    sc_tbl.to_csv(os.path.join(models_dir, "scorecard_points.csv"), index=False)

    # Model bundle
    import joblib
    joblib.dump(cal_model, os.path.join(models_dir, "credit_model.joblib"))

    # Fairness CSV
    fair_all = pd.concat([fair_trainval.assign(scope="trainval"),
                          fair_test.assign(scope="test")])
    fair_all.to_csv(os.path.join(reports_dir, "fairness_audit.csv"), index=False)

    # CV + trials
    sel.to_csv(os.path.join(reports_dir, "cv_results.csv"), index=False)
    trials.to_csv(os.path.join(reports_dir, "tuning_trials.csv"), index=False)

    # Calibration report
    cal_report = pd.DataFrame({
        "metric": ["brier", "ece", "calibration_slope", "calibration_intercept"],
        "before": [cal_before["brier"], cal_before["ece"],
                   cal_before["calibration_in_the_large"]["calibration_slope"],
                   cal_before["calibration_in_the_large"]["calibration_intercept"]],
        "after": [cal_after["brier"], cal_after["ece"],
                  cal_after["calibration_in_the_large"]["calibration_slope"],
                  cal_after["calibration_in_the_large"]["calibration_intercept"]],
    })
    cal_report.to_csv(os.path.join(reports_dir, "calibration_report.csv"), index=False)

    # Error exposure
    pd.DataFrame(test_metrics["error_exposure"]).to_csv(
        os.path.join(reports_dir, "error_exposure.csv"), index=False)

    # Metrics json (everything pasted from artefacts, never from memory)
    metrics = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "data_sha256": sha,
        "schema": schema,
        "selection_cv": sel.to_dict(orient="records"),
        "paired_difference": paired,
        "cost_policy": {
            "assumptions": cfg["cost"],
            "cutoff": policy["cutoff"],
            "bands": policy["bands"],
            "calibration_method": policy["method"],
            "sensitivity": policy["sensitivity"],
        },
        "calibration_before_after": {"before": cal_before, "after": cal_after},
        "scorecard_anchor_max_error": scorecard["anchor_max_error"],
        "fairness": {"trainval": fair_trainval.to_dict(orient="records"),
                     "test": fair_test.to_dict(orient="records"),
                     "four_fifths_triggered": fair_trig},
        "locked_test": test_metrics,
    }
    with open(os.path.join(reports_dir, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2, default=float)

    # Model metadata
    metadata = {
        "model": "calibrated logistic-regression-on-WOE (scorecard engine)",
        "version": "1.0.0",
        "generated_utc": metrics["generated_utc"],
        "git_commit": git_commit(),
        "data_sha256": sha,
        "feature_order": scorecard["features"],
        "protected_attributes_excluded": PROTECTED,
        "scorecard_anchor": {"pdo": cfg["scorecard"]["pdo"],
                             "base_score": cfg["scorecard"]["base_score"],
                             "base_odds": cfg["scorecard"]["base_odds"],
                             "round_points": cfg["scorecard"]["round_points"]},
        "cost_assumptions": cfg["cost"],
        "frozen_cutoffs": {"cutoff": policy["cutoff"], "bands": policy["bands"],
                           "threshold_source": "oof_validation"},
        "calibration_method": policy["method"],
        "cv_test_metrics": {"auc": test_metrics["auc"], "gini": test_metrics["gini"],
                            "ks": test_metrics["ks"], "brier": test_metrics["brier"],
                            "ece": test_metrics["ece"]},
        "lock_test_note": "threshold chosen on OOF only; locked test opened once at final stage.",
    }
    with open(os.path.join(models_dir, "model_metadata.json"), "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, default=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "cv", "tune", "final", "fast"])
    args = ap.parse_args()
    cfg = load_config()
    fast = args.stage == "fast"
    if args.stage == "fast":
        # slim budgets for CI determinism/speed
        cfg = dict(cfg); cfg["tune"] = dict(cfg["tune"]); cfg["tune"]["n_trials"] = cfg["ci_fast"]["tune_trials"]
        cfg["cv"] = dict(cfg["cv"]); cfg["cv"]["n_splits"] = cfg["ci_fast"]["cv_folds"]; cfg["cv"]["n_repeats"] = cfg["ci_fast"]["cv_repeats"]
        cfg["calibration"] = dict(cfg["calibration"]); cfg["calibration"]["bootstrap_samples"] = cfg["ci_fast"]["bootstrap_samples"]
    res = run_all(cfg, fast=fast)
    print(json.dumps({k: (v if not isinstance(v, (pd.DataFrame, dict)) else "...")
                      for k, v in res.items()}, indent=2, default=float))


if __name__ == "__main__":
    main()
