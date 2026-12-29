# Model Card — Credit Risk Scoring

**Model:** Calibrated Logistic-Regression-on-WOE (scorecard engine)
**Version:** 1.0.0
**Generated (UTC):** 2026-12-26 (see `models/model_metadata.json` for the exact
timestamp and `git_commit`)
**Data:** UCI Statlog German Credit · 1000 × 21 · 700 good / 300 bad
**Data SHA-256:** `7eb37fd5607b3e1a…` (full hash in `models/model_metadata.json`)

> All figures below are read from the produced artefacts
> (`reports/metrics.json`, `reports/cv_results.csv`, `reports/calibration_report.csv`).
> They are never hand-typed; re-running `python -m creditrisk.train` regenerates them.

## 1. Intended use

Consumer credit **approval scoring**: estimate the probability of default (PD),
map PD to an interpretable credit score via the standard `score ↔ odds` anchor,
and convert the score into an **approve / review / decline** decision using a
cost-based policy. Portable to US (FICO-style) and Arabic-market consumer-credit
operations. **Not** intended as a final production PD model without validation on
the target portfolio.

## 2. Training data

| Property | Value |
|---|---|
| Source | UCI Statlog German Credit (`german.data`) |
| Rows | 1000 |
| Attributes | 20 features + target |
| Split | 80% trainval / 20% locked test (stratified, seed 42) |
| CV on trainval | repeated stratified 5×3 (15 folds) |
| Target | `default` (1 = bad, 0 = good); UCI 1/2 flipped |
| Missing values | 0 |
| Protected attributes | `personal_status_sex`, `foreign_worker` — **excluded** from features, used only for the fairness audit |

## 3. Model & feature engineering

* **Engine:** logistic regression on **Weight-of-Evidence** features.
* **WOE:** continuous features quantile-binned (5 bins); categoricals use
  natural levels; additive smoothing +0.5; **fitted only on the training fold**
  (leakage-proof). Unseen categories → WOE = 0.
* **Calibration:** Isotonic regression, selected on **out-of-fold** Brier + ECE
  (Platt was the alternative). The decision uses **calibrated PD**; the
  scorecard uses the **uncalibrated** logistic log-odds (interpretability).
* **Scorecard anchor:** PDO = 20, base score = 600, base odds = 50. The
  `score ↔ odds` identity holds **exactly** (`anchor_identity_check` max error =
  0.0). Hand-summed points equal the model score within rounding (unit-tested).

## 4. Selection (honest, repeated stratified CV on trainval)

| Family | AUC (mean±std) | Gini | KS | AP |
|---|---|---|---|---|
| **lr_woe_bal** | 0.7742 ± 0.0406 | 0.5485 | 0.4518 | 0.5420 |
| **lr_woe (deployed)** | 0.7737 ± 0.0416 | 0.5475 | 0.4488 | 0.5415 |
| hgb | 0.7731 ± 0.0290 | 0.5462 | 0.4024 | 0.5817 |
| lgbm | 0.7726 ± 0.0292 | 0.5452 | 0.3958 | 0.5701 |
| rf | 0.7720 ± 0.0395 | 0.5441 | 0.3994 | 0.5733 |
| lr_oh | 0.7646 ± 0.0451 | 0.5292 | 0.4065 | 0.5740 |
| xgb | 0.7627 ± 0.0325 | 0.5253 | 0.3857 | 0.5621 |
| baseline_status | 0.6759 ± 0.0272 | 0.3518 | 0.3536 | 0.4075 |
| baseline_dummy | 0.5000 ± 0.0000 | 0.0000 | 0.0982 | 0.3000 |

**Paired comparison (deployed `lr_woe` vs best tree `hgb`):** per-fold AUC
difference mean = **+0.0007**, 95% bootstrap CI **[−0.0102, +0.0129]** — the CI
**contains 0**, so we **cannot** claim the tree is strictly better. We deploy the
transparent, scorecard-backed logistic model. (AP is higher for trees because the
imbalanced data favours ranking metrics; AUC is the primary selection criterion.)

## 5. Locked test (opened exactly once; n=200, 60 bad, base rate 0.30)

| Metric | Point | 95% bootstrap CI |
|---|---|---|
| AUC | **0.7992** | [0.7297, 0.8680] |
| Gini | 0.5985 | — |
| KS | 0.5190 | [0.4136, 0.6590] |
| Average precision | 0.6054 | — |
| Brier score | 0.1601 | — |
| Log loss | 0.4937 | — |
| ECE (10 bins) | 0.0545 | — |

**Policy outcome (frozen cost cutoff, PD ≤ 0.2613 → approve):**

| Quantity | Value |
|---|---|
| Approval rate | 0.500 |
| Bad rate among approved | 0.110 |
| Expected loss / applicant — cost policy | **420.0** |
| Expected loss / applicant — approve everyone | 900.0 |
| Expected loss / applicant — default 0.5 cutoff | 590.0 |

The cost-based policy **reduces** expected loss per applicant by **~53%**
versus approving everyone.

## 6. Calibration (on trainval OOF)

| Metric | Before | After (Isotonic) |
|---|---|---|
| Brier | 0.1714 | **0.1541** |
| ECE | 0.0444 | **0.0242** |

Calibration materially improves both Brier and ECE. `calibration_in_the_large`
mean predicted PD (0.299) ≈ observed bad rate (0.300).

## 7. Cost-ratio sensitivity (bad:good)

| Ratio | Optimal cutoff | Approval rate | Expected cost / applicant |
|---|---|---|---|
| 3:1 | 0.2613 | 0.494 | 376.25 |
| 5:1 | 0.2372 | 0.465 | 271.50 |
| 10:1 | 0.0965 | 0.339 | 170.25 |

Higher bad:good cost ratio → stricter cutoff → fewer approvals → lower expected
cost. The policy is robust and tunable to risk appetite.

## 8. Fairness (four-fifths rule, AIR = min/max approval rate)

| Attribute | AIR (min/max) | Triggered (< 0.80) |
|---|---|---|
| personal_status_sex | 0.6864 | **Yes** |
| foreign_worker | 0.6599 | **Yes** |

The audit **runs and correctly flags** a four-fifths violation. This is an
honest finding about the data and the transparent rule, not a hidden defect.
Mitigation options and discussion are in `docs/AUDIT.md`.

## 9. Deployment artefacts

| File | Content |
|---|---|
| `models/credit_model.joblib` | calibrated model bundle |
| `models/scorecard_points.csv` | per-attribute points table |
| `models/model_metadata.json` | version, commit, anchor, frozen cutoffs, metrics |
| `reports/test_predictions.csv` | per-applicant PD, score, decision on locked test |
| `reports/metrics.json` | full metrics (source of truth for this card) |

**Scoring:** `PYTHONPATH=src python -m creditrisk.predict applicants.csv --out out.csv`
The scorer reconstructs the scorecard from the saved bundle and **refuses**
mismatched columns by name (fails loudly on upstream schema drift).

## 10. Limitations

* Small (n=1000), binary, single-country, 1994 dataset — a proof of method.
* Scorecard uses uncalibrated log-odds; decisions use calibrated PD (deliberate).
* LR-on-WOE may emit a `ConvergenceWarning` on small inner tuning folds (WOE
  collinearity); the deployed full-data model converges cleanly and L2 keeps
  coefficients stable.
* Fairness disparity flagged — inherent to this dataset; see `AUDIT.md`.
