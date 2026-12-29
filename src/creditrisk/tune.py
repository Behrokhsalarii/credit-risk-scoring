"""Equal-budget hyperparameter tuning per family (RandomizedSearchCV).

Every family receives the SAME number of trials and inner CV folds (config),
so the benchmark is fair. The transformer inside each pipeline is refit per
inner fold -> no leakage. Trial tables are saved for full transparency.
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from .config import load_config
from .schema import TARGET

# Search spaces (kept compact but meaningful). Unbounded continuous grids use
# scipy.stats distributions when available.
def _distributions():
    try:
        from scipy.stats import loguniform, randint
        return {
            "lr_woe": {"lr__C": loguniform(1e-2, 1e2)},
            "lr_oh": {"lr__C": loguniform(1e-2, 1e2)},
            "rf": {"rf__n_estimators": randint(100, 600),
                   "rf__max_depth": [None, 6, 10, 16, 24],
                   "rf__min_samples_leaf": randint(1, 20)},
            "hgb": {"hgb__learning_rate": loguniform(1e-2, 0.3),
                    "hgb__max_iter": randint(100, 500),
                    "hgb__max_depth": [None, 4, 8, 12],
                    "hgb__l2_regularization": loguniform(1e-3, 10)},
            "xgb": {"xgb__n_estimators": randint(100, 500),
                    "xgb__max_depth": randint(3, 9),
                    "xgb__learning_rate": loguniform(1e-2, 0.3),
                    "xgb__subsample": [0.7, 0.8, 0.9, 1.0],
                    "xgb__colsample_bytree": [0.7, 0.8, 0.9, 1.0]},
            "lgbm": {"lgbm__n_estimators": randint(100, 500),
                     "lgbm__max_depth": randint(3, 9),
                     "lgbm__learning_rate": loguniform(1e-2, 0.3),
                     "lgbm__subsample": [0.7, 0.8, 0.9, 1.0],
                     "lgbm__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
                     "lgbm__reg_alpha": loguniform(1e-3, 10),
                     "lgbm__reg_lambda": loguniform(1e-3, 10)},
            "lr_woe_bal": {"lr__C": loguniform(1e-2, 1e2)},
        }
    except Exception:
        # Fallback with fixed param lists if scipy is unavailable.
        return {
            "lr_woe": {"lr__C": [0.01, 0.1, 1, 10, 100]},
            "lr_oh": {"lr__C": [0.01, 0.1, 1, 10, 100]},
            "rf": {"rf__n_estimators": [200, 400], "rf__max_depth": [None, 10, 20],
                   "rf__min_samples_leaf": [1, 5, 10]},
            "hgb": {"hgb__learning_rate": [0.05, 0.1, 0.2], "hgb__max_iter": [200, 400],
                    "hgb__max_depth": [None, 8], "hgb__l2_regularization": [0.0, 1.0, 10.0]},
            "xgb": {"xgb__n_estimators": [200, 400], "xgb__max_depth": [3, 6, 9],
                    "xgb__learning_rate": [0.05, 0.1, 0.2], "xgb__subsample": [0.8, 1.0],
                    "xgb__colsample_bytree": [0.8, 1.0]},
            "lgbm": {"lgbm__n_estimators": [200, 400], "lgbm__max_depth": [3, 6, 9],
                     "lgbm__learning_rate": [0.05, 0.1, 0.2], "lgbm__subsample": [0.8, 1.0],
                     "lgbm__colsample_bytree": [0.8, 1.0], "lgbm__reg_alpha": [0.0, 1.0],
                     "lgbm__reg_lambda": [0.0, 1.0, 10.0]},
            "lr_woe_bal": {"lr__C": [0.01, 0.1, 1, 10, 100]},
        }


def tune_family(name, pipe, X, y, cfg=None):
    cfg = cfg or load_config()
    n_trials = int(cfg["tune"]["n_trials"])
    cv_folds = int(cfg["tune"]["cv_folds"])
    scoring = cfg["tune"]["scoring"]
    dist = _distributions().get(name)
    if dist is None:
        return pipe, []
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True,
                          random_state=int(cfg["random_state"]))
    search = RandomizedSearchCV(
        pipe, dist, n_iter=n_trials, scoring=scoring, cv=skf,
        n_jobs=-1, random_state=int(cfg["random_state"]), refit=True)
    search.fit(X, y)
    trials = []
    for i, params in enumerate(search.cv_results_["params"]):
        trials.append({
            "family": name, "trial": i,
            "params": {k: (v if not isinstance(v, (np.floating, np.integer)) else float(v))
                       for k, v in params.items()},
            "mean_test_auc": float(search.cv_results_["mean_test_score"][i]),
            "rank": int(search.cv_results_["rank_test_score"][i]),
        })
    return search.best_estimator_, trials
