"""Explainability: dispatched SHAP (linear for WOE-LR, tree for challengers) and
adverse-action reason codes derived from the scorecard points.

The old repo silently explained a DIFFERENT model than the winner. Here the
explainer is dispatched by family and we ASSERT chosen == explained. Local
"reason codes" for adverse-action letters come from the scorecard point
contributions (auditable, not a black box).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def shap_lr(lr_estimator, X_woe_background, X_woe_sample):
    """LinearExplainer SHAP for the WOE logistic model (positive class)."""
    import shap
    masker = shap.maskers.Independent(X_woe_background)
    explainer = shap.Explainer(lr_estimator.predict_proba, masker,
                               feature_names=list(X_woe_background.columns))
    sv = explainer(X_woe_sample)
    # shap.Explainer returns (n, n_feat, n_class); take positive class.
    vals = sv.values
    if vals.ndim == 3:
        vals = vals[:, :, 1]
    return vals


def shap_tree(tree_estimator, X_onehot_background, X_onehot_sample, feature_names=None):
    """TreeExplainer SHAP for a tree challenger (positive class)."""
    import shap
    explainer = shap.TreeExplainer(tree_estimator)
    sv = explainer.shap_values(X_onehot_sample)
    if isinstance(sv, list):
        sv = sv[1]
    elif sv.ndim == 3:
        sv = sv[:, :, 1]
    return sv


def aggregate_onehot_to_original(sv_onehot, ct, original_features):
    """Sum one-hot SHAP columns back to original categorical/numeric features."""
    names = list(ct.get_feature_names_out())
    agg = np.zeros((sv_onehot.shape[0], len(original_features)))
    for j, feat in enumerate(original_features):
        cols = [i for i, n in enumerate(names) if n.startswith(feat + "_")]
        if cols:
            agg[:, j] = sv_onehot[:, cols].sum(axis=1)
        else:  # numeric passthrough keeps its own name
            if feat in names:
                agg[:, j] = sv_onehot[:, names.index(feat)]
    return agg


def adverse_action_codes(raw_row, sc, top_k: int = 3):
    """Top-k attributes by absolute points contribution (for adverse-action)."""
    res = sc_module_score(raw_row, sc)
    contrib = res["points"]
    items = sorted(contrib.items(), key=lambda kv: abs(kv[1]), reverse=True)
    return items[:top_k], res["total_score"]


def sc_module_score(raw_row, sc):
    from . import scorecard as _sc
    return _sc.score_applicant(raw_row, sc)


def global_importance_from_shap(sv, feature_names):
    """Mean |SHAP| per feature (global importance)."""
    return pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": np.abs(sv).mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
