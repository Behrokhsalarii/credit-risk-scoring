"""Leakage-proof sklearn pipelines. EVERYTHING fitted lives inside the pipeline
and is therefore refit per CV fold (no global fit, no leakage). Two feature
views share one model-feature list (protected attributes excluded):

  * WOE view  -> WOETransformer -> LogisticRegression  (scorecard engine)
  * One-hot   -> ColumnTransformer(OneHot) -> tree/linear models (benchmarks)

Trees are never scaled; the WOE logistic is fit on WOE (already ~standardised),
so no RobustScaler is needed and the scorecard math stays exact. This decision is
documented in README/MODEL_CARD.
"""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .config import load_config
from .features import WOETransformer
from .schema import CONTINUOUS, PROTECTED

_FAMILIES = ["lr_woe", "lr_oh", "rf", "hgb", "xgb", "lr_woe_bal"]


def make_woe_transformer(cfg=None):
    cfg = cfg or load_config()
    cat = list(cfg_model_categorical(cfg))
    return WOETransformer(
        continuous=list(CONTINUOUS),
        categorical=cat,
        n_bins=cfg["woe"]["n_bins"],
        smoothing=cfg["woe"]["smoothing"],
    )


def cfg_model_categorical(cfg=None):
    from .schema import CATEGORICAL
    cfg = cfg or load_config()
    return [c for c in CATEGORICAL if c not in PROTECTED]


def make_tree_column_transformer(cfg=None):
    cat = cfg_model_categorical(cfg)
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", list(CONTINUOUS)),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
        ],
        remainder="drop",
    )


def build_pipelines(cfg=None):
    """Return the candidate-family pipelines (seeded from config)."""
    cfg = cfg or load_config()
    rs = int(cfg["random_state"])
    woe = make_woe_transformer(cfg)
    ct = make_tree_column_transformer(cfg)

    pipes = {
        "lr_woe": Pipeline([("woe", woe), ("lr", LogisticRegression(max_iter=10000))]),
        "lr_oh": Pipeline([("ct", ct), ("lr", LogisticRegression(max_iter=10000))]),
        "rf": Pipeline([("ct", ct), ("rf", RandomForestClassifier(random_state=rs, n_jobs=-1))]),
        "hgb": Pipeline([("ct", ct), ("hgb", HistGradientBoostingClassifier(random_state=rs))]),
        "lr_woe_bal": Pipeline([
            ("woe", make_woe_transformer(cfg)),
            ("lr", LogisticRegression(max_iter=10000, class_weight="balanced")),
        ]),
    }
    try:
        from xgboost import XGBClassifier
        pipes["xgb"] = Pipeline([
            ("ct", ct),
            ("xgb", XGBClassifier(eval_metric="logloss", random_state=rs, n_jobs=-1)),
        ])
    except Exception as e:  # pragma: no cover - xgboost optional
        cfg.setdefault("_warnings", []).append(f"xgboost unavailable: {e}")
    try:
        from lightgbm import LGBMClassifier
        pipes["lgbm"] = Pipeline([
            ("ct", ct),
            ("lgbm", LGBMClassifier(random_state=rs, verbose=-1, n_jobs=-1)),
        ])
    except Exception as e:  # pragma: no cover - lightgbm optional
        cfg.setdefault("_warnings", []).append(f"lightgbm unavailable: {e}")
    return pipes


def pipeline_family_is_tree(name: str) -> bool:
    return name in {"rf", "hgb", "xgb", "lgbm"}


def pipeline_family_is_linear(name: str) -> bool:
    return name in {"lr_woe", "lr_oh", "lr_woe_bal"}
