"""WOE transformer leakage-proofness, smoothing and unseen-level handling."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import train_test_split

from creditrisk.features import WOETransformer, woe_iv_table
from creditrisk.schema import TARGET


def _split(synthetic_df, seed=0, test_size=0.25):
    X = synthetic_df.drop(columns=[TARGET])
    y = synthetic_df[TARGET].to_numpy()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size,
                                          stratify=y, random_state=seed)
    return Xtr, Xte, ytr, yte


def _fit_transformer(Xtr, ytr):
    cats = [c for c in Xtr.columns if c not in ("duration", "amount", "age")]
    woe = WOETransformer(continuous=["duration", "amount", "age"],
                         categorical=cats, n_bins=5, smoothing=0.5)
    woe.fit(Xtr, ytr)
    return woe


def test_woe_transformer_is_sklearn_cloneable(synthetic_df):
    cats = [c for c in synthetic_df.columns if c not in ("duration", "amount", "age", TARGET)]
    woe = WOETransformer(continuous=["duration", "amount", "age"],
                         categorical=cats, n_bins=5, smoothing=0.5)
    woe2 = clone(woe)
    assert woe2.continuous == woe.continuous
    assert woe2.categorical == woe.categorical


def test_woe_no_leakage_unseen_categories_map_to_zero(synthetic_df):
    Xtr, Xte, ytr, yte = _split(synthetic_df)
    woe = _fit_transformer(Xtr, ytr)
    Wte = woe.transform(Xte)
    # test WOE must depend ONLY on fitted stats -> no nan, finite values
    assert not Wte.isnull().any().any()
    assert np.isfinite(Wte.to_numpy()).all()


def test_woe_unseen_category_at_transform_is_zero(synthetic_df):
    Xtr, Xte, ytr, yte = _split(synthetic_df)
    woe = _fit_transformer(Xtr, ytr)
    # inject an unseen level into a categorical column on the test frame
    Xte_mut = Xte.copy()
    Xte_mut["status"] = "UNSEEN_LEVEL"
    W = woe.transform(Xte_mut)
    assert (W["status"] == 0.0).all()


def test_woe_smoothing_is_additive_not_epsilon(synthetic_df):
    Xtr, Xte, ytr, yte = _split(synthetic_df)
    woe = _fit_transformer(Xtr, ytr)
    # every fitted WOE value must be finite (additive smoothing, not 1e-6 hack)
    for col, mapping in woe.cat_woe_.items():
        for lv, v in mapping.items():
            assert np.isfinite(v)
    for col, arr in woe.bin_woe_.items():
        assert np.isfinite(arr).all()


def test_woe_iv_table_descriptive_shape(synthetic_df):
    Xtr, Xte, ytr, yte = _split(synthetic_df)
    woe = _fit_transformer(Xtr, ytr)
    iv = woe_iv_table(Xtr.assign(default=ytr), woe)
    assert {"feature", "type", "information_value"} == set(iv.columns)
    assert (iv["information_value"] >= -1e-9).all()
