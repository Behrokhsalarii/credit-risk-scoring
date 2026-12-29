"""Leakage-proof feature engineering: WOE transformer, one-hot view, IV tables.

Design contract (super-prompt RULE 3):
  * WOETransformer is a FITTED sklearn transformer. Binning and WOE are learned
    ONLY on the rows passed to ``fit`` (i.e. the training fold). Transforming
    other rows cannot change the fitted statistics -> no leakage by construction.
  * Continuous features are quantile-binned (edges from the train fold).
  * Categorical features use their natural levels (train fold only).
  * Unseen categories at transform time map to WOE = 0.0.
  * Smoothing is additive (+0.5), never the 1e-6 replace hack.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .schema import CATEGORICAL, CONTINUOUS, PROTECTED


class WOETransformer(TransformerMixin, BaseEstimator):
    """Weight-of-Evidence encoder fitted on the training fold only.

    Parameters
    ----------
    continuous, categorical : list[str]
        Column names to treat as continuous (quantile-binned) / categorical
        (natural levels). Protected columns are excluded by the caller.
    n_bins : int
        Number of quantile bins for continuous features.
    smoothing : float
        Additive smoothing applied to good/bad counts (default 0.5).
    """

    def __init__(self, continuous=None, categorical=None, n_bins=5, smoothing=0.5):
        # Store parameters EXACTLY as passed (sklearn clone contract).
        self.continuous = continuous
        self.categorical = categorical
        self.n_bins = n_bins
        self.smoothing = smoothing

    @property
    def _cont(self):
        return list(self.continuous or [])

    @property
    def _cat(self):
        return list(self.categorical or [])

    # ------------------------------------------------------------------ fit
    def fit(self, X, y):
        X = self._check(X)
        y = np.asarray(y).ravel()
        if len(X) != len(y):
            raise ValueError("X and y length mismatch in WOETransformer.fit")
        self.edges_ = {}
        self.bin_woe_ = {}      # continuous col -> np.array of WOE per bin index
        self.cat_woe_ = {}      # categorical col -> {level: woe}
        self.train_cols_ = list(X.columns)

        for col in self._cont:
            edges = self._quantile_edges(X[col].to_numpy(dtype=float), self.n_bins)
            self.edges_[col] = edges
            idx = np.digitize(X[col].to_numpy(dtype=float), edges[1:-1], right=False)
            idx = np.clip(idx, 0, len(edges) - 2)
            self.bin_woe_[col] = self._woe_from_labels(y, idx)

        for col in self._cat:
            self.cat_woe_[col] = self._woe_from_categories(X[col], y)
        return self

    # --------------------------------------------------------------- transform
    def transform(self, X):
        X = self._check(X)
        out = pd.DataFrame(index=X.index, columns=self.train_cols_, dtype=float)
        for col in self._cont:
            vals = X[col].to_numpy(dtype=float)
            edges = self.edges_[col]
            idx = np.digitize(vals, edges[1:-1], right=False)
            idx = np.clip(idx, 0, len(edges) - 2)
            out[col] = self.bin_woe_[col][idx]
        for col in self._cat:
            mapping = self.cat_woe_[col]
            out[col] = X[col].map(lambda v: mapping.get(v, 0.0)).astype(float)
        return out

    # ----------------------------------------------------------------- helpers
    @staticmethod
    def _woe(good, bad, smoothing):
        return np.log((good + smoothing) / (bad + smoothing))

    def _woe_from_labels(self, y, labels):
        n = int(np.max(labels)) + 1
        woes = np.zeros(n, dtype=float)
        for k in range(n):
            mask = labels == k
            good = int(np.sum(y[mask] == 0))
            bad = int(np.sum(y[mask] == 1))
            if good + bad == 0:
                woes[k] = 0.0
            else:
                woes[k] = self._woe(good, bad, self.smoothing)
        return woes

    def _woe_from_categories(self, col, y):
        levels = col.astype("category").cat.categories.tolist()
        mapping = {}
        for lv in levels:
            mask = col == lv
            good = int(np.sum(y[mask] == 0))
            bad = int(np.sum(y[mask] == 1))
            mapping[lv] = 0.0 if (good + bad == 0) else self._woe(good, bad, self.smoothing)
        return mapping

    @staticmethod
    def _quantile_edges(values, n_bins):
        # Use robust quantile edges; collapse duplicates so bin count >= 2.
        qs = np.linspace(0, 1, n_bins + 1)
        edges = np.unique(np.quantile(values, qs))
        if len(edges) < 3:
            edges = np.unique(np.concatenate([edges, [np.min(values) - 1, np.max(values) + 1]]))
        return edges

    def _check(self, X):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        need = self._cont + self._cat
        missing = [c for c in need if c not in X.columns]
        if missing:
            raise ValueError(f"WOETransformer missing columns: {missing}")
        return X[need].copy()


def woe_iv_table(df: pd.DataFrame, transformer: WOETransformer, target: str = "default") -> pd.DataFrame:
    """Information Value per feature from a FITTED WOE transformer (descriptive EDA).

    IMPORTANT: this is computed on the data the transformer was fitted on (a
    training fold or trainval). It is reported as DESCRIPTIVE EDA only and is
    never used to screen features on the full dataset (that would leak).
    """
    y = df[target].to_numpy()
    rows = []
    for col in transformer._cont:
        edges = transformer.edges_[col]
        idx = np.digitize(df[col].to_numpy(dtype=float), edges[1:-1], right=False)
        idx = np.clip(idx, 0, len(edges) - 2)
        iv = _iv_from_labels(y, idx)
        rows.append((col, "continuous", iv))
    for col in transformer._cat:
        mapping = transformer.cat_woe_[col]
        # IV is invariant to the WOE constant shift; recompute from counts.
        levels = list(mapping.keys())
        labels = df[col].astype("category").cat.codes.to_numpy()
        iv = _iv_from_categories(df[col], y)
        rows.append((col, "categorical", iv))
    out = pd.DataFrame(rows, columns=["feature", "type", "information_value"])
    out = out.sort_values("information_value", ascending=False).reset_index(drop=True)
    return out


def _iv_from_labels(y, labels):
    iv = 0.0
    for k in np.unique(labels):
        mask = labels == k
        good = np.sum(y[mask] == 0)
        bad = np.sum(y[mask] == 1)
        tot_good = np.sum(y == 0)
        tot_bad = np.sum(y == 1)
        if good + bad == 0:
            continue
        p_good = good / tot_good
        p_bad = bad / tot_bad
        woe = np.log((good + 0.5) / (bad + 0.5))
        iv += (p_good - p_bad) * woe
    return float(iv)


def _iv_from_categories(col, y):
    iv = 0.0
    tot_good = np.sum(y == 0)
    tot_bad = np.sum(y == 1)
    for lv in col.astype("category").cat.categories:
        mask = col == lv
        good = np.sum(y[mask] == 0)
        bad = np.sum(y[mask] == 1)
        if good + bad == 0:
            continue
        p_good = good / tot_good
        p_bad = bad / tot_bad
        woe = np.log((good + 0.5) / (bad + 0.5))
        iv += (p_good - p_bad) * woe
    return float(iv)


def model_feature_lists(exclude_protected: bool = True) -> dict:
    """Return continuous/categorical/model feature lists (optionally drop protected)."""
    cont = CONTINUOUS
    cat = [c for c in CATEGORICAL if not (exclude_protected and c in PROTECTED)]
    model_features = cont + cat
    return {"continuous": cont, "categorical": cat, "model_features": model_features}
