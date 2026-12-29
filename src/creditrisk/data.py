"""Data acquisition, schema validation and fingerprinting for German Credit.

The dataset is NEVER embedded as a blob. It is downloaded from the public UCI
mirror by scripts/download_data.py into ``data/raw/german_credit.csv`` (header
added), validated against the declared contract, and fingerprinted with SHA-256.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np
import pandas as pd

from .config import load_config
from .schema import (
    CATEGORICAL, CONTINUOUS, PROTECTED, RAW_COLUMNS, REPO_ROOT, TARGET,
)

# UCI codes that map to a bad (default) outcome.
_BAD_CODE = 2


def download_german(force: bool = False) -> str:
    """Download the UCI German Credit file and write a headerised CSV.

    Returns the path to the saved CSV. Safe to call repeatedly (idempotent:
    skips download if the file already exists unless ``force`` is True).
    """
    import urllib.request

    cfg = load_config()["data"]
    raw_path = os.path.join(REPO_ROOT, cfg["raw_path"])
    url = cfg["url"]
    os.makedirs(os.path.dirname(raw_path), exist_ok=True)
    if os.path.exists(raw_path) and not force:
        return raw_path
    with urllib.request.urlopen(url, timeout=60) as resp:  # noqa: S310
        raw_bytes = resp.read()
    # Whitespace-separated, no header, 21 columns.
    df = pd.read_csv(
        pd.io.common.BytesIO(raw_bytes),
        sep=r"\s+", header=None, names=RAW_COLUMNS, engine="python",
    )
    df.to_csv(raw_path, index=False)
    return raw_path


def load_raw(path: str | None = None) -> pd.DataFrame:
    """Load the headerised raw CSV into a DataFrame with the UCI columns."""
    cfg = load_config()["data"]
    path = path or os.path.join(REPO_ROOT, cfg["raw_path"])
    if not os.path.exists(path):
        path = download_german()
    return pd.read_csv(path)


def to_frame(df_raw: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return a modelling frame: raw attributes + normalised ``default`` target.

    UCI coding (1=good, 2=bad) is normalised to ``default`` in {0,1} with 1=bad.
    The mapping is written down explicitly so the flip is auditable, not silent.
    """
    if df_raw is None:
        df_raw = load_raw()
    df = df_raw.copy()
    df[TARGET] = (df["credit_risk"] == _BAD_CODE).astype(int)
    return df


def validate_schema(df: pd.DataFrame, expected_rows: int | None = None,
                    expected_bad: int | None = None) -> dict:
    """Validate the loaded frame against the declared data contract.

    Raises ValueError with a NAMED reason on the first violation so tests and
    the CI fail loudly and specifically (never silently). Counts default to the
    real-data contract; callers (e.g. tests on synthetic data) may override.
    """
    cfg = load_config()["data"]
    n_rows, n_cols = df.shape
    exp_rows = cfg["expected_rows"] if expected_rows is None else expected_rows
    exp_bad = cfg["expected_bad"] if expected_bad is None else expected_bad
    if n_rows != exp_rows:
        raise ValueError(f"row_count={n_rows} != expected {exp_rows}")
    if n_cols != cfg["expected_cols"]:
        raise ValueError(f"col_count={n_cols} != expected {cfg['expected_cols']}")
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing_columns={missing}")
    if set(df["credit_risk"].unique()) != {1, 2}:
        raise ValueError("credit_risk must be exactly {1,2} in UCI coding")
    bad = int((df["credit_risk"] == _BAD_CODE).sum())
    if bad != exp_bad:
        raise ValueError(f"bad_count={bad} != expected {exp_bad}")
    # No nulls anywhere (German Credit is complete).
    nulls = int(df.isnull().sum().sum())
    if nulls:
        raise ValueError(f"null_count={nulls} must be 0")
    return {
        "rows": n_rows,
        "cols": n_cols,
        "bad": bad,
        "good": int((df["credit_risk"] == 1).sum()),
        "nulls": nulls,
    }


def fingerprint(path: str | None = None) -> str:
    """SHA-256 of the raw CSV file (bytes), recorded in model metadata."""
    cfg = load_config()["data"]
    path = path or os.path.join(REPO_ROOT, cfg["raw_path"])
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def feature_groups() -> dict:
    """Return the canonical column groupings (used by features/pipelines/fairness)."""
    return {
        "continuous": CONTINUOUS,
        "categorical": CATEGORICAL,
        "protected": PROTECTED,
        "model_features": [c for c in (CONTINUOUS + CATEGORICAL) if c not in PROTECTED],
        "target": TARGET,
    }
